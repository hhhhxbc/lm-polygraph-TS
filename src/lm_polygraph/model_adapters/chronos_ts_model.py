import numpy as np
import torch
from dataclasses import replace
from gluonts.transform import LastValueImputation
from scipy.stats import gaussian_kde
from transformers import AutoModelForCausalLM

from typing import Any, Dict, List

from lm_polygraph.utils.model import Model
from lm_polygraph.utils.generation_parameters import GenerationParameters


CHRONOS2_QUANTILE_HEADS = [
    0.01,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.99,
]
DECILE_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TIMER_S1_MEDIAN_INDEX = 4
TIMESFM25_MEDIAN_COLUMN = 5  # full forecast columns are: mean, q10, ..., q90.


class ChronosTSModel(Model):
    """
    Chronos adapter used by TS contenders.
    Provides sequence forecasts and per-sample token log-probabilities.
    """

    def __init__(
        self,
        model_path: str,
        prediction_length: int,
        generation_parameters: GenerationParameters,
        device_map: str = "cpu",
        dtype: str = "bfloat16",
        batch_size: int = 32,
        sample_u_low: float = 0.1,
        sample_u_high: float = 0.9,
        multi_step_length: int = 8,
        seed: int = 0,
        timesfm_max_context: int = 2048,
        timesfm_per_core_batch_size: int = 32,
        aurora_inference_token_len: int = 48,
    ):
        super().__init__(model_path=model_path, model_type="ChronosTS")

        self.prediction_length = prediction_length
        self.generation_parameters = generation_parameters
        self.backend = self._resolve_backend(model_path)
        self.batch_size = int(batch_size)
        self.sample_u_low = float(sample_u_low)
        self.sample_u_high = float(sample_u_high)
        self.quantile_levels = self._derive_quantile_levels(
            self.sample_u_low,
            self.sample_u_high,
        )
        self.multi_step_length = int(multi_step_length)
        self.seed = int(seed)
        self.timesfm_max_context = int(timesfm_max_context)
        self.timesfm_per_core_batch_size = int(timesfm_per_core_batch_size)
        self.aurora_inference_token_len = int(aurora_inference_token_len)

        if self.multi_step_length < 1:
            raise ValueError("multi_step_length must be positive")
        self._validate_multi_step_length()
        if self.backend in {"timer_s1", "timesfm25"}:
            self._validate_decile_sample_range(self.sample_u_low, self.sample_u_high, self.backend)

        if self.backend in {"sundial", "timer_s1"}:
            device = self._resolve_timer_s1_device(device_map) if self.backend == "timer_s1" else self._resolve_device(device_map)
            torch_dtype = (
                self._resolve_timer_s1_dtype(dtype, device)
                if self.backend == "timer_s1"
                else torch.float32
            )
            self.pipeline = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                dtype=torch_dtype,
            )
            self.pipeline.to(device)
            self.pipeline.eval()
        elif self.backend == "aurora":
            from aurora import load_model

            self.pipeline = load_model(
                repo_id=model_path,
                weights_filename="model.safetensors",
                device=self._resolve_device(device_map),
            )
            self.pipeline.eval()
        elif self.backend == "timesfm25":
            import timesfm

            self.pipeline = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                model_path,
                torch_compile=False,
            )
            self._compile_timesfm25(
                max_horizon=max(self.prediction_length, self.multi_step_length)
            )
        elif self.backend == "chronos2":
            from chronos import BaseChronosPipeline

            self.pipeline = BaseChronosPipeline.from_pretrained(
                model_path,
                device_map=device_map,
            )
        else:
            from chronos import ChronosPipeline

            torch_dtype = self._resolve_dtype(dtype)
            self.pipeline = ChronosPipeline.from_pretrained(
                model_path,
                device_map=device_map,
                dtype=torch_dtype,
            )

    @staticmethod
    def _resolve_backend(model_path: str) -> str:
        model_path = str(model_path).lower()
        if "aurora" in model_path:
            return "aurora"
        if "timer-s1" in model_path or "timer_s1" in model_path:
            return "timer_s1"
        if "timesfm" in model_path:
            return "timesfm25"
        if "sundial" in model_path:
            return "sundial"
        if "chronos-2" in model_path:
            return "chronos2"
        return "legacy"

    @staticmethod
    def _derive_quantile_levels(sample_u_low: float, sample_u_high: float) -> List[float]:
        heads = np.asarray(CHRONOS2_QUANTILE_HEADS, dtype=np.float64)
        low = float(sample_u_low)
        high = float(sample_u_high)
        if not (0.0 < low < high < 1.0):
            raise ValueError("sample_u_low/high must satisfy 0 < low < high < 1")
        if low < heads[0] or high > heads[-1]:
            raise ValueError(
                f"sample_u_low/high must be covered by Chronos-2 quantile heads "
                f"[{heads[0]}, {heads[-1]}]"
            )

        eps = 1e-12
        selected = heads[(heads >= low - eps) & (heads <= high + eps)]
        left = heads[heads <= low + eps]
        right = heads[heads >= high - eps]
        if left.size:
            selected = np.concatenate([[left[-1]], selected])
        if right.size:
            selected = np.concatenate([selected, [right[0]]])

        levels = sorted({round(float(v), 12) for v in selected})
        if len(levels) < 2:
            raise ValueError("Derived fewer than two quantile levels; widen sample_u range")
        return levels

    @staticmethod
    def _resolve_dtype(dtype: str, default: torch.dtype = torch.bfloat16) -> torch.dtype:
        if dtype == "float32":
            return torch.float32
        if dtype == "float16":
            return torch.float16
        return default

    @staticmethod
    def _resolve_device(device_map: str) -> str:
        if device_map and str(device_map).lower() != "auto":
            return str(device_map)
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def _resolve_timer_s1_device(cls, device_map: str) -> str:
        device = cls._resolve_device(device_map)
        if device == "mps" and (not device_map or str(device_map).lower() == "auto"):
            # Timer-S1 MPS allocator warmup is unstable on this workspace.
            return "cpu"
        return device

    @classmethod
    def _resolve_timer_s1_dtype(cls, dtype: str, device: str) -> torch.dtype:
        if dtype not in (None, "", "auto"):
            return cls._resolve_dtype(dtype)
        if device == "mps":
            return torch.float32
        return torch.bfloat16

    def _compile_timesfm25(self, max_horizon: int) -> None:
        if self.backend != "timesfm25":
            return
        requested_horizon = int(max_horizon)
        if getattr(self, "_timesfm25_requested_max_horizon", None) == requested_horizon:
            return

        forecast_config = getattr(self.pipeline, "forecast_config", None)
        if forecast_config is None:
            import timesfm

            forecast_config = timesfm.ForecastConfig(
                max_context=max(self.timesfm_max_context, self.prediction_length + self.multi_step_length),
                max_horizon=requested_horizon,
                normalize_inputs=True,
                per_core_batch_size=self.timesfm_per_core_batch_size,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        else:
            forecast_config = replace(
                forecast_config,
                max_horizon=requested_horizon,
                per_core_batch_size=self.timesfm_per_core_batch_size,
            )

        self.pipeline.compile(forecast_config)
        self._timesfm25_requested_max_horizon = requested_horizon

    def _ensure_timesfm25_horizon(self, pred_len: int) -> None:
        if self.backend != "timesfm25":
            return
        forecast_config = getattr(self.pipeline, "forecast_config", None)
        requested_horizon = getattr(self, "_timesfm25_requested_max_horizon", None)
        if (
            forecast_config is None
            or int(forecast_config.max_horizon) < int(pred_len)
            or (requested_horizon is not None and int(requested_horizon) < int(pred_len))
        ):
            self._compile_timesfm25(max_horizon=max(int(pred_len), self.multi_step_length))

    @staticmethod
    def _validate_decile_sample_range(sample_u_low: float, sample_u_high: float, backend: str) -> None:
        if not (DECILE_QUANTILE_LEVELS[0] <= float(sample_u_low) < float(sample_u_high) <= DECILE_QUANTILE_LEVELS[-1]):
            raise ValueError(
                f"{backend} uses fixed decile outputs [0.1, ..., 0.9], so "
                f"sample_u_low/high must satisfy 0.1 <= low < high <= 0.9"
            )

    def _validate_multi_step_length(self) -> None:
        max_lengths = {
            "chronos2": 16,
            "timer_s1": 16,
            "timesfm25": 128,
        }
        max_length = max_lengths.get(self.backend)
        if max_length is None:
            return
        if self.multi_step_length > max_length:
            raise ValueError(
                f"multi_step_length for {self.backend} must satisfy "
                f"1 <= multi_step_length <= {max_length}"
            )

    def _model_device(self) -> torch.device:
        if self.backend in {"sundial", "timer_s1", "aurora"}:
            return next(self.pipeline.parameters()).device
        if self.backend == "timesfm25":
            return torch.device("cpu")
        return next(self.pipeline.model.model.parameters()).device

    def _model_dtype(self) -> torch.dtype:
        if self.backend in {"sundial", "timer_s1", "aurora"}:
            return next(self.pipeline.parameters()).dtype
        return torch.float32

    @staticmethod
    def _as_numpy(x) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    @staticmethod
    def _to_1d_forecast(x) -> List[float]:
        arr = ChronosTSModel._as_numpy(x).astype(np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 1:
            raise ValueError(f"Expected a 1D univariate forecast, got shape {arr.shape}")
        return arr.astype(float).tolist()

    @staticmethod
    def _to_quantile_array(quantiles, prediction_length: int, num_quantiles: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(quantiles).astype(np.float32)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D quantile forecasts, got shape {arr.shape}")
        if arr.shape == (prediction_length, num_quantiles):
            return arr
        if arr.shape == (num_quantiles, prediction_length):
            return arr.T
        raise ValueError(
            "Unexpected quantile forecast shape "
            f"{arr.shape}; expected ({prediction_length}, {num_quantiles}) "
            f"or ({num_quantiles}, {prediction_length})"
        )

    @staticmethod
    def _to_quantile_batch(quantiles, batch_size: int, prediction_length: int, num_quantiles: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(quantiles).astype(np.float32)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0, :, :]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D quantile forecasts, got shape {arr.shape}")
        if arr.shape == (batch_size, prediction_length, num_quantiles):
            return arr
        if arr.shape == (batch_size, num_quantiles, prediction_length):
            return np.transpose(arr, (0, 2, 1))
        raise ValueError(
            "Unexpected quantile forecast shape "
            f"{arr.shape}; expected ({batch_size}, {prediction_length}, {num_quantiles}) "
            f"or ({batch_size}, {num_quantiles}, {prediction_length})"
        )

    @staticmethod
    def _make_strictly_increasing(values) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64).copy()
        for i in range(1, len(values)):
            if values[i] <= values[i - 1]:
                values[i] = np.nextafter(values[i - 1], np.inf)
        return values

    @staticmethod
    def _linear_interval(sampled_u: float, quantile_levels=None) -> tuple[int, int]:
        levels = np.asarray(DECILE_QUANTILE_LEVELS if quantile_levels is None else quantile_levels, dtype=np.float64)
        upper = int(np.searchsorted(levels, sampled_u, side="right"))
        upper = min(max(upper, 1), len(levels) - 1)
        lower = upper - 1
        return lower, upper

    @classmethod
    def _linear_quantile_sample(cls, quantile_series: np.ndarray, sampled_u: float, quantile_levels=None) -> np.ndarray:
        lower, upper = cls._linear_interval(sampled_u, quantile_levels)
        levels = np.asarray(DECILE_QUANTILE_LEVELS if quantile_levels is None else quantile_levels, dtype=np.float64)
        alpha = (float(sampled_u) - levels[lower]) / (levels[upper] - levels[lower])
        return quantile_series[:, lower] + alpha * (quantile_series[:, upper] - quantile_series[:, lower])

    def _linear_log_density(self, sampled_u: float, step_quantiles: np.ndarray, quantile_levels=None) -> float:
        levels = np.asarray(DECILE_QUANTILE_LEVELS if quantile_levels is None else quantile_levels, dtype=np.float64)
        q = self._make_strictly_increasing(step_quantiles)
        lower, upper = self._linear_interval(sampled_u, quantile_levels)
        derivative = (q[upper] - q[lower]) / (levels[upper] - levels[lower])
        if derivative <= 0.0 or not np.isfinite(derivative):
            return float(np.log(1e-12))
        density = 1.0 / np.clip(derivative, 1e-12, None)
        return float(np.log(np.clip(density, 1e-12, None)))

    def _log_density_from_quantiles(self, quantile_levels, step_quantiles, value) -> float:
        q = self._make_strictly_increasing(step_quantiles)
        p = np.asarray(quantile_levels, dtype=np.float64)
        if q.size < 2 or p.size != q.size or not np.isfinite(q).all():
            return float(np.log(1e-12))

        value = float(value)
        upper = int(np.searchsorted(q, value, side="right"))
        upper = min(max(upper, 1), len(q) - 1)
        lower = upper - 1
        derivative = (q[upper] - q[lower]) / (p[upper] - p[lower])
        if derivative <= 0.0 or not np.isfinite(derivative):
            return float(np.log(1e-12))
        density = 1.0 / np.clip(derivative, 1e-12, None)
        return float(np.log(np.clip(density, 1e-12, None)))

    @staticmethod
    def _to_decile_quantile_array(output, prediction_length: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(output).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D decile quantile output, got shape {arr.shape}")
        if arr.shape == (len(DECILE_QUANTILE_LEVELS), prediction_length):
            return arr.T
        if arr.shape == (prediction_length, len(DECILE_QUANTILE_LEVELS)):
            return arr
        raise ValueError(
            "Unexpected decile quantile shape "
            f"{arr.shape}; expected ({len(DECILE_QUANTILE_LEVELS)}, {prediction_length}) "
            f"or ({prediction_length}, {len(DECILE_QUANTILE_LEVELS)})"
        )

    @staticmethod
    def _to_decile_quantile_batch(output, batch_size: int, prediction_length: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(output).astype(np.float32)
        num_quantiles = len(DECILE_QUANTILE_LEVELS)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D decile quantile batch, got shape {arr.shape}")
        if arr.shape == (batch_size, prediction_length, num_quantiles):
            return arr
        if arr.shape == (batch_size, num_quantiles, prediction_length):
            return np.transpose(arr, (0, 2, 1))
        raise ValueError(
            "Unexpected decile quantile batch shape "
            f"{arr.shape}; expected ({batch_size}, {prediction_length}, {num_quantiles}) "
            f"or ({batch_size}, {num_quantiles}, {prediction_length})"
        )

    @staticmethod
    def _to_timesfm_full_forecast(full_forecast, prediction_length: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(full_forecast).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D TimesFM forecast, got shape {arr.shape}")
        if arr.shape[0] < prediction_length or arr.shape[1] != 10:
            raise ValueError(
                f"Unexpected TimesFM forecast shape {arr.shape}; expected at least "
                f"({prediction_length}, 10)"
            )
        return arr[:prediction_length]

    @staticmethod
    def _to_timesfm_full_batch(full_forecast, batch_size: int, prediction_length: int) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(full_forecast).astype(np.float32)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0, :, :]
        if arr.ndim == 2 and batch_size == 1:
            arr = arr.reshape(1, *arr.shape)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D TimesFM forecast batch, got shape {arr.shape}")
        if arr.shape[0] < batch_size or arr.shape[1] < prediction_length or arr.shape[2] != 10:
            raise ValueError(
                f"Unexpected TimesFM forecast batch shape {arr.shape}; expected "
                f"(>= {batch_size}, >= {prediction_length}, 10)"
            )
        return arr[:batch_size, :prediction_length, :]

    @staticmethod
    def _ensure_sample_shape(arr, num_samples: int, prediction_length: int, model_name: str) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(arr).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Unexpected {model_name} output shape: {arr.shape}")
        if arr.shape[0] != num_samples and arr.shape[1] == num_samples:
            arr = arr.T
        return arr[:num_samples, :prediction_length].astype(float)

    @staticmethod
    def _ensure_sample_batch_shape(arr, batch_size: int, num_samples: int, prediction_length: int, model_name: str) -> np.ndarray:
        arr = ChronosTSModel._as_numpy(arr).astype(np.float32)
        if arr.ndim == 2 and batch_size == 1:
            arr = arr.reshape(1, *ChronosTSModel._ensure_sample_shape(arr, num_samples, prediction_length, model_name).shape)
        if arr.ndim != 3:
            raise ValueError(f"Unexpected {model_name} batch output shape: {arr.shape}")
        if arr.shape[0] == batch_size and arr.shape[1] == num_samples:
            out = arr
        elif arr.shape[0] == batch_size and arr.shape[2] == num_samples:
            out = np.transpose(arr, (0, 2, 1))
        elif arr.shape[0] == num_samples and arr.shape[1] == batch_size:
            out = np.transpose(arr, (1, 0, 2))
        else:
            raise ValueError(
                f"Unexpected {model_name} batch output shape: {arr.shape}; "
                f"expected batch/sample axes ({batch_size}, {num_samples}, ...)"
            )
        return out[:, :num_samples, :prediction_length].astype(float)

    @staticmethod
    def _step_kde_densities(samples: np.ndarray, eval_points: np.ndarray = None) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2:
            raise ValueError(f"Expected [num_samples, prediction_length] samples, got shape {samples.shape}")
        eval_points = samples if eval_points is None else np.asarray(eval_points, dtype=np.float64)
        if eval_points.ndim == 1:
            eval_points = eval_points.reshape(1, -1)
        if eval_points.ndim != 2 or eval_points.shape[1] != samples.shape[1]:
            raise ValueError(
                "eval_points must have shape [num_eval, prediction_length], "
                f"got {eval_points.shape} for samples {samples.shape}"
            )

        densities = np.ones(eval_points.shape, dtype=np.float64)
        for step in range(samples.shape[1]):
            values = samples[:, step]
            points = eval_points[:, step]
            if len(values) < 2 or not np.isfinite(values).all() or np.allclose(values, values[0]):
                continue
            try:
                densities[:, step] = gaussian_kde(values)(points)
            except Exception:
                densities[:, step] = 1.0
        return np.clip(densities, 1e-12, None)

    @classmethod
    def _kde_log_likelihoods_for_points(cls, samples: np.ndarray, points: np.ndarray) -> np.ndarray:
        return np.log(cls._step_kde_densities(samples, points))

    def _to_context_tensor(self, context: List[float]) -> torch.Tensor:
        return torch.tensor(context, dtype=torch.float32).unsqueeze(0)

    @staticmethod
    def _impute_context(context: List[float]) -> List[float]:
        return LastValueImputation()(np.asarray(context, dtype=np.float64)).astype(float).tolist()

    def _align_sundial_context(self, context: List[float]) -> torch.Tensor:
        context = self._impute_context(context)
        input_token_len = int(getattr(self.pipeline.config, "input_token_len", 1))
        if input_token_len > 1:
            if len(context) < input_token_len:
                pad_value = context[0] if context else 0.0
                context = [pad_value] * (input_token_len - len(context)) + context
            else:
                aligned_len = (len(context) // input_token_len) * input_token_len
                context = context[-aligned_len:]
        return torch.tensor(context, dtype=self._model_dtype(), device=self._model_device())

    def _check_sundial_prediction_length(self, pred_len: int) -> None:
        max_output_len = max(getattr(self.pipeline.config, "output_token_lens", [pred_len]))
        if pred_len > max_output_len:
            raise ValueError(
                f"Sundial prediction_length={pred_len} exceeds single-patch output length {max_output_len}."
            )

    def _sundial_generate_samples(self, context: List[float], num_samples: int, pred_len: int) -> np.ndarray:
        self._check_sundial_prediction_length(pred_len)
        context_tensor = self._align_sundial_context(context)
        with torch.no_grad():
            outputs = self.pipeline(
                input_ids=context_tensor.unsqueeze(0),
                max_output_length=pred_len,
                num_samples=int(num_samples),
                revin=True,
                use_cache=False,
                return_dict=True,
            )
        arr = self._as_numpy(outputs.logits).astype(np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 2:
            if arr.shape[0] != num_samples and arr.shape[1] == num_samples:
                arr = arr.T
        elif arr.ndim == 3:
            arr = arr[0]
        else:
            raise ValueError(f"Unexpected Sundial output shape: {arr.shape}")
        if arr.ndim != 2:
            raise ValueError(f"Expected sample-major Sundial output, got shape {arr.shape}")
        if arr.shape[0] != num_samples and arr.shape[1] == num_samples:
            arr = arr.T
        return arr[:num_samples, :pred_len].astype(float)

    def _sundial_generate_samples_batch(self, contexts: List[List[float]], num_samples: int, pred_len: int) -> np.ndarray:
        self._check_sundial_prediction_length(pred_len)
        if not contexts:
            return np.empty((0, int(num_samples), int(pred_len)), dtype=float)

        aligned = [self._align_sundial_context(context) for context in contexts]
        out = [None] * len(contexts)
        groups = {}
        for idx, tensor in enumerate(aligned):
            groups.setdefault(int(tensor.numel()), []).append(idx)

        for indices in groups.values():
            input_ids = torch.stack([aligned[i] for i in indices], dim=0)
            flat_batch_size = len(indices) * int(num_samples)
            flat_input_ids = input_ids.repeat_interleave(int(num_samples), dim=0)
            means = flat_input_ids.mean(1, keepdim=True).detach()
            stdev = flat_input_ids.std(dim=1, keepdim=True, unbiased=False).detach()
            stdev = torch.where(stdev > 1e-2, stdev, torch.ones_like(stdev))
            normalized_input_ids = (flat_input_ids - means) / stdev
            with torch.no_grad():
                outputs = self.pipeline(
                    input_ids=normalized_input_ids,
                    max_output_length=pred_len,
                    num_samples=1,
                    revin=False,
                    use_cache=False,
                    return_dict=True,
                )
            predictions = outputs.logits
            if predictions.ndim == 3 and predictions.shape[1] == 1:
                predictions = predictions[:, 0, :]
            elif predictions.ndim == 1 and flat_batch_size == 1:
                predictions = predictions.reshape(1, -1)
            if predictions.ndim != 2 or predictions.shape[0] < flat_batch_size:
                raise ValueError(
                    f"Unexpected Sundial expanded-batch output shape: {tuple(predictions.shape)}; "
                    f"expected at least ({flat_batch_size}, {pred_len})"
                )
            predictions = predictions[:flat_batch_size, :pred_len] * stdev[:flat_batch_size] + means[:flat_batch_size]
            arr = self._as_numpy(predictions).astype(np.float32)
            batch_samples = arr.reshape(
                len(indices),
                int(num_samples),
                pred_len,
            )
            for pos, original_idx in enumerate(indices):
                out[original_idx] = batch_samples[pos]

        return np.stack(out, axis=0)

    def _timer_s1_predict_quantiles(self, context: List[float], pred_len: int) -> np.ndarray:
        context = self._impute_context(context)
        seqs = torch.tensor(context, dtype=torch.float32, device=self._model_device())
        seqs = seqs.to(dtype=self._model_dtype()).unsqueeze(0)
        with torch.no_grad():
            output = self.pipeline.generate(seqs, max_new_tokens=pred_len, revin=True)
        return self._to_decile_quantile_array(output, pred_len)

    def _timer_s1_predict_quantiles_batch(self, contexts: List[List[float]], pred_len: int) -> np.ndarray:
        if not contexts:
            return np.empty((0, int(pred_len), len(DECILE_QUANTILE_LEVELS)), dtype=np.float32)

        imputed = [self._impute_context(context) for context in contexts]
        out = [None] * len(contexts)
        groups = {}
        for idx, context in enumerate(imputed):
            groups.setdefault(len(context), []).append(idx)

        for indices in groups.values():
            seqs = torch.tensor(
                [imputed[i] for i in indices],
                dtype=torch.float32,
                device=self._model_device(),
            ).to(dtype=self._model_dtype())
            with torch.no_grad():
                output = self.pipeline.generate(seqs, max_new_tokens=pred_len, revin=True)
            batch_quantiles = self._to_decile_quantile_batch(
                output,
                batch_size=len(indices),
                prediction_length=pred_len,
            )
            for pos, original_idx in enumerate(indices):
                out[original_idx] = batch_quantiles[pos]

        return np.stack(out, axis=0)

    def _timesfm25_predict_full_forecast(self, context: List[float], pred_len: int) -> np.ndarray:
        self._ensure_timesfm25_horizon(pred_len)
        _, full_forecast = self.pipeline.forecast(
            horizon=pred_len,
            inputs=[np.asarray(context, dtype=np.float32)],
        )
        return self._to_timesfm_full_forecast(full_forecast, pred_len)

    def _timesfm25_predict_full_forecast_batch(self, contexts: List[List[float]], pred_len: int) -> np.ndarray:
        self._ensure_timesfm25_horizon(pred_len)
        _, full_forecast = self.pipeline.forecast(
            horizon=pred_len,
            inputs=[np.asarray(c, dtype=np.float32) for c in contexts],
        )
        return self._to_timesfm_full_batch(full_forecast, len(contexts), pred_len)

    def _aurora_generate_samples(self, context: List[float], num_samples: int, pred_len: int) -> np.ndarray:
        context = self._impute_context(context)
        context_tensor = torch.tensor(context, dtype=torch.float32, device=self._model_device())
        with torch.no_grad():
            output = self.pipeline.generate(
                inputs=context_tensor.unsqueeze(0),
                max_output_length=pred_len,
                num_samples=int(num_samples),
                inference_token_len=self.aurora_inference_token_len,
                revin=True,
            )
        return self._ensure_sample_shape(output, num_samples, pred_len, "Aurora")

    def _aurora_generate_samples_batch(self, contexts: List[List[float]], num_samples: int, pred_len: int) -> np.ndarray:
        if not contexts:
            return np.empty((0, int(num_samples), int(pred_len)), dtype=float)

        imputed = [self._impute_context(context) for context in contexts]
        out = [None] * len(contexts)
        groups = {}
        for idx, context in enumerate(imputed):
            groups.setdefault(len(context), []).append(idx)

        for indices in groups.values():
            context_tensor = torch.tensor(
                [imputed[i] for i in indices],
                dtype=torch.float32,
                device=self._model_device(),
            )
            with torch.no_grad():
                output = self.pipeline.generate(
                    inputs=context_tensor,
                    max_output_length=pred_len,
                    num_samples=int(num_samples),
                    inference_token_len=self.aurora_inference_token_len,
                    revin=True,
                )
            batch_samples = self._ensure_sample_batch_shape(
                output,
                batch_size=len(indices),
                num_samples=num_samples,
                prediction_length=pred_len,
                model_name="Aurora",
            )
            for pos, original_idx in enumerate(indices):
                out[original_idx] = batch_samples[pos]

        return np.stack(out, axis=0)

    def _chronos2_point_with_quantile_logprobs(self, context: List[float], pred_len: int) -> tuple[List[float], List[float]]:
        quantiles, point_forecast = self.pipeline.predict_quantiles(
            inputs=[torch.tensor(context, dtype=torch.float32)],
            prediction_length=pred_len,
            quantile_levels=self.quantile_levels,
            batch_size=self.batch_size,
        )
        quantile_arr = self._to_quantile_array(
            quantiles[0],
            prediction_length=pred_len,
            num_quantiles=len(self.quantile_levels),
        )
        point = np.asarray(self._to_1d_forecast(point_forecast[0]), dtype=np.float64)
        log_likelihoods = [
            self._log_density_from_quantiles(self.quantile_levels, step_quantiles, value)
            for step_quantiles, value in zip(quantile_arr, point)
        ]
        return point.astype(float).tolist(), log_likelihoods

    def _timer_s1_point_with_quantile_logprobs(self, context: List[float], pred_len: int) -> tuple[List[float], List[float]]:
        quantile_arr = self._timer_s1_predict_quantiles(context, pred_len)
        point = quantile_arr[:, TIMER_S1_MEDIAN_INDEX].astype(np.float64)
        log_likelihoods = [
            self._log_density_from_quantiles(DECILE_QUANTILE_LEVELS, step_quantiles, value)
            for step_quantiles, value in zip(quantile_arr, point)
        ]
        return point.astype(float).tolist(), log_likelihoods

    def _timesfm25_point_with_quantile_logprobs(self, context: List[float], pred_len: int) -> tuple[List[float], List[float]]:
        full_forecast = self._timesfm25_predict_full_forecast(context, pred_len)
        quantile_arr = full_forecast[:, 1:]
        point = full_forecast[:, TIMESFM25_MEDIAN_COLUMN].astype(np.float64)
        log_likelihoods = [
            self._log_density_from_quantiles(DECILE_QUANTILE_LEVELS, step_quantiles, value)
            for step_quantiles, value in zip(quantile_arr, point)
        ]
        return point.astype(float).tolist(), log_likelihoods

    def _legacy_point_with_quantile_logprobs(
        self,
        context: List[float],
        pred_len: int,
        num_samples: int,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
    ) -> tuple[List[float], List[float]]:
        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p
        quantile_levels = sorted({*self.quantile_levels, 0.5})

        quantile_forecast, _ = self.pipeline.predict_quantiles(
            self._to_context_tensor(context),
            prediction_length=pred_len,
            quantile_levels=quantile_levels,
            num_samples=int(num_samples),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        quantile_arr = self._to_quantile_array(
            quantile_forecast,
            prediction_length=pred_len,
            num_quantiles=len(quantile_levels),
        )
        median_idx = quantile_levels.index(0.5)
        point = quantile_arr[:, median_idx].astype(np.float64)
        log_likelihoods = [
            self._log_density_from_quantiles(quantile_levels, step_quantiles, value)
            for step_quantiles, value in zip(quantile_arr, point)
        ]
        return point.astype(float).tolist(), log_likelihoods

    def _legacy_point_with_quantile_logprobs_batch(
        self,
        contexts: List[List[float]],
        pred_len: int,
        num_samples: int,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
    ) -> tuple[List[List[float]], List[List[float]]]:
        if not contexts:
            return [], []
        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p
        quantile_levels = sorted({*self.quantile_levels, 0.5})

        quantile_forecast, _ = self.pipeline.predict_quantiles(
            self._to_context_batch_tensor(contexts),
            prediction_length=pred_len,
            quantile_levels=quantile_levels,
            num_samples=int(num_samples),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        quantile_batch = self._to_quantile_batch(
            quantile_forecast,
            batch_size=len(contexts),
            prediction_length=pred_len,
            num_quantiles=len(quantile_levels),
        )
        median_idx = quantile_levels.index(0.5)
        points = quantile_batch[:, :, median_idx].astype(np.float64)

        log_likelihoods = []
        for quantile_arr, point in zip(quantile_batch, points):
            log_likelihoods.append(
                [
                    self._log_density_from_quantiles(quantile_levels, step_quantiles, value)
                    for step_quantiles, value in zip(quantile_arr, point)
                ]
            )
        return points.astype(float).tolist(), log_likelihoods

    def _point_with_quantile_logprobs(self, context: List[float], pred_len: int) -> tuple[List[float], List[float]]:
        if self.backend == "chronos2":
            return self._chronos2_point_with_quantile_logprobs(context, pred_len)
        if self.backend == "timer_s1":
            return self._timer_s1_point_with_quantile_logprobs(context, pred_len)
        if self.backend == "timesfm25":
            return self._timesfm25_point_with_quantile_logprobs(context, pred_len)
        raise ValueError(f"Backend {self.backend} is not quantile-density based")

    def _legacy_generate_samples_with_logprobs(
        self,
        context: List[float],
        num_samples: int,
        pred_len: int,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
    ) -> Dict[str, Any]:
        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p

        context_tensor = self._to_context_tensor(context)
        token_ids, attention_mask, scale = self.pipeline.tokenizer.context_input_transform(
            context_tensor.cpu()
        )

        output = self.pipeline.model.model.generate(
            input_ids=token_ids.to(self._model_device()),
            attention_mask=attention_mask.to(self._model_device()),
            max_new_tokens=pred_len,
            num_return_sequences=num_samples,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            output_scores=True,
            return_dict_in_generate=True,
        )

        sampled_tokens = output.sequences[:, -pred_len:]
        logits = torch.stack(output.scores, dim=1)
        log_probs = torch.log_softmax(logits, dim=-1)
        chosen_token_log_probs = log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
        seq_log_probs = chosen_token_log_probs.sum(dim=-1)

        forecast_samples = self.pipeline.tokenizer.output_transform(
            sampled_tokens.detach().cpu(),
            scale,
        ).squeeze()
        if forecast_samples.ndim == 3 and forecast_samples.shape[0] == 1:
            forecast_samples = forecast_samples.squeeze(0)

        return {
            "sample_texts": forecast_samples.detach().cpu().numpy().astype(float).tolist(),
            "sample_tokens": sampled_tokens.detach().cpu().numpy().tolist(),
            "sample_log_likelihoods": chosen_token_log_probs.detach().cpu().numpy().astype(float).tolist(),
            "sample_log_probs": seq_log_probs.detach().cpu().numpy().astype(float).tolist(),
        }

    def _to_context_batch_tensor(self, contexts: List[List[float]]) -> torch.Tensor:
        if len(contexts) == 0:
            return torch.empty((0, 0), dtype=torch.float32)
        max_len = max(len(c) for c in contexts)
        batch = torch.full((len(contexts), max_len), torch.nan, dtype=torch.float32)
        for i, ctx in enumerate(contexts):
            if len(ctx) == 0:
                continue
            # Chronos expects left-padding with NaN for variable-length series.
            batch[i, -len(ctx) :] = torch.tensor(ctx, dtype=torch.float32)
        return batch

    def point_forecast(
        self,
        context: List[float],
        prediction_length: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        num_samples: int = None,
    ) -> List[float]:
        pred_len = prediction_length or self.prediction_length
        if self.backend == "sundial":
            num_samples = 20 if num_samples is None else int(num_samples)
            samples = self._sundial_generate_samples(context, num_samples, pred_len)
            return np.median(samples, axis=0).astype(float).tolist()
        if self.backend == "aurora":
            num_samples = 20 if num_samples is None else int(num_samples)
            samples = self._aurora_generate_samples(context, num_samples, pred_len)
            return np.median(samples, axis=0).astype(float).tolist()
        if self.backend == "timer_s1":
            quantiles = self._timer_s1_predict_quantiles(context, pred_len)
            return quantiles[:, TIMER_S1_MEDIAN_INDEX].astype(float).tolist()
        if self.backend == "timesfm25":
            forecast = self._timesfm25_predict_full_forecast(context, pred_len)
            return forecast[:, TIMESFM25_MEDIAN_COLUMN].astype(float).tolist()
        if self.backend == "chronos2":
            _, point_forecast = self.pipeline.predict_quantiles(
                inputs=[torch.tensor(context, dtype=torch.float32)],
                prediction_length=pred_len,
                quantile_levels=[0.5],
                batch_size=self.batch_size,
            )
            return self._to_1d_forecast(point_forecast[0])

        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p
        num_samples = 20 if num_samples is None else int(num_samples)
        context_tensor = self._to_context_tensor(context)
        quantile_forecast, _ = self.pipeline.predict_quantiles(
            context_tensor,
            prediction_length=pred_len,
            quantile_levels=[0.5],
            num_samples=num_samples,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        quantile_arr = self._to_quantile_array(
            quantile_forecast,
            prediction_length=pred_len,
            num_quantiles=1,
        )
        return quantile_arr[:, 0].astype(float).tolist()

    def point_forecast_batch(
        self,
        contexts: List[List[float]],
        prediction_length: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        num_samples: int = None,
    ) -> List[List[float]]:
        pred_len = prediction_length or self.prediction_length
        if self.backend == "sundial":
            if not contexts:
                return []
            num_samples = 20 if num_samples is None else int(num_samples)
            samples = self._sundial_generate_samples_batch(contexts, num_samples, pred_len)
            return np.median(samples, axis=1).astype(float).tolist()
        if self.backend == "aurora":
            if not contexts:
                return []
            num_samples = 20 if num_samples is None else int(num_samples)
            samples = self._aurora_generate_samples_batch(contexts, num_samples, pred_len)
            return np.median(samples, axis=1).astype(float).tolist()
        if self.backend == "timer_s1":
            quantiles = self._timer_s1_predict_quantiles_batch(contexts, pred_len)
            return quantiles[:, :, TIMER_S1_MEDIAN_INDEX].astype(float).tolist()
        if self.backend == "timesfm25":
            if not contexts:
                return []
            forecasts = self._timesfm25_predict_full_forecast_batch(contexts, pred_len)
            return forecasts[:, :, TIMESFM25_MEDIAN_COLUMN].astype(float).tolist()
        if self.backend == "chronos2":
            if not contexts:
                return []
            input_contexts = [torch.tensor(c, dtype=torch.float32) for c in contexts]
            _, point_forecasts = self.pipeline.predict_quantiles(
                inputs=input_contexts,
                prediction_length=pred_len,
                quantile_levels=[0.5],
                batch_size=self.batch_size,
            )
            return [self._to_1d_forecast(point_forecasts[i]) for i in range(len(contexts))]

        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p
        num_samples = 20 if num_samples is None else int(num_samples)
        context_batch = self._to_context_batch_tensor(contexts)
        if context_batch.numel() == 0:
            return []

        quantile_forecasts, _ = self.pipeline.predict_quantiles(
            context_batch,
            prediction_length=pred_len,
            quantile_levels=[0.5],
            num_samples=num_samples,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        arr = self._to_quantile_batch(
            quantile_forecasts,
            batch_size=len(contexts),
            prediction_length=pred_len,
            num_quantiles=1,
        )
        return arr[:, :, 0].astype(float).tolist()

    def point_forecast_with_logprobs_batch(
        self,
        contexts: List[List[float]],
        prediction_length: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        num_samples: int = None,
    ) -> Dict[str, Any]:
        pred_len = prediction_length or self.prediction_length
        num_samples = 20 if num_samples is None else int(num_samples)
        greedy_texts = []
        greedy_log_likelihoods = []
        greedy_tokens = []

        if self.backend in {"sundial", "aurora"}:
            samples_batch = (
                self._sundial_generate_samples_batch(contexts, num_samples, pred_len)
                if self.backend == "sundial"
                else self._aurora_generate_samples_batch(contexts, num_samples, pred_len)
            )
            for samples in samples_batch:
                point = np.median(samples, axis=0).astype(float)
                log_likelihoods = self._kde_log_likelihoods_for_points(samples, point)[0]
                greedy_texts.append(point.tolist())
                greedy_log_likelihoods.append(log_likelihoods.astype(float).tolist())
                greedy_tokens.append(list(range(pred_len)))
            return {
                "greedy_texts": greedy_texts,
                "greedy_log_likelihoods": greedy_log_likelihoods,
                "greedy_tokens": greedy_tokens,
            }

        if self.backend in {"chronos2", "timer_s1", "timesfm25"}:
            if self.backend == "chronos2":
                input_contexts = [torch.tensor(context, dtype=torch.float32) for context in contexts]
                quantiles, point_forecasts = self.pipeline.predict_quantiles(
                    inputs=input_contexts,
                    prediction_length=pred_len,
                    quantile_levels=self.quantile_levels,
                    batch_size=self.batch_size,
                )
                quantile_batch = self._to_quantile_batch(
                    quantiles,
                    batch_size=len(contexts),
                    prediction_length=pred_len,
                    num_quantiles=len(self.quantile_levels),
                )
                points = [np.asarray(self._to_1d_forecast(point_forecasts[i]), dtype=np.float64) for i in range(len(contexts))]
                levels = self.quantile_levels
            elif self.backend == "timer_s1":
                quantile_batch = self._timer_s1_predict_quantiles_batch(contexts, pred_len)
                points = [quantile_batch[i, :, TIMER_S1_MEDIAN_INDEX].astype(np.float64) for i in range(len(contexts))]
                levels = DECILE_QUANTILE_LEVELS
            else:
                full_forecasts = self._timesfm25_predict_full_forecast_batch(contexts, pred_len)
                quantile_batch = full_forecasts[:, :, 1:]
                points = [full_forecasts[i, :, TIMESFM25_MEDIAN_COLUMN].astype(np.float64) for i in range(len(contexts))]
                levels = DECILE_QUANTILE_LEVELS

            for quantile_arr, point in zip(quantile_batch, points):
                log_likelihoods = [
                    self._log_density_from_quantiles(levels, step_quantiles, value)
                    for step_quantiles, value in zip(quantile_arr, point)
                ]
                greedy_texts.append(point.astype(float).tolist())
                greedy_log_likelihoods.append([float(v) for v in log_likelihoods])
                greedy_tokens.append(list(range(pred_len)))
            return {
                "greedy_texts": greedy_texts,
                "greedy_log_likelihoods": greedy_log_likelihoods,
                "greedy_tokens": greedy_tokens,
            }

        greedy_texts, greedy_log_likelihoods = self._legacy_point_with_quantile_logprobs_batch(
            contexts=contexts,
            pred_len=pred_len,
            num_samples=num_samples,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        greedy_tokens = [list(range(pred_len)) for _ in greedy_texts]
        greedy_log_likelihoods = [[float(v) for v in item] for item in greedy_log_likelihoods]
        return {
            "greedy_texts": greedy_texts,
            "greedy_log_likelihoods": greedy_log_likelihoods,
            "greedy_tokens": greedy_tokens,
        }

    def sample_forecasts_with_logprobs(
        self,
        context: List[float],
        num_samples: int,
        prediction_length: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        pred_len = prediction_length or self.prediction_length
        if self.backend in {"chronos2", "sundial", "timer_s1", "timesfm25", "aurora"}:
            sampled = self.sample_forecasts_with_logprobs_batch(
                [context],
                num_samples=num_samples,
                prediction_length=pred_len,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed_offset=seed_offset,
            )
            return {key: value[0] for key, value in sampled.items()}

        return self._legacy_generate_samples_with_logprobs(
            context=context,
            num_samples=num_samples,
            pred_len=pred_len,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    def sample_forecasts_with_logprobs_batch(
        self,
        contexts: List[List[float]],
        num_samples: int,
        prediction_length: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        pred_len = prediction_length or self.prediction_length
        if self.backend in {"sundial", "aurora"}:
            samples_batch = (
                self._sundial_generate_samples_batch(contexts, num_samples, pred_len)
                if self.backend == "sundial"
                else self._aurora_generate_samples_batch(contexts, num_samples, pred_len)
            )
            sample_texts = []
            sample_tokens = []
            sample_log_likelihoods = []
            sample_log_probs = []
            for samples in samples_batch:
                step_densities = self._step_kde_densities(samples)
                log_likelihoods = np.log(step_densities)
                sample_texts.append(samples.astype(float).tolist())
                sample_tokens.append([list(range(pred_len)) for _ in range(num_samples)])
                sample_log_likelihoods.append(log_likelihoods.astype(float).tolist())
                sample_log_probs.append(np.sum(log_likelihoods, axis=1).astype(float).tolist())
            return {
                "sample_texts": sample_texts,
                "sample_tokens": sample_tokens,
                "sample_log_likelihoods": sample_log_likelihoods,
                "sample_log_probs": sample_log_probs,
            }
        if self.backend in {"chronos2", "timer_s1", "timesfm25"}:
            return self._sample_forecasts_with_logprobs_batch_quantile_backend(
                contexts=contexts,
                num_samples=num_samples,
                prediction_length=pred_len,
                seed_offset=seed_offset,
            )

        temperature = self.generation_parameters.temperature if temperature is None else temperature
        top_k = self.generation_parameters.top_k if top_k is None else top_k
        top_p = self.generation_parameters.top_p if top_p is None else top_p
        context_batch = self._to_context_batch_tensor(contexts)
        if context_batch.numel() == 0:
            return {
                "sample_texts": [],
                "sample_tokens": [],
                "sample_log_likelihoods": [],
                "sample_log_probs": [],
            }

        batch_size = context_batch.shape[0]
        token_ids, attention_mask, scale = self.pipeline.tokenizer.context_input_transform(
            context_batch.cpu()
        )

        output = self.pipeline.model.model.generate(
            input_ids=token_ids.to(self._model_device()),
            attention_mask=attention_mask.to(self._model_device()),
            max_new_tokens=pred_len,
            num_return_sequences=num_samples,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            output_scores=True,
            return_dict_in_generate=True,
        )

        # Flattened on return_sequences axis: [B*num_samples, pred_len]
        sampled_tokens_flat = output.sequences[:, -pred_len:]
        logits = torch.stack(output.scores, dim=1)
        log_probs = torch.log_softmax(logits, dim=-1)
        chosen_token_log_probs_flat = log_probs.gather(
            -1, sampled_tokens_flat.unsqueeze(-1)
        ).squeeze(-1)
        seq_log_probs_flat = chosen_token_log_probs_flat.sum(dim=-1)

        sampled_tokens = sampled_tokens_flat.reshape(batch_size, num_samples, pred_len)
        chosen_token_log_probs = chosen_token_log_probs_flat.reshape(
            batch_size, num_samples, pred_len
        )
        seq_log_probs = seq_log_probs_flat.reshape(batch_size, num_samples)

        # Decode per item to avoid scale broadcasting pitfalls.
        sample_texts = []
        sample_tokens = []
        sample_log_likelihoods = []
        sample_log_probs = []
        sampled_tokens_cpu = sampled_tokens.detach().cpu()

        for b in range(batch_size):
            scale_b = scale[b : b + 1]
            decoded = self.pipeline.tokenizer.output_transform(
                sampled_tokens_cpu[b],
                scale_b,
            ).squeeze()
            if decoded.ndim == 3 and decoded.shape[0] == 1:
                decoded = decoded.squeeze(0)
            sample_texts.append(decoded.detach().cpu().numpy().astype(float).tolist())
            sample_tokens.append(sampled_tokens_cpu[b].numpy().tolist())
            sample_log_likelihoods.append(
                chosen_token_log_probs[b].detach().cpu().numpy().astype(float).tolist()
            )
            sample_log_probs.append(seq_log_probs[b].detach().cpu().numpy().astype(float).tolist())

        return {
            "sample_texts": sample_texts,
            "sample_tokens": sample_tokens,
            "sample_log_likelihoods": sample_log_likelihoods,
            "sample_log_probs": sample_log_probs,
        }

    def _sample_quantile_series(
        self,
        quantile_series: np.ndarray,
        quantile_levels: List[float],
        rng,
    ) -> tuple[List[float], List[float]]:
        sampled_u = float(rng.uniform(self.sample_u_low, self.sample_u_high))
        patch_values = self._linear_quantile_sample(
            quantile_series,
            sampled_u,
            quantile_levels=quantile_levels,
        )
        log_likelihoods = [
            self._linear_log_density(sampled_u, step_quantiles, quantile_levels=quantile_levels)
            for step_quantiles in quantile_series
        ]
        return [float(v) for v in patch_values], log_likelihoods

    def _chronos2_predict_quantiles(self, context: torch.Tensor, pred_len: int) -> np.ndarray:
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs=[context],
            prediction_length=pred_len,
            quantile_levels=self.quantile_levels,
            batch_size=self.batch_size,
        )
        return self._to_quantile_array(
            quantiles[0],
            prediction_length=pred_len,
            num_quantiles=len(self.quantile_levels),
        )

    def _chronos2_predict_quantiles_batch(self, contexts: List[List[float]], pred_len: int) -> np.ndarray:
        input_contexts = [
            context if isinstance(context, torch.Tensor) else torch.tensor(context, dtype=torch.float32)
            for context in contexts
        ]
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs=input_contexts,
            prediction_length=pred_len,
            quantile_levels=self.quantile_levels,
            batch_size=self.batch_size,
        )
        return self._to_quantile_batch(
            quantiles,
            batch_size=len(contexts),
            prediction_length=pred_len,
            num_quantiles=len(self.quantile_levels),
        )

    def _sample_one_chronos2(
        self,
        context: List[float],
        pred_len: int,
        rng,
        first_quantile_arr: np.ndarray = None,
    ) -> tuple[List[float], List[float]]:
        sampled_values = []
        log_likelihoods = []
        rolling_context = torch.tensor(context, dtype=torch.float32)

        is_first_block = True
        while len(sampled_values) < pred_len:
            if is_first_block and first_quantile_arr is not None:
                quantile_arr = first_quantile_arr
            else:
                quantile_arr = self._chronos2_predict_quantiles(rolling_context, self.multi_step_length)
            is_first_block = False

            use_len = min(self.multi_step_length, pred_len - len(sampled_values))
            patch_values, patch_log_likelihoods = self._sample_quantile_series(
                quantile_arr[:use_len],
                self.quantile_levels,
                rng,
            )
            sampled_values.extend(patch_values)
            log_likelihoods.extend(patch_log_likelihoods)
            rolling_context = torch.cat(
                [rolling_context.cpu(), torch.tensor(patch_values, dtype=rolling_context.dtype)],
                dim=0,
            )
        return sampled_values, log_likelihoods

    def _sample_one_timer_s1(
        self,
        context: List[float],
        pred_len: int,
        rng,
        first_quantile_arr: np.ndarray = None,
    ) -> tuple[List[float], List[float]]:
        sampled_values = []
        log_likelihoods = []
        rolling_context = self._impute_context(context)
        is_first_block = True

        while len(sampled_values) < pred_len:
            if is_first_block and first_quantile_arr is not None:
                quantile_arr = first_quantile_arr
            else:
                quantile_arr = self._timer_s1_predict_quantiles(rolling_context, self.multi_step_length)
            is_first_block = False

            use_len = min(self.multi_step_length, pred_len - len(sampled_values))
            patch_values, patch_log_likelihoods = self._sample_quantile_series(
                quantile_arr[:use_len],
                DECILE_QUANTILE_LEVELS,
                rng,
            )
            sampled_values.extend(patch_values)
            log_likelihoods.extend(patch_log_likelihoods)
            rolling_context = [*rolling_context, *patch_values]

        return sampled_values, log_likelihoods

    def _sample_one_timesfm25(
        self,
        context: List[float],
        pred_len: int,
        rng,
        first_full_forecast: np.ndarray = None,
    ) -> tuple[List[float], List[float]]:
        self._compile_timesfm25(max_horizon=self.multi_step_length)
        sampled_values = []
        log_likelihoods = []
        rolling_context = np.asarray(context, dtype=np.float32)
        is_first_block = True

        while len(sampled_values) < pred_len:
            if is_first_block and first_full_forecast is not None:
                full_forecast = first_full_forecast
            else:
                full_forecast = self._timesfm25_predict_full_forecast(
                    rolling_context.tolist(),
                    self.multi_step_length,
                )
            is_first_block = False

            use_len = min(self.multi_step_length, pred_len - len(sampled_values))
            patch_values, patch_log_likelihoods = self._sample_quantile_series(
                full_forecast[:use_len, 1:],
                DECILE_QUANTILE_LEVELS,
                rng,
            )
            sampled_values.extend(patch_values)
            log_likelihoods.extend(patch_log_likelihoods)
            rolling_context = np.concatenate([rolling_context, np.asarray(patch_values, dtype=np.float32)])

        return sampled_values, log_likelihoods

    def _sample_one_quantile_backend(
        self,
        context: List[float],
        pred_len: int,
        rng,
        first_forecast: np.ndarray = None,
    ) -> tuple[List[float], List[float]]:
        if self.backend == "chronos2":
            return self._sample_one_chronos2(context, pred_len, rng, first_quantile_arr=first_forecast)
        if self.backend == "timer_s1":
            return self._sample_one_timer_s1(context, pred_len, rng, first_quantile_arr=first_forecast)
        if self.backend == "timesfm25":
            return self._sample_one_timesfm25(context, pred_len, rng, first_full_forecast=first_forecast)
        raise ValueError(f"Backend {self.backend} is not quantile-sampling based")

    def _first_forecast_for_quantile_backend(self, context: List[float]) -> np.ndarray:
        if self.backend == "chronos2":
            rolling_context = torch.tensor(context, dtype=torch.float32)
            return self._chronos2_predict_quantiles(rolling_context, self.multi_step_length)
        if self.backend == "timer_s1":
            return self._timer_s1_predict_quantiles(context, self.multi_step_length)
        if self.backend == "timesfm25":
            self._compile_timesfm25(max_horizon=self.multi_step_length)
            return self._timesfm25_predict_full_forecast(context, self.multi_step_length)
        raise ValueError(f"Backend {self.backend} is not quantile-sampling based")

    def _sample_forecasts_with_logprobs_batch_quantile_backend(
        self,
        contexts: List[List[float]],
        num_samples: int,
        prediction_length: int,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        if self.backend == "timesfm25":
            return self._sample_forecasts_with_logprobs_batch_timesfm25(
                contexts=contexts,
                num_samples=num_samples,
                prediction_length=prediction_length,
                seed_offset=seed_offset,
            )
        if self.backend in {"chronos2", "timer_s1"}:
            return self._sample_forecasts_with_logprobs_batch_autoreg_quantile(
                contexts=contexts,
                num_samples=num_samples,
                prediction_length=prediction_length,
                seed_offset=seed_offset,
            )

        sample_texts = []
        sample_tokens = []
        sample_log_likelihoods = []
        sample_log_probs = []

        for bidx, context in enumerate(contexts):
            ctx_samples = []
            ctx_tokens = []
            ctx_log_likelihoods = []
            ctx_log_probs = []
            first_forecast = None
            if num_samples > 0 and prediction_length > 0:
                first_forecast = self._first_forecast_for_quantile_backend(context)
            for sidx in range(num_samples):
                rng = np.random.default_rng(self.seed + int(seed_offset) + bidx * num_samples + sidx)
                values, log_likelihoods = self._sample_one_quantile_backend(
                    context,
                    prediction_length,
                    rng,
                    first_forecast=first_forecast,
                )
                ctx_samples.append(values)
                # Use synthetic per-step ids only to preserve downstream shapes.
                ctx_tokens.append(list(range(prediction_length)))
                ctx_log_likelihoods.append(log_likelihoods)
                ctx_log_probs.append(float(np.sum(log_likelihoods)))
            sample_texts.append(ctx_samples)
            sample_tokens.append(ctx_tokens)
            sample_log_likelihoods.append(ctx_log_likelihoods)
            sample_log_probs.append(ctx_log_probs)

        return {
            "sample_texts": sample_texts,
            "sample_tokens": sample_tokens,
            "sample_log_likelihoods": sample_log_likelihoods,
            "sample_log_probs": sample_log_probs,
        }

    def _predict_autoreg_quantiles_batch(self, contexts: List[List[float]], pred_len: int) -> tuple[np.ndarray, List[float]]:
        if self.backend == "chronos2":
            return self._chronos2_predict_quantiles_batch(contexts, pred_len), self.quantile_levels
        if self.backend == "timer_s1":
            return self._timer_s1_predict_quantiles_batch(contexts, pred_len), DECILE_QUANTILE_LEVELS
        raise ValueError(f"Backend {self.backend} is not handled by autoregressive quantile batch sampling")

    def _sample_forecasts_with_logprobs_batch_autoreg_quantile(
        self,
        contexts: List[List[float]],
        num_samples: int,
        prediction_length: int,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        if not contexts:
            return {
                "sample_texts": [],
                "sample_tokens": [],
                "sample_log_likelihoods": [],
                "sample_log_probs": [],
            }

        batch_size = len(contexts)
        num_samples = int(num_samples)
        prediction_length = int(prediction_length)
        sample_texts = [[[] for _ in range(num_samples)] for _ in range(batch_size)]
        sample_log_likelihoods = [[[] for _ in range(num_samples)] for _ in range(batch_size)]
        rolling_contexts = [
            [
                np.asarray(
                    self._impute_context(context) if self.backend == "timer_s1" else context,
                    dtype=np.float32,
                )
                for _ in range(num_samples)
            ]
            for context in contexts
        ]
        rngs = [
            [
                np.random.default_rng(self.seed + int(seed_offset) + bidx * num_samples + sidx)
                for sidx in range(num_samples)
            ]
            for bidx in range(batch_size)
        ]

        generated = 0
        while generated < prediction_length:
            use_len = min(self.multi_step_length, prediction_length - generated)
            if generated == 0:
                forecast_batch, quantile_levels = self._predict_autoreg_quantiles_batch(
                    contexts,
                    self.multi_step_length,
                )
                flat_indices = [
                    (bidx, sidx)
                    for bidx in range(batch_size)
                    for sidx in range(num_samples)
                ]
            else:
                flat_contexts = []
                flat_indices = []
                for bidx in range(batch_size):
                    for sidx in range(num_samples):
                        flat_contexts.append(rolling_contexts[bidx][sidx].tolist())
                        flat_indices.append((bidx, sidx))
                flat_forecasts, quantile_levels = self._predict_autoreg_quantiles_batch(
                    flat_contexts,
                    self.multi_step_length,
                )

            for flat_pos, (bidx, sidx) in enumerate(flat_indices):
                quantile_arr = forecast_batch[bidx] if generated == 0 else flat_forecasts[flat_pos]
                patch_values, patch_log_likelihoods = self._sample_quantile_series(
                    quantile_arr[:use_len],
                    quantile_levels,
                    rngs[bidx][sidx],
                )
                sample_texts[bidx][sidx].extend(patch_values)
                sample_log_likelihoods[bidx][sidx].extend(patch_log_likelihoods)
                rolling_contexts[bidx][sidx] = np.concatenate(
                    [
                        rolling_contexts[bidx][sidx],
                        np.asarray(patch_values, dtype=np.float32),
                    ]
                )

            generated += use_len

        sample_tokens = [
            [list(range(prediction_length)) for _ in range(num_samples)]
            for _ in range(batch_size)
        ]
        sample_log_probs = [
            [float(np.sum(sample_log_likelihoods[bidx][sidx])) for sidx in range(num_samples)]
            for bidx in range(batch_size)
        ]

        return {
            "sample_texts": sample_texts,
            "sample_tokens": sample_tokens,
            "sample_log_likelihoods": sample_log_likelihoods,
            "sample_log_probs": sample_log_probs,
        }

    def _sample_forecasts_with_logprobs_batch_timesfm25(
        self,
        contexts: List[List[float]],
        num_samples: int,
        prediction_length: int,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        if not contexts:
            return {
                "sample_texts": [],
                "sample_tokens": [],
                "sample_log_likelihoods": [],
                "sample_log_probs": [],
            }

        self._compile_timesfm25(max_horizon=self.multi_step_length)
        batch_size = len(contexts)
        num_samples = int(num_samples)
        prediction_length = int(prediction_length)

        sample_texts = [[[] for _ in range(num_samples)] for _ in range(batch_size)]
        sample_log_likelihoods = [[[] for _ in range(num_samples)] for _ in range(batch_size)]
        rolling_contexts = [
            [np.asarray(context, dtype=np.float32) for _ in range(num_samples)]
            for context in contexts
        ]
        rngs = [
            [
                np.random.default_rng(self.seed + int(seed_offset) + bidx * num_samples + sidx)
                for sidx in range(num_samples)
            ]
            for bidx in range(batch_size)
        ]

        generated = 0
        while generated < prediction_length:
            use_len = min(self.multi_step_length, prediction_length - generated)
            if generated == 0:
                forecast_batch = self._timesfm25_predict_full_forecast_batch(
                    contexts,
                    self.multi_step_length,
                )
                flat_indices = [
                    (bidx, sidx)
                    for bidx in range(batch_size)
                    for sidx in range(num_samples)
                ]
            else:
                flat_contexts = []
                flat_indices = []
                for bidx in range(batch_size):
                    for sidx in range(num_samples):
                        flat_contexts.append(rolling_contexts[bidx][sidx].tolist())
                        flat_indices.append((bidx, sidx))
                flat_forecasts = self._timesfm25_predict_full_forecast_batch(
                    flat_contexts,
                    self.multi_step_length,
                )

            for flat_pos, (bidx, sidx) in enumerate(flat_indices):
                full_forecast = forecast_batch[bidx] if generated == 0 else flat_forecasts[flat_pos]
                patch_values, patch_log_likelihoods = self._sample_quantile_series(
                    full_forecast[:use_len, 1:],
                    DECILE_QUANTILE_LEVELS,
                    rngs[bidx][sidx],
                )
                sample_texts[bidx][sidx].extend(patch_values)
                sample_log_likelihoods[bidx][sidx].extend(patch_log_likelihoods)
                rolling_contexts[bidx][sidx] = np.concatenate(
                    [
                        rolling_contexts[bidx][sidx],
                        np.asarray(patch_values, dtype=np.float32),
                    ]
                )

            generated += use_len

        sample_tokens = [
            [list(range(prediction_length)) for _ in range(num_samples)]
            for _ in range(batch_size)
        ]
        sample_log_probs = [
            [float(np.sum(sample_log_likelihoods[bidx][sidx])) for sidx in range(num_samples)]
            for bidx in range(batch_size)
        ]

        return {
            "sample_texts": sample_texts,
            "sample_tokens": sample_tokens,
            "sample_log_likelihoods": sample_log_likelihoods,
            "sample_log_probs": sample_log_probs,
        }

    def generate_texts(self, input_texts: List[List[float]], **args) -> List[Any]:
        n = int(args.get("n", 1))
        prediction_length = int(args.get("max_new_tokens", self.prediction_length))
        if n == 1:
            return self.point_forecast_batch(input_texts, prediction_length=prediction_length)

        sampled = self.sample_forecasts_with_logprobs_batch(
            input_texts,
            num_samples=n,
            prediction_length=prediction_length,
        )
        return sampled["sample_texts"]

    def generate(self, **args):
        raise NotImplementedError("ChronosTSModel does not expose HF generate() interface.")

    def __call__(self, **args):
        raise NotImplementedError("ChronosTSModel does not expose direct forward() interface.")
