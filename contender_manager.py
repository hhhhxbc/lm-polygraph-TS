import os
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from gluonts.transform import LastValueImputation
from hydra.core.hydra_config import HydraConfig

from lm_polygraph.utils.dataset import Dataset
from lm_polygraph.utils.manager import UEManager
from lm_polygraph.utils.builder_enviroment_stat_calculator import BuilderEnvironmentStatCalculator
from lm_polygraph.utils.factory_stat_calculator import StatCalculatorContainer
from lm_polygraph.utils.generation_parameters import GenerationParameters

from lm_polygraph.model_adapters.chronos_ts_model import ChronosTSModel

from lm_polygraph.estimators.semantic_entropy import SemanticEntropy
from lm_polygraph.estimators.eig_val_laplacian import EigValLaplacian
from lm_polygraph.estimators.deg_mat import DegMat
from lm_polygraph.estimators.eccentricity import Eccentricity
from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.estimators.monte_carlo_sequence_entropy import MonteCarloSequenceEntropy
from lm_polygraph.estimators.semantic_density import SemanticDensity
from lm_polygraph.estimators.sar import SAR

from lm_polygraph.generation_metrics.mae import MAEMetric
from lm_polygraph.generation_metrics.mase import MASEMetric
from lm_polygraph.ue_metrics.pearson_corr import PearsonCorrelation
from lm_polygraph.ue_metrics.spearman_corr import SpearmanCorrelation
from lm_polygraph.ue_metrics.aurc_regression import RegressionAURC


def _to_abs(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else Path.cwd() / p)


def get_inference_output_name(cfg):
    if HydraConfig.initialized():
        inference_choice = HydraConfig.get().runtime.choices.get("inference", None)
        print(f"Inference choice from Hydra: {inference_choice}")
        if inference_choice:
            return inference_choice

    fallback = cfg.inference.get("dataset_name", "inference")
    if cfg.inference.get("subset", None):
        return f"{fallback}-{cfg.inference.subset}"
    if cfg.inference.get("target_col", "target") != "target":
        return f"{fallback}-{cfg.inference.target_col}"
    return fallback


def _resolve_output_dir(cfg) -> str:
    inference_name = get_inference_output_name(cfg)
    return _to_abs(f"./output/{cfg.exp_name}/{inference_name}/{cfg.model_name}")


def _safe_float_list(values):
    for v in values:
        if not isinstance(v, (int, float)):
            raise ValueError(f"Non-numeric value found: {v} in series {values}")
    return values


def _requires_nan_imputation(cfg) -> bool:
    model_name = str(cfg.model_name).lower()
    return any(name in model_name for name in ("sundial", "timer-s1", "timer_s1", "aurora"))


def _impute_context_last_value(context):
    return LastValueImputation()(np.asarray(context, dtype=np.float64)).astype(float).tolist()


def _period_compatible_freq(freq):
    if freq is None:
        return None

    freq = str(freq)
    upper = freq.upper()
    if upper in {"ME", "MS", "M"}:
        return "M"
    if upper.startswith(("QE", "QS")) or upper == "Q":
        return "Q"
    if upper.startswith(("YE", "YS")) or upper == "Y":
        return "Y"
    return freq


def _infer_dataset_freq(ds):
    if len(ds) == 0 or "timestamp" not in ds[0]:
        return None

    timestamps = ds[0]["timestamp"]
    if timestamps is None or len(timestamps) == 0:
        return None

    return _period_compatible_freq(pd.DatetimeIndex(timestamps).to_period()[0].freqstr)


def _save_tsv_outputs(output_dir: str, cfg, man) -> None:
    metrics_path = os.path.join(output_dir, f"metrics_{cfg.result_name}.tsv")
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["level", "estimator", "generation_metric", "ue_metric", "value"])
        for key, value in man.metrics.items():
            level, estimator, generation_metric, ue_metric = key
            writer.writerow([level, estimator, generation_metric, ue_metric, value])

    estimations_path = os.path.join(output_dir, f"estimations_{cfg.result_name}.tsv")
    with open(estimations_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["level", "estimator", "sample_idx", "ue_value"])
        for (level, estimator), values in man.estimations.items():
            for idx, val in enumerate(values):
                writer.writerow([level, estimator, idx, val])

    gen_metrics_path = os.path.join(output_dir, f"generation_metrics_{cfg.result_name}.tsv")
    with open(gen_metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["level", "generation_metric", "sample_idx", "value"])
        for (level, generation_metric), values in man.gen_metrics.items():
            for idx, val in enumerate(values):
                writer.writerow([level, generation_metric, idx, val])


def bootstraping_for_std(ue, metric, ue_metric, num_runs: int = 1000, rng=None):
    ue = np.asarray(ue, dtype=np.float64)
    metric = np.asarray(metric, dtype=np.float64)
    valid = np.isfinite(ue) & np.isfinite(metric)
    ue = ue[valid]
    metric = metric[valid]
    if ue.size == 0:
        return 0.0

    rng = np.random.default_rng() if rng is None else rng
    mean_values = []
    for _ in range(num_runs):
        s = rng.integers(0, len(ue), size=len(ue))
        val = float(ue_metric(ue[s], metric[s]))
        if np.isfinite(val):
            mean_values.append(val)
    if not mean_values:
        return 0.0
    mean_values = np.array(mean_values)
    sorted_mean_values = np.sort(mean_values)
    lo = int(0.05 * len(sorted_mean_values))
    hi = int(0.95 * len(sorted_mean_values))
    trimmed = sorted_mean_values[lo:hi] if hi > lo else sorted_mean_values
    return float(trimmed.std())


def _add_naurc_std_metrics(cfg, man) -> None:
    if not bool(getattr(cfg, "need_std", False)):
        return

    metric = RegressionAURC(normalized=True)
    metric_name = str(metric)
    num_runs = int(getattr(cfg, "std_num_runs", 1000))
    rng = np.random.default_rng(int(getattr(cfg, "std_seed", 0)))
    for (gen_level, gen_name), generation_metric in man.gen_metrics.items():
        generation_metric = np.asarray(generation_metric, dtype=np.float64)
        for (est_level, est_name), estimator_values in man.estimations.items():
            if gen_level != est_level:
                continue
            if len(estimator_values) != len(generation_metric):
                continue
            print(
                f"Computing {metric_name}_STD for estimator={est_name}, "
                f"generation_metric={gen_name}, n={len(generation_metric)}, runs={num_runs}"
            )
            std = bootstraping_for_std(
                np.asarray(estimator_values, dtype=np.float64),
                generation_metric,
                metric,
                num_runs=num_runs,
                rng=rng,
            )
            man.metrics[est_level, est_name, gen_name, f"{metric_name}_STD"] = std


def _build_ts_dataset(cfg) -> Dataset:
    ds = load_dataset(
        cfg.inference.dataset_repo,
        cfg.inference.dataset_name,
        split=cfg.inference.split,
    )

    ids = []
    contexts = []
    targets = []

    context_length = int(cfg.inference.context_length)
    prediction_length = int(cfg.inference.prediction_length)
    max_items = cfg.inference.max_items
    subset = cfg.inference.get("subset", None)

    if subset is not None and not any("subset" in row for row in ds):
        raise ValueError("Subset filtering is enabled but 'subset' column is missing in the dataset.")

    for idx, row in enumerate(ds):
        if max_items is not None and len(ids) >= int(max_items):
            break

        if cfg.inference.target_col not in row:
            continue

        if subset is not None and row["subset"] != subset:
            continue

        series = _safe_float_list(row[cfg.inference.target_col])
        if len(series) < prediction_length:
            continue

        split_idx = len(series) - prediction_length
        if split_idx <= 0:
            continue

        ids.append(row["id"] if "id" in row else idx)
        start_idx = max(0, split_idx - context_length)
        context = series[start_idx:split_idx]
        if _requires_nan_imputation(cfg):
            context = _impute_context_last_value(context)
        contexts.append(context)
        targets.append(series[split_idx : split_idx + prediction_length])

    if not ids:
        raise ValueError("No valid series found. Please check dataset config and sequence lengths.")

    batch_size = int(getattr(cfg, "batch_size", 2))
    if batch_size == -1:
        batch_size = len(contexts)
    dataset = Dataset(contexts, targets, batch_size=batch_size)
    dataset.freq = _period_compatible_freq(cfg.inference.get("freq", None)) or _infer_dataset_freq(ds) or "D"
    return dataset


def _build_estimators():
    return [
        Perplexity(),
        MonteCarloSequenceEntropy(),
        SemanticEntropy(),
        SemanticDensity(),
        SAR(),
        EigValLaplacian(similarity_score="NLI_score", affinity="entail"),
        DegMat(similarity_score="NLI_score", affinity="entail"),
        Eccentricity(similarity_score="NLI_score", affinity="entail"),
    ]


def _build_ue_metrics():
    return [
        PearsonCorrelation(),
        SpearmanCorrelation(),
        RegressionAURC(),
        RegressionAURC(excess=True),
        RegressionAURC(normalized=True),
    ]


def _build_stat_calculators(cfg):
    num_samples = int(cfg.inference.multiple_cfg.num_samples)

    return [
        StatCalculatorContainer(
            name="InitialStateCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.initial_state",
            cfg={"obj": "InitialStateCalculator"},
            stats=["input_texts"],
            dependencies=[],
        ),
        StatCalculatorContainer(
            name="RawInputCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.raw_input",
            cfg={"obj": "RawInputCalculator"},
            stats=["no_fewshot_input_texts"],
            dependencies=["input_texts"],
        ),
        StatCalculatorContainer(
            name="ChronosGreedyGenerationCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.chronos_greedy",
            cfg={
                "obj": "ChronosGreedyGenerationCalculator",
                "temperature": float(cfg.inference.once_cfg.temperature),
                "top_k": int(cfg.inference.once_cfg.top_k),
                "top_p": float(cfg.inference.once_cfg.top_p),
                "num_samples": int(cfg.inference.once_cfg.get("num_samples", 20)),
            },
            stats=["greedy_texts", "greedy_log_likelihoods", "greedy_tokens"],
            dependencies=[],
        ),
        StatCalculatorContainer(
            name="ChronosSamplingGenerationCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.chronos_sampling",
            cfg={
                "obj": "ChronosSamplingGenerationCalculator",
                "samples_n": num_samples,
                "temperature": float(cfg.inference.multiple_cfg.temperature),
                "top_k": int(cfg.inference.multiple_cfg.top_k),
                "top_p": float(cfg.inference.multiple_cfg.top_p),
            },
            stats=[
                "sample_log_probs",
                "sample_tokens",
                "sample_texts",
                "sample_log_likelihoods",
                "sample_embeddings",
            ],
            dependencies=[],
        ),
        StatCalculatorContainer(
            name="SemanticMatrixCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.semantic_matrix",
            cfg={
                "obj": "SemanticMatrixCalculator",
                "tau": float(cfg.graph_cfg.tau),
                "dtw_threshold": float(cfg.graph_cfg.dtw_threshold),
                "dtw_window": cfg.graph_cfg.dtw_window,
                "dtw_max_step": cfg.graph_cfg.dtw_max_step,
            },
            stats=[
                "semantic_matrix_entail",
                "semantic_matrix_contra",
                "semantic_matrix_classes",
                "semantic_matrix_entail_logits",
                "semantic_matrix_contra_logits",
                "entailment_id",
            ],
            dependencies=["sample_texts"],
        ),
        StatCalculatorContainer(
            name="SemanticClassesCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.semantic_classes",
            cfg={"obj": "SemanticClassesCalculator"},
            stats=["semantic_classes_entail"],
            dependencies=["sample_texts", "semantic_matrix_entail", "semantic_matrix_classes", "entailment_id"],
        ),
        StatCalculatorContainer(
            name="TSGreedySemanticMatrixCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.ts_greedy_semantic_matrix",
            cfg={
                "obj": "TSGreedySemanticMatrixCalculator",
                "tau": float(cfg.graph_cfg.tau),
                "dtw_window": cfg.graph_cfg.dtw_window,
                "dtw_max_step": cfg.graph_cfg.dtw_max_step,
            },
            stats=[
                "greedy_semantic_matrix_entail_forward",
                "greedy_semantic_matrix_entail_backward",
                "greedy_semantic_matrix_entail",
                "greedy_semantic_matrix_neutral_forward",
                "greedy_semantic_matrix_neutral_backward",
                "greedy_semantic_matrix_neutral",
                "greedy_semantic_matrix_contra_forward",
                "greedy_semantic_matrix_contra_backward",
                "greedy_semantic_matrix_contra",
                "concat_greedy_semantic_matrix_entail_forward",
                "concat_greedy_semantic_matrix_entail_backward",
                "concat_greedy_semantic_matrix_entail",
                "concat_greedy_semantic_matrix_neutral_forward",
                "concat_greedy_semantic_matrix_neutral_backward",
                "concat_greedy_semantic_matrix_neutral",
                "concat_greedy_semantic_matrix_contra_forward",
                "concat_greedy_semantic_matrix_contra_backward",
                "concat_greedy_semantic_matrix_contra",
            ],
            dependencies=["greedy_texts", "sample_texts"],
        ),
        StatCalculatorContainer(
            name="TSSARSimilarityCalculator",
            builder="lm_polygraph.defaults.stat_calculator_builders.contender_ts.ts_sar_similarity",
            cfg={
                "obj": "TSSARSimilarityCalculator",
                "tau": float(cfg.graph_cfg.tau),
                "dtw_window": cfg.graph_cfg.dtw_window,
                "dtw_max_step": cfg.graph_cfg.dtw_max_step,
            },
            stats=["sample_sentence_similarity", "sample_token_similarity"],
            dependencies=["sample_texts", "semantic_matrix_entail"],
        ),
    ]


def manager(cfg):
    output_dir = _resolve_output_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)

    generation_params = GenerationParameters(
        temperature=float(cfg.inference.multiple_cfg.temperature),
        top_k=int(cfg.inference.multiple_cfg.top_k),
        top_p=float(cfg.inference.multiple_cfg.top_p),
        do_sample=True,
    )

    model = ChronosTSModel(
        model_path=cfg.model_name,
        prediction_length=int(cfg.inference.prediction_length),
        generation_parameters=generation_params,
        device_map=cfg.inference.device_map,
        dtype=cfg.inference.dtype,
        batch_size=int(cfg.get("batch_size", 32)),
        sample_u_low=float(cfg.inference.multiple_cfg.get("sample_u_low", 0.1)),
        sample_u_high=float(cfg.inference.multiple_cfg.get("sample_u_high", 0.9)),
        multi_step_length=int(cfg.inference.multiple_cfg.get("multi_step_length", 8)),
        seed=int(cfg.inference.multiple_cfg.get("seed", 0)),
    )

    dataset = _build_ts_dataset(cfg)
    estimators = _build_estimators()
    generation_metrics = [
        # MAEMetric(),
        MASEMetric(
            freq=getattr(dataset, "freq", "D"),
            seasonality=cfg.get("mase_seasonality", None),
        ),
    ]
    ue_metrics = _build_ue_metrics()
    available_stat_calculators = _build_stat_calculators(cfg)

    man = UEManager(
        data=dataset,
        model=model,
        estimators=estimators,
        builder_env_stat_calc=BuilderEnvironmentStatCalculator(model=model),
        available_stat_calculators=available_stat_calculators,
        generation_metrics=generation_metrics,
        ue_metrics=ue_metrics,
        processors=[],
        ignore_exceptions=bool(getattr(cfg, "ignore_exceptions", False)),
        max_new_tokens=int(cfg.inference.prediction_length),
        save_stats=["greedy_texts", "greedy_log_likelihoods", "sample_texts", "sample_log_probs"],
        log_time=bool(getattr(cfg, "log_time", False)),
    )

    man()
    _add_naurc_std_metrics(cfg, man)
    save_path = os.path.join(output_dir, f"ue_manager_{cfg.result_name}.pt")
    man.save(save_path)
    _save_tsv_outputs(output_dir, cfg, man)

    print(f"Saved UEManager to: {save_path}")
    print(f"Saved TSV metrics to: {os.path.join(output_dir, f'metrics_{cfg.result_name}.tsv')}")
    print(f"Saved TSV estimations to: {os.path.join(output_dir, f'estimations_{cfg.result_name}.tsv')}")
    print(f"Saved TSV generation metrics to: {os.path.join(output_dir, f'generation_metrics_{cfg.result_name}.tsv')}")
    print("Metrics:")
    for k, v in man.metrics.items():
        print(f"  {k}: {v}")
