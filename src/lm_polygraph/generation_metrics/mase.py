import numpy as np

from typing import Dict, List

from .generation_metric import GenerationMetric


class _SimpleTestData:
    def __init__(self, inputs, labels):
        self.input = inputs
        self.label = labels


class MASEMetric(GenerationMetric):
    """Per-series MASE between greedy forecast and target series."""

    def __init__(self, freq: str = "D", seasonality=None):
        super().__init__(["greedy_texts", "input_texts"], "sequence")
        self.freq = freq
        self.seasonality = seasonality

    def __str__(self):
        return "MASE"

    def __call__(
        self,
        stats: Dict[str, np.ndarray],
        target_texts: List[List[float]],
    ) -> np.ndarray:
        import pandas as pd
        from gluonts.ev.metrics import MASE
        from gluonts.model.evaluation import evaluate_forecasts
        from gluonts.model.forecast import QuantileForecast

        inputs = []
        labels = []
        forecasts = []
        valid_indices = []

        for idx, (context, pred, target) in enumerate(zip(stats["input_texts"], stats["greedy_texts"], target_texts)):
            context_arr = np.asarray(context, dtype=np.float32)
            pred_arr = np.asarray(pred, dtype=np.float32)
            target_arr = np.asarray(target, dtype=np.float32)
            if pred_arr.shape != target_arr.shape or context_arr.ndim != 1 or target_arr.ndim != 1 or len(context_arr) == 0:
                continue

            start = pd.Period("2000-01-01", freq=self.freq)
            item_id = str(idx)
            inputs.append({"target": context_arr, "start": start, "item_id": item_id})
            labels.append({"target": target_arr, "start": start + len(context_arr), "item_id": item_id})
            forecasts.append(
                QuantileForecast(
                    forecast_arrays=pred_arr.reshape(1, -1),
                    start_date=start + len(context_arr),
                    forecast_keys=["0.5"],
                    item_id=item_id,
                )
            )
            valid_indices.append(idx)

        values = np.full(len(target_texts), np.nan, dtype=float)
        if not forecasts:
            return values

        mase_df = evaluate_forecasts(
            forecasts,
            test_data=_SimpleTestData(inputs, labels),
            metrics=[MASE()],
            axis=1,
            batch_size=5000,
            seasonality=self.seasonality,
        )

        for valid_idx, (_, row) in zip(valid_indices, mase_df.iterrows()):
            values[valid_idx] = float(row["MASE[0.5]"])
        return values
