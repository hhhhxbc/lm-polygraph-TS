import numpy as np

from typing import Dict, List

from .generation_metric import GenerationMetric


class MAEMetric(GenerationMetric):
    """Per-series MAE between greedy forecast and target series."""

    def __init__(self):
        super().__init__(["greedy_texts"], "sequence")

    def __str__(self):
        return "MAE"

    def __call__(
        self,
        stats: Dict[str, np.ndarray],
        target_texts: List[List[float]],
    ) -> np.ndarray:
        preds = stats["greedy_texts"]
        maes = []
        for pred, target in zip(preds, target_texts):
            pred_arr = np.asarray(pred, dtype=float)
            target_arr = np.asarray(target, dtype=float)
            if pred_arr.shape != target_arr.shape:
                min_len = min(len(pred_arr), len(target_arr))
                pred_arr = pred_arr[:min_len]
                target_arr = target_arr[:min_len]
            maes.append(float(np.mean(np.abs(pred_arr - target_arr))))
        return np.asarray(maes)
