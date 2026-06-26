import numpy as np
from scipy import stats

from typing import List

from .ue_metric import UEMetric


class SpearmanCorrelation(UEMetric):
    def __str__(self):
        return "spearman"

    def __call__(self, estimator: List[float], target: List[float]) -> float:
        ue = np.asarray(estimator, dtype=float)
        metric = np.asarray(target, dtype=float)
        if ue.size < 2:
            return float("nan")
        return float(stats.spearmanr(ue, metric).correlation)
