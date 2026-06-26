import numpy as np

from typing import List

from .ue_metric import UEMetric


class PearsonCorrelation(UEMetric):
    def __str__(self):
        return "pearson"

    def __call__(self, estimator: List[float], target: List[float]) -> float:
        ue = np.asarray(estimator, dtype=float)
        metric = np.asarray(target, dtype=float)
        if ue.size < 2:
            return float("nan")
        if np.isclose(np.std(ue), 0.0) or np.isclose(np.std(metric), 0.0):
            return float("nan")
        return float(np.corrcoef(ue, metric)[0, 1])
