import numpy as np
from sklearn.metrics import auc

from typing import List

from .ue_metric import UEMetric


class RegressionAURC(UEMetric):
    """
    AURC for regression settings where target is a per-sample error value (e.g., MAE).
    Lower is better.
    """

    def __init__(
        self,
        risk_type: str = "mae",
        error_threshold: float = None,
        excess: bool = False,
        normalized: bool = False,
    ):
        super().__init__()
        self.risk_type = risk_type
        self.error_threshold = error_threshold
        self.excess = excess
        self.normalized = normalized

    def __str__(self):
        if self.normalized:
            return "n-aurc"
        return "e-aurc" if self.excess else "aurc"

    @staticmethod
    def _compute_aurc_from_sorted_losses(sorted_losses: np.ndarray) -> float:
        n_samples = len(sorted_losses)
        if n_samples <= 1:
            return 0.0
        coverages = np.arange(1, n_samples + 1, dtype=np.float64) / n_samples
        risks = np.cumsum(sorted_losses, dtype=np.float64) / np.arange(1, n_samples + 1)
        return float(auc(coverages, risks))

    @staticmethod
    def _compute_random_aurc(losses: np.ndarray) -> float:
        n_samples = len(losses)
        if n_samples <= 1:
            return 0.0
        coverages = np.arange(1, n_samples + 1, dtype=np.float64) / n_samples
        risks = np.full(n_samples, float(np.mean(losses)), dtype=np.float64)
        return float(auc(coverages, risks))

    def _build_losses(self, errors: np.ndarray) -> np.ndarray:
        if self.risk_type == "mae":
            return errors
        if self.risk_type == "mse":
            return errors ** 2
        if self.risk_type == "error_rate":
            threshold = self.error_threshold
            if threshold is None:
                threshold = float(np.median(errors))
            return (errors > threshold).astype(np.float64)
        raise ValueError("Unsupported risk_type. Choose from 'mae', 'mse', 'error_rate'.")

    def __call__(self, estimator: List[float], target: List[float]) -> float:
        uncertainties = np.asarray(estimator, dtype=np.float64)
        errors = np.asarray(target, dtype=np.float64)

        if uncertainties.shape != errors.shape:
            raise ValueError(
                f"Uncertainty/error shape mismatch: {uncertainties.shape} vs {errors.shape}"
            )

        losses = self._build_losses(errors)
        sorted_indices = np.argsort(uncertainties)
        sorted_losses = losses[sorted_indices]
        aurc_score = self._compute_aurc_from_sorted_losses(sorted_losses)

        if not (self.excess or self.normalized):
            return aurc_score

        oracle_sorted_losses = np.sort(losses)
        oracle_aurc = self._compute_aurc_from_sorted_losses(oracle_sorted_losses)

        if self.normalized:
            random_aurc = self._compute_random_aurc(losses)
            denominator = random_aurc - oracle_aurc
            if np.isclose(denominator, 0.0):
                return 0.0
            return max(0.0, float((aurc_score - oracle_aurc) / denominator))

        return max(0.0, float(aurc_score - oracle_aurc))
