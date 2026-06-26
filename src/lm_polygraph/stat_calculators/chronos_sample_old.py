import numpy as np

from typing import Dict, List, Tuple

from .stat_calculator import StatCalculator
from lm_polygraph.model_adapters.chronos_ts_model import ChronosTSModel


class ChronosGreedyGenerationCalculator(StatCalculator):
    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        return ["greedy_texts"], []

    def __init__(self):
        super().__init__()

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[List[float]],
        model: ChronosTSModel,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        forecasts = [model.point_forecast(context, prediction_length=max_new_tokens) for context in texts]
        return {"greedy_texts": forecasts}


class ChronosSamplingGenerationCalculator(StatCalculator):
    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        return [
            "sample_log_probs",
            "sample_tokens",
            "sample_texts",
            "sample_log_likelihoods",
            "sample_embeddings",
        ], []

    def __init__(self, samples_n: int = 10):
        super().__init__()
        self.samples_n = samples_n

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[List[float]],
        model: ChronosTSModel,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        sample_texts = []
        sample_tokens = []
        sample_log_probs = []
        sample_log_likelihoods = []

        for context in texts:
            sampled = model.sample_forecasts_with_logprobs(
                context=context,
                num_samples=self.samples_n,
                prediction_length=max_new_tokens,
            )
            sample_texts.append(sampled["sample_texts"])
            sample_tokens.append(sampled["sample_tokens"])
            sample_log_probs.append(sampled["sample_log_probs"])
            sample_log_likelihoods.append(sampled["sample_log_likelihoods"])

        return {
            "sample_log_probs": sample_log_probs,
            "sample_tokens": sample_tokens,
            "sample_texts": sample_texts,
            "sample_log_likelihoods": sample_log_likelihoods,
            # Kept for compatibility with estimators expecting this key.
            "sample_embeddings": [[] for _ in texts],
        }
