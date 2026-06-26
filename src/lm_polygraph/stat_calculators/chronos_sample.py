import numpy as np

from typing import Dict, List, Tuple

from .stat_calculator import StatCalculator
from lm_polygraph.model_adapters.chronos_ts_model import ChronosTSModel



class ChronosGreedyGenerationCalculator(StatCalculator):
    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        return ["greedy_texts", "greedy_log_likelihoods", "greedy_tokens"], []

    def __init__(self, temperature: float = None, top_k: int = None, top_p: float = None, num_samples: int = 20):
        super().__init__()
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.num_samples = int(num_samples)

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[List[float]],
        model: ChronosTSModel,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        forecasts = model.point_forecast_with_logprobs_batch(
            texts,
            prediction_length=max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            num_samples=self.num_samples,
        )
        return {
            "greedy_texts": forecasts["greedy_texts"],
            "greedy_log_likelihoods": forecasts["greedy_log_likelihoods"],
            "greedy_tokens": forecasts["greedy_tokens"],
        }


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

    def __init__(
        self,
        samples_n: int = 10,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
    ):
        super().__init__()
        self.samples_n = samples_n
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self._seed_offset = 0

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[List[float]],
        model: ChronosTSModel,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        sampled = model.sample_forecasts_with_logprobs_batch(
            contexts=texts,
            num_samples=self.samples_n,
            prediction_length=max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            seed_offset=self._seed_offset,
        )
        self._seed_offset += len(texts) * int(self.samples_n)

        return {
            "sample_log_probs": sampled["sample_log_probs"],
            "sample_tokens": sampled["sample_tokens"],
            "sample_texts": sampled["sample_texts"],
            "sample_log_likelihoods": sampled["sample_log_likelihoods"],
            # Kept for compatibility with estimators expecting this key.
            "sample_embeddings": [[] for _ in texts],
        }
