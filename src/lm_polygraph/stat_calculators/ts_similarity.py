import numpy as np
from dtaidistance import dtw

from typing import Dict, List, Tuple

from .stat_calculator import StatCalculator
from lm_polygraph.utils.model import Model


def _as_series(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _dtw_distance(a, b, dtw_window=None, dtw_max_step=None) -> float:
    a = _as_series(a)
    b = _as_series(b)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dist = float(dtw.distance(a, b, window=dtw_window, max_step=dtw_max_step))
    return dist / max(len(a), len(b))


def _dtw_similarity(a, b, tau: float, dtw_window=None, dtw_max_step=None) -> float:
    tau = max(float(tau), 1e-12)
    dist = _dtw_distance(a, b, dtw_window=dtw_window, dtw_max_step=dtw_max_step)
    return float(np.exp(-dist / tau))


class TSGreedySemanticMatrixCalculator(StatCalculator):
    """
    DTW analogue of greedy-vs-sample NLI matrices used by SemanticDensity.
    """

    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        stats = [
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
        ]
        return stats, ["greedy_texts", "sample_texts"]

    def __init__(self, tau: float = 1.0, dtw_window=None, dtw_max_step=None):
        super().__init__()
        self.tau = tau
        self.dtw_window = dtw_window
        self.dtw_max_step = dtw_max_step

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[str],
        model: Model,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        batch_greedy_texts = dependencies["greedy_texts"]
        batch_sample_texts = dependencies["sample_texts"]

        E_all = []
        for greedy, samples in zip(batch_greedy_texts, batch_sample_texts):
            E_all.append(
                [
                    _dtw_similarity(
                        greedy,
                        sample,
                        tau=self.tau,
                        dtw_window=self.dtw_window,
                        dtw_max_step=self.dtw_max_step,
                    )
                    for sample in samples
                ]
            )

        E = np.asarray(E_all, dtype=float)
        C = 1.0 - E
        N = np.zeros_like(E)

        result = {}
        for prefix in ("greedy_semantic_matrix", "concat_greedy_semantic_matrix"):
            result[f"{prefix}_entail_forward"] = E
            result[f"{prefix}_entail_backward"] = E
            result[f"{prefix}_entail"] = E
            result[f"{prefix}_neutral_forward"] = N
            result[f"{prefix}_neutral_backward"] = N
            result[f"{prefix}_neutral"] = N
            result[f"{prefix}_contra_forward"] = C
            result[f"{prefix}_contra_backward"] = C
            result[f"{prefix}_contra"] = C
        return result


class TSSARSimilarityCalculator(StatCalculator):
    """
    DTW analogue of cross-encoder similarities required by SAR.
    """

    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        return ["sample_sentence_similarity", "sample_token_similarity"], [
            "sample_texts",
            "semantic_matrix_entail",
        ]

    def __init__(self, tau: float = 1.0, dtw_window=None, dtw_max_step=None):
        super().__init__()
        self.tau = tau
        self.dtw_window = dtw_window
        self.dtw_max_step = dtw_max_step

    def _token_similarity(self, sample) -> np.ndarray:
        sample = _as_series(sample)
        if len(sample) <= 1:
            return np.array([0.5] * len(sample), dtype=float)

        scores = []
        for idx in range(len(sample)):
            cropped = np.delete(sample, idx)
            scores.append(
                _dtw_similarity(
                    sample,
                    cropped,
                    tau=self.tau,
                    dtw_window=self.dtw_window,
                    dtw_max_step=self.dtw_max_step,
                )
            )
        return np.asarray(scores, dtype=float)

    def __call__(
        self,
        dependencies: Dict[str, np.ndarray],
        texts: List[str],
        model: Model,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        batch_sample_texts = dependencies["sample_texts"]
        sentence_similarity = np.asarray(dependencies["semantic_matrix_entail"], dtype=float)
        token_similarity = [
            [self._token_similarity(sample) for sample in samples]
            for samples in batch_sample_texts
        ]
        return {
            "sample_sentence_similarity": sentence_similarity,
            "sample_token_similarity": token_similarity,
        }
