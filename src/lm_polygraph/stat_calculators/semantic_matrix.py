import itertools
import numpy as np
import torch
import torch.nn as nn
from dtaidistance import dtw

from typing import Dict, List, Tuple

from .stat_calculator import StatCalculator
from lm_polygraph.utils.model import Model

softmax = nn.Softmax(dim=1)


def _is_ts_samples(batch_texts: List[List]) -> bool:
    if not batch_texts:
        return False
    if not batch_texts[0]:
        return False
    first_sample = batch_texts[0][0]
    return isinstance(first_sample, (list, tuple, np.ndarray))


class SemanticMatrixCalculator(StatCalculator):
    """
    Calculates semantic similarity matrix from either:
    - NLI model outputs (original behavior), or
    - DTW-based similarities for TS samples.
    """

    @staticmethod
    def meta_info() -> Tuple[List[str], List[str]]:
        return [
            "semantic_matrix_entail",
            "semantic_matrix_contra",
            "semantic_matrix_classes",
            "semantic_matrix_entail_logits",
            "semantic_matrix_contra_logits",
            "entailment_id",
        ], ["sample_texts"]

    def __init__(
        self,
        nli_model=None,
        tau: float = 1.0,
        dtw_threshold: float = 1.0,
        dtw_window = None,
        dtw_max_step = None,
    ):
        super().__init__()
        self.nli_model = nli_model
        self.tau = tau
        self.dtw_threshold = dtw_threshold
        self.dtw_window = dtw_window
        self.dtw_max_step = dtw_max_step

    def _compute_with_dtw(self, batch_texts: List[List[List[float]]]) -> Dict[str, np.ndarray]:
        entailment_id = 1
        contradiction_id = 0
        eps = 1e-12
        # batch_sigma = self._compute_batch_sigma(batch_texts)
        # print(f"Computed batch sigma: {batch_sigma}")

        E_all = []
        C_all = []
        P_all = []
        E_logits_all = []
        C_logits_all = []

        tau = max(float(self.tau), eps)

        for samples in batch_texts:
            n = len(samples)
            D = np.zeros((n, n), dtype=float)

            for i in range(n):
                for j in range(i, n):
                    if i == j:
                        dist = 0.0
                    else:
                        dist = float(
                            dtw.distance(
                                np.asarray(samples[i], dtype=np.float64),
                                np.asarray(samples[j], dtype=np.float64),
                                window=self.dtw_window,
                                max_step=self.dtw_max_step,
                            )
                        )
                        seq_len = max(len(samples[i]), len(samples[j]))
                        if seq_len > 0:
                            dist /= seq_len
                    D[i, j] = dist
                    D[j, i] = dist

            # D /= batch_sigma
            E = np.exp(-D/tau) #  1. / (1. + D/tau) 
            C = 1.0 - E
            P = np.where(D <= self.dtw_threshold, entailment_id, contradiction_id)

            E_logits = np.log(np.clip(E, eps, 1.0))
            C_logits = np.log(np.clip(C, eps, 1.0))

            E_all.append(E)
            C_all.append(C)
            P_all.append(P)
            E_logits_all.append(E_logits)
            C_logits_all.append(C_logits)

        return {
            "semantic_matrix_entail": np.stack(E_all),
            "semantic_matrix_contra": np.stack(C_all),
            "semantic_matrix_entail_logits": np.stack(E_logits_all),
            "semantic_matrix_contra_logits": np.stack(C_logits_all),
            "semantic_matrix_classes": np.stack(P_all),
            "entailment_id": entailment_id,
        }

    @staticmethod
    def _compute_item_sigma(samples: List[List[float]]) -> float:
        if not samples:
            return 1.0
        series_list = [np.asarray(s, dtype=np.float64) for s in samples]
        lengths = [arr.shape[0] for arr in series_list]
        if not lengths:
            return 1.0
        seq_len = min(lengths)
        if seq_len <= 0:
            return 1.0
        stacked = np.stack([arr[:seq_len] for arr in series_list], axis=0)
        point_std = np.std(stacked, axis=0)
        sigma = float(np.mean(point_std))
        return sigma if sigma > 1e-12 else 1.0

    def _compute_batch_sigma(self, batch_texts: List[List[List[float]]]) -> float:
        item_sigmas = [self._compute_item_sigma(samples) for samples in batch_texts]
        if not item_sigmas:
            return 1.0
        sigma = float(np.mean(item_sigmas))
        return sigma if sigma > 1e-12 else 1.0

    def _compute_with_nli(self, batch_texts: List[List[str]]) -> Dict[str, np.ndarray]:
        deberta = self.nli_model
        deberta_batch_size = deberta.batch_size

        batch_pairs = []
        batch_invs = []
        batch_counts = []
        for texts in batch_texts:
            unique_texts, inv = np.unique(texts, return_inverse=True)
            batch_pairs.append(list(itertools.product(unique_texts, unique_texts)))
            batch_invs.append(inv)
            batch_counts.append(len(unique_texts))

        device = deberta.device
        ent_id = deberta.deberta.config.label2id["ENTAILMENT"]
        contra_id = deberta.deberta.config.label2id["CONTRADICTION"]

        tokenizer = deberta.deberta_tokenizer

        E_tensors = []
        C_tensors = []
        E_logits_tensors = []
        C_logits_tensors = []
        P_tensors = []

        with torch.no_grad():
            for i, pairs in enumerate(batch_pairs):
                dl = torch.utils.data.DataLoader(pairs, batch_size=deberta_batch_size)
                probs = []
                logits_all = []
                for first_texts, second_texts in dl:
                    batch = list(zip(first_texts, second_texts))
                    encoded = tokenizer(batch, padding=True, return_tensors="pt").to(device)
                    logits = deberta.deberta(**encoded).logits
                    probs.append(softmax(logits))
                    logits_all.append(logits)
                probs = torch.cat(probs, dim=0)
                logits_all = torch.cat(logits_all, dim=0)

                entail_probs = probs[:, ent_id]
                contra_probs = probs[:, contra_id]
                entail_logits = logits_all[:, ent_id]
                contra_logits = logits_all[:, contra_id]
                class_preds = probs.argmax(-1)

                mat_shape = (batch_counts[i], batch_counts[i])
                unique_E = entail_probs.view(mat_shape)
                unique_C = contra_probs.view(mat_shape)
                unique_E_logits = entail_logits.view(mat_shape)
                unique_C_logits = contra_logits.view(mat_shape)
                unique_P = class_preds.view(mat_shape)

                inv = batch_invs[i]
                inv_tensor = torch.as_tensor(inv, device=device)

                E_tensors.append(unique_E[inv_tensor, :][:, inv_tensor])
                C_tensors.append(unique_C[inv_tensor, :][:, inv_tensor])
                E_logits_tensors.append(unique_E_logits[inv_tensor, :][:, inv_tensor])
                C_logits_tensors.append(unique_C_logits[inv_tensor, :][:, inv_tensor])
                P_tensors.append(unique_P[inv_tensor, :][:, inv_tensor])

            E = torch.stack(E_tensors).cpu().numpy()
            C = torch.stack(C_tensors).cpu().numpy()
            E_logits = torch.stack(E_logits_tensors).cpu().numpy()
            C_logits = torch.stack(C_logits_tensors).cpu().numpy()
            P = torch.stack(P_tensors).cpu().numpy()

        return {
            "semantic_matrix_entail": E,
            "semantic_matrix_contra": C,
            "semantic_matrix_entail_logits": E_logits,
            "semantic_matrix_contra_logits": C_logits,
            "semantic_matrix_classes": P,
            "entailment_id": ent_id,
        }

    def __call__(
        self,
        dependencies: Dict[str, np.array],
        texts: List[str],
        model: Model,
        max_new_tokens: int = 100,
    ) -> Dict[str, np.ndarray]:
        batch_texts = dependencies["sample_texts"]

        if _is_ts_samples(batch_texts) or self.nli_model is None:
            return self._compute_with_dtw(batch_texts)

        return self._compute_with_nli(batch_texts)
