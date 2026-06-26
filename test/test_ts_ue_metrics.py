import numpy as np

from lm_polygraph.ue_metrics.aurc_regression import RegressionAURC
from lm_polygraph.ue_metrics.pearson_corr import PearsonCorrelation
from lm_polygraph.ue_metrics.spearman_corr import SpearmanCorrelation
from lm_polygraph.generation_metrics.mase import MASEMetric
from lm_polygraph.model_adapters.chronos_ts_model import ChronosTSModel
from lm_polygraph.stat_calculators.chronos_sample import ChronosGreedyGenerationCalculator
from lm_polygraph.stat_calculators.ts_similarity import (
    TSGreedySemanticMatrixCalculator,
    TSSARSimilarityCalculator,
)
from lm_polygraph.estimators.sar import SAR
from lm_polygraph.estimators.semantic_density import SemanticDensity


def test_regression_aurc_and_excess():
    errors = np.array([0.1, 0.2, 1.2, 1.6])
    good_u = np.array([0.1, 0.2, 1.3, 1.5])

    aurc = RegressionAURC(excess=False)(good_u, errors)
    eaurc = RegressionAURC(excess=True)(good_u, errors)
    naurc = RegressionAURC(normalized=True)(good_u, errors)

    assert np.isfinite(aurc)
    assert np.isfinite(eaurc)
    assert np.isfinite(naurc)
    assert eaurc >= -1e-8
    assert naurc >= -1e-8


def test_regression_naurc_name_and_oracle_zero():
    errors = np.array([0.1, 0.2, 1.2, 1.6])
    oracle_u = errors.copy()

    metric = RegressionAURC(normalized=True)

    assert str(metric) == "n-aurc"
    assert metric(oracle_u, errors) == 0.0


def test_correlation_metrics_direction():
    errors = np.array([0.1, 0.3, 0.8, 1.0, 1.2])
    aligned_u = np.array([0.2, 0.4, 0.9, 1.1, 1.3])

    p = PearsonCorrelation()(aligned_u, errors)
    s = SpearmanCorrelation()(aligned_u, errors)

    assert p > 0
    assert s > 0


def test_mase_generation_metric():
    metric = MASEMetric(freq="D", seasonality=1)
    stats = {
        "input_texts": [[1.0, 2.0, 3.0, 4.0]],
        "greedy_texts": [[6.0, 8.0]],
    }
    target_texts = [[5.0, 6.0]]

    values = metric(stats, target_texts)
    assert np.allclose(values, [1.5])


def test_sundial_backend_detection_and_imputation():
    assert ChronosTSModel._resolve_backend("thuml/sundial-base-128m") == "sundial"
    assert ChronosTSModel._resolve_backend("amazon/chronos-2") == "chronos2"
    imputed = ChronosTSModel._impute_context([np.nan, 1.0, np.nan, 3.0])
    assert imputed == [1.0, 1.0, 1.0, 3.0]


def test_kde_log_likelihoods_for_point_forecast_are_finite():
    samples = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.1, 2.2, 3.2],
            [0.9, 1.8, 2.8],
            [1.2, 2.1, 3.1],
        ]
    )
    point = np.median(samples, axis=0)

    log_likelihoods = ChronosTSModel._kde_log_likelihoods_for_points(samples, point)

    assert log_likelihoods.shape == (1, 3)
    assert np.isfinite(log_likelihoods).all()


def test_chronos_greedy_calculator_exposes_ppl_dependencies():
    class FakeTSModel:
        def point_forecast_with_logprobs_batch(self, texts, prediction_length, **kwargs):
            return {
                "greedy_texts": [[1.0, 2.0]],
                "greedy_log_likelihoods": [[-0.1, -0.2]],
                "greedy_tokens": [[0, 1]],
            }

    calc = ChronosGreedyGenerationCalculator(num_samples=4)
    result = calc({}, [[0.0, 1.0]], FakeTSModel(), max_new_tokens=2)

    assert result["greedy_texts"] == [[1.0, 2.0]]
    assert result["greedy_log_likelihoods"] == [[-0.1, -0.2]]
    assert result["greedy_tokens"] == [[0, 1]]


def test_ts_similarity_calculators_support_sd_and_sar():
    deps = {
        "greedy_texts": [[1.0, 2.0, 3.0]],
        "sample_texts": [[[1.0, 2.0, 3.0], [1.0, 2.2, 3.1], [2.0, 3.0, 4.0]]],
        "semantic_matrix_entail": np.array(
            [
                [
                    [1.0, 0.8, 0.2],
                    [0.8, 1.0, 0.3],
                    [0.2, 0.3, 1.0],
                ]
            ]
        ),
    }

    greedy_stats = TSGreedySemanticMatrixCalculator(tau=1.0)(deps, [], None)
    sar_stats = TSSARSimilarityCalculator(tau=1.0)({**deps, **greedy_stats}, [], None)

    assert greedy_stats["concat_greedy_semantic_matrix_contra_forward"].shape == (1, 3)
    assert sar_stats["sample_sentence_similarity"].shape == (1, 3, 3)
    assert len(sar_stats["sample_token_similarity"][0]) == 3

    stats = {
        **deps,
        **greedy_stats,
        **sar_stats,
        "greedy_log_likelihoods": [[-0.1, -0.2, -0.3]],
        "sample_log_probs": [[-0.5, -0.6, -0.7]],
        "sample_tokens": [[[0, 1, 2], [0, 1, 2], [0, 1, 2]]],
        "sample_log_likelihoods": [
            [[-0.1, -0.2, -0.3], [-0.2, -0.3, -0.4], [-0.3, -0.4, -0.5]]
        ],
    }

    sd = SemanticDensity()(stats)
    sar = SAR()(stats)

    assert sd.shape == (1,)
    assert sar.shape == (1,)
    assert np.isfinite(sd).all()
    assert np.isfinite(sar).all()
