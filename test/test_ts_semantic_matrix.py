import numpy as np

from lm_polygraph.stat_calculators.semantic_matrix import SemanticMatrixCalculator


def test_dtw_semantic_matrix_shapes_and_diagonal():
    calc = SemanticMatrixCalculator(
        nli_model=None,
        tau=1.0,
        dtw_threshold=0.5,
        dtw_window=2,
        dtw_max_step=10.0,
    )
    deps = {
        "sample_texts": [
            [
                [0.0, 1.0, 2.0],
                [0.0, 1.0, 2.0],
                [5.0, 6.0, 7.0],
            ]
        ]
    }

    out = calc(deps, texts=[], model=None)

    for key in [
        "semantic_matrix_entail",
        "semantic_matrix_contra",
        "semantic_matrix_classes",
        "semantic_matrix_entail_logits",
        "semantic_matrix_contra_logits",
    ]:
        assert out[key].shape == (1, 3, 3)

    entail = out["semantic_matrix_entail"][0]
    classes = out["semantic_matrix_classes"][0]
    entailment_id = out["entailment_id"]

    assert np.allclose(np.diag(entail), 1.0)
    assert np.all(classes.T == classes)
    assert classes[0, 1] == entailment_id


def test_dtw_similarity_monotonicity():
    calc = SemanticMatrixCalculator(nli_model=None, tau=1.0, dtw_threshold=1.0)
    deps = {
        "sample_texts": [
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.1, 0.1],
                [3.0, 3.0, 3.0],
            ]
        ]
    }

    out = calc(deps, texts=[], model=None)
    entail = out["semantic_matrix_entail"][0]

    assert entail[0, 1] > entail[0, 2]
