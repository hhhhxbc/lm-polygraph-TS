from lm_polygraph.stat_calculators.semantic_matrix import SemanticMatrixCalculator


def load_stat_calculator(config, builder):
    cfg_get = config.get if hasattr(config, "get") else lambda k, d=None: getattr(config, k, d)
    return SemanticMatrixCalculator(
        nli_model=None,
        tau=cfg_get("tau", 1.0),
        dtw_threshold=cfg_get("dtw_threshold", 1.0),
        dtw_window=cfg_get("dtw_window", None),
        dtw_max_step=cfg_get("dtw_max_step", None),
    )
