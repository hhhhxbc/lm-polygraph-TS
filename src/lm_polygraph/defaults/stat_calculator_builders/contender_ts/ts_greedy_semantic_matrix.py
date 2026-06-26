from lm_polygraph.stat_calculators.ts_similarity import TSGreedySemanticMatrixCalculator


def load_stat_calculator(config, builder):
    cfg_get = config.get if hasattr(config, "get") else lambda k, d=None: getattr(config, k, d)
    return TSGreedySemanticMatrixCalculator(
        tau=cfg_get("tau", 1.0),
        dtw_window=cfg_get("dtw_window", None),
        dtw_max_step=cfg_get("dtw_max_step", None),
    )
