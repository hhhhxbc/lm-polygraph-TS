from lm_polygraph.stat_calculators.chronos_sample import ChronosGreedyGenerationCalculator


def load_stat_calculator(config, builder):
    return ChronosGreedyGenerationCalculator()
