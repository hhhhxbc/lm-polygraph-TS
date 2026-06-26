from lm_polygraph.stat_calculators.semantic_classes import SemanticClassesCalculator


def load_stat_calculator(config, builder):
    return SemanticClassesCalculator()
