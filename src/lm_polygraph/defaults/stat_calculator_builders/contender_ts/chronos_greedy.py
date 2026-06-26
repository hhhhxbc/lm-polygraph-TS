from lm_polygraph.stat_calculators.chronos_sample import ChronosGreedyGenerationCalculator


def load_stat_calculator(config, builder):
    return ChronosGreedyGenerationCalculator(
        temperature=getattr(config, "temperature", None),
        top_k=getattr(config, "top_k", None),
        top_p=getattr(config, "top_p", None),
        num_samples=getattr(config, "num_samples", 20),
    )
