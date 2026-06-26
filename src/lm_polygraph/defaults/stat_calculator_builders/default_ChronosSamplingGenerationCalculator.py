from lm_polygraph.stat_calculators.chronos_sample import ChronosSamplingGenerationCalculator


def load_stat_calculator(config, builder):
    return ChronosSamplingGenerationCalculator(samples_n=getattr(config, "samples_n", 10))
