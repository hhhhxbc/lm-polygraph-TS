from lm_polygraph.stat_calculators.chronos_sample import ChronosSamplingGenerationCalculator


def load_stat_calculator(config, builder):
    return ChronosSamplingGenerationCalculator(
        samples_n=getattr(config, "samples_n", 10),
        temperature=getattr(config, "temperature", None),
        top_k=getattr(config, "top_k", None),
        top_p=getattr(config, "top_p", None),
    )
