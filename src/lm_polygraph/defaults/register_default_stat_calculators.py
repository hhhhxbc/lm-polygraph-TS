from typing import List, Optional
from omegaconf import OmegaConf
from pathlib import Path

from lm_polygraph.stat_calculators import *
from lm_polygraph.utils.factory_stat_calculator import (
    StatCalculatorContainer,
)


def register_default_stat_calculators(
    model_type: str,
    language: str = "en",
    hf_cache: Optional[str] = None,
    blackbox_supports_logprobs: bool = False,
    output_attentions: bool = True,
    output_hidden_states: bool = True,
    deberta_batch_size: int = 10,
    ts_num_samples: int = 10,
    dtw_tau: float = 1.0,
    dtw_threshold: float = 1.0,
    dtw_window: int = 1,
    dtw_max_step: float = 4.0,
) -> List[StatCalculatorContainer]:
    """
    Specifies the list of the default stat_calculators that could be used in the evaluation scripts and
    estimate_uncertainty() function with default configurations.
    """

    all_stat_calculators = []

    def _register(
        calculator_class: StatCalculator,
        builder="lm_polygraph.utils.builder_stat_calculator_simple",
        default_config=dict(),
    ):
        cfg = dict()
        cfg.update(default_config)
        cfg["obj"] = calculator_class.__name__

        sc = StatCalculatorContainer(
            name=calculator_class.__name__,
            obj=calculator_class,
            builder=builder,
            cfg=OmegaConf.create(cfg),
            dependencies=calculator_class.meta_info()[1],
            stats=calculator_class.meta_info()[0],
        )
        all_stat_calculators.append(sc)

    if language == "en":
        deberta_model_path = "microsoft/deberta-large-mnli"
    else:
        deberta_model_path = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

    # Shared NLI model config
    nli_model_cfg = {
        "deberta_path": deberta_model_path,
        "hf_cache": hf_cache,
        "batch_size": deberta_batch_size,
        "device": None,
    }

    _register(InitialStateCalculator)
    _register(RawInputCalculator)

    if model_type == "ChronosTS":
        _register(
            ChronosGreedyGenerationCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_ChronosGreedyGenerationCalculator",
        )
        _register(
            ChronosSamplingGenerationCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_ChronosSamplingGenerationCalculator",
            {"samples_n": ts_num_samples},
        )
        _register(
            SemanticMatrixCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_SemanticMatrixCalculator",
            {
                "tau": dtw_tau,
                "dtw_threshold": dtw_threshold,
                "dtw_window": dtw_window,
                "dtw_max_step": dtw_max_step,
            },
        )
        _register(SemanticClassesCalculator)
        return all_stat_calculators

    _register(
        SemanticMatrixCalculator,
        "lm_polygraph.defaults.stat_calculator_builders.default_SemanticMatrixCalculator",
        {"nli_model": nli_model_cfg},
    )
    _register(
        GreedySemanticMatrixCalculator,
        "lm_polygraph.defaults.stat_calculator_builders.default_GreedySemanticMatrixCalculator",
        {"nli_model": nli_model_cfg},
    )
    _register(
        ConcatGreedySemanticMatrixCalculator,
        "lm_polygraph.defaults.stat_calculator_builders.default_ConcatGreedySemanticMatrixCalculator",
        {"nli_model": nli_model_cfg},
    )
    _register(SemanticClassesCalculator)

    if model_type == "Blackbox":
        _register(BlackboxGreedyTextsCalculator)
        _register(BlackboxSamplingGenerationCalculator)
        if blackbox_supports_logprobs:
            # For blackbox models that support logprobs (like OpenAI models)
            _register(EntropyCalculator)
            _register(
                GreedyAlternativesNLICalculator,
                "lm_polygraph.defaults.stat_calculator_builders.default_GreedyAlternativesNLICalculator",
                {"nli_model": nli_model_cfg},
            )

    elif model_type == "Whitebox":
        _register(
            GreedyProbsCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyProbsCalculator",
            {
                "output_attentions": output_attentions,
                "output_hidden_states": output_hidden_states,
            },
        )
        _register(EntropyCalculator)
        _register(GreedyLMProbsCalculator)
        _register(PromptCalculator)
        _register(SamplingGenerationCalculator)
        _register(BartScoreCalculator)
        _register(ModelScoreCalculator)
        _register(EnsembleTokenLevelDataCalculator)
        _register(PromptCalculator)
        _register(SamplingPromptCalculator)
        _register(ClaimPromptCalculator)
        _register(AttentionElicitingPromptCalculator)
        _register(
            CrossEncoderSimilarityMatrixCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_CrossEncoderSimilarityMatrixCalculator",
            {
                "batch_size": deberta_batch_size,
                "cross_encoder_name": "cross-encoder/stsb-roberta-large",
            },
        )
        _register(
            GreedyCrossEncoderSimilarityMatrixCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyCrossEncoderSimilarityMatrixCalculator",
            {
                "batch_size": 10,
                "cross_encoder_name": "cross-encoder/stsb-roberta-large",
            },
        )
        _register(
            GreedyAlternativesNLICalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyAlternativesNLICalculator",
            {"nli_model": nli_model_cfg},
        )
        _register(
            GreedyAlternativesFactPrefNLICalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyAlternativesFactPrefNLICalculator",
            {"nli_model": nli_model_cfg},
        )
        _register(
            SemanticClassesClaimToSamplesCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_SemanticClassesClaimToSamplesCalculator",
            {"nli_model": nli_model_cfg},
        )
        _register(
            ClaimsExtractor,
            "lm_polygraph.defaults.stat_calculator_builders.default_ClaimsExtractor",
            {
                "openai_model": "gpt-4o",
                "cache_path": str(Path.home() / ".cache"),
                "language": language,
            },
        )
        _register(AttentionForwardPassCalculator)
    elif model_type == "VisualLM":
        _register(
            GreedyProbsVisualCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyProbsVisualCalculator",
            {
                "output_attentions": output_attentions,
                "output_hidden_states": output_hidden_states,
            },
        )
        _register(EntropyCalculator)
        _register(GreedyLMProbsVisualCalculator)
        _register(PromptVisualCalculator)
        _register(SamplingGenerationVisualCalculator)
        _register(BartScoreCalculator)
        _register(ModelScoreCalculator)
        _register(EnsembleTokenLevelDataCalculator)
        _register(SamplingPromptVisualCalculator)
        _register(ClaimPromptVisualCalculator)
        _register(
            CrossEncoderSimilarityMatrixVisualCalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_CrossEncoderSimilarityMatrixVisualCalculator",
            {
                "batch_size": deberta_batch_size,
                "cross_encoder_name": "cross-encoder/stsb-roberta-large",
            },
        )
        _register(
            GreedyAlternativesNLICalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyAlternativesNLICalculator",
            {"nli_model": nli_model_cfg},
        )
        _register(
            GreedyAlternativesFactPrefNLICalculator,
            "lm_polygraph.defaults.stat_calculator_builders.default_GreedyAlternativesFactPrefNLICalculator",
            {"nli_model": nli_model_cfg},
        )
        _register(
            ClaimsExtractor,
            "lm_polygraph.defaults.stat_calculator_builders.default_ClaimsExtractor",
            {
                "openai_model": "gpt-4o",
                "cache_path": str(Path.home() / ".cache"),
                "language": language,
            },
        )
        _register(AttentionForwardPassCalculatorVisual)

    else:
        raise NotImplementedError(f"Unknown model type: {model_type}")

    return all_stat_calculators
