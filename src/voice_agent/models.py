"""The Claude models that can hold the conversation of a call and judge the
call afterwards, with the request settings of each model."""

# If the model refuses, the API runs the same request on a fallback model
# within the same call, so that the agent does not fall silent.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The models that can hold the conversation, by the name that `voice-agent
# daemon --model` takes, with the request settings of each model.
MODELS = {
    # Sonnet 5.5 can turn thinking off, and says the first word sooner than
    # Sonnet 5.6, which cannot. A refused request falls back to Sonnet 5,
    # also with thinking off.
    "sonnet-5-5": {"model": "claude-sonnet-5-5",
                   "thinking": {"type": "between_tools"},
                   "output_config": {"effort": "low"},
                   "betas": [FALLBACK_BETA], "fallbacks": "default"},
    "sonnet-5-6": {"model": "claude-sonnet-5-6",
                   "output_config": {"effort": "low"},
                   "betas": [FALLBACK_BETA], "fallbacks": "default"},
    # Fast mode generates output up to 2.5 times faster. Opus 5.5 cannot turn
    # thinking off, so the first word comes about 170 ms later than with
    # Sonnet 5.5, but Opus writes no note to itself before a tool call, which
    # an automated menu would hear as an answer.
    "opus-5-5-fast": {"model": "claude-opus-5-5", "speed": "fast",
                      "output_config": {"effort": "low"},
                      "betas": [FALLBACK_BETA], "fallbacks": "default"},
    # The fastest to the first word, and the weakest at a call that needs
    # judgement. The API has no fallback for a refusal by Haiku, so a
    # refused reply leaves the agent silent for the turn.
    "haiku-5-5": {"model": "claude-haiku-5-5",
                  "thinking": {"type": "disabled"},
                  "output_config": {"effort": "low"}},
}
DEFAULT_MODEL = "sonnet-5-5"
