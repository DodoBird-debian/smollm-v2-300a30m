"""SmolLM v2: DeepSeek V4.1 Flash (CED) + Engram N-gram + Gemma-4 Unigram PLE + Looped Decoder."""
from .config import SmolLM2Config, make_default_config, exact_parameter_budget
from .model import SmolLM2

__all__ = ["SmolLM2Config", "make_default_config", "exact_parameter_budget", "SmolLM2"]
