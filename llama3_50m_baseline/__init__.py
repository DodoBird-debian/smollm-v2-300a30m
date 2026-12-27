"""Self-contained 40-layer dense Llama-3-style 50M baseline (completely independent of smollm2)."""

from .config import Llama3BaselineConfig, exact_parameter_budget
from .model import KVCache, Llama3Baseline

__all__ = ["Llama3BaselineConfig", "exact_parameter_budget", "KVCache", "Llama3Baseline"]
