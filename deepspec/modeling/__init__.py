from .dspark import (
    DSparkForwardOutput,
    Gemma4DSparkModel,
    Qwen3DSparkModel,
)
from .eagle3 import Gemma4Eagle3Model, Qwen3Eagle3Model
# Gemma4* may be None if transformers.models.gemma4 is unavailable (see submodules).

__all__ = [
    "DSparkForwardOutput",
    "Gemma4Eagle3Model",
    "Gemma4DSparkModel",
    "Qwen3Eagle3Model",
    "Qwen3DSparkModel",
]
