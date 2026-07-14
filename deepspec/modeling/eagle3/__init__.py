from .common import Eagle3ForwardOutput, extract_eagle3_context_feature
from .qwen3 import Qwen3Eagle3Model

# Gemma4 needs transformers.models.gemma4, absent from this env's transformers.
try:
    from .gemma4 import Gemma4Eagle3Model
except ImportError:
    Gemma4Eagle3Model = None

__all__ = [
    "Eagle3ForwardOutput",
    "Gemma4Eagle3Model",
    "Qwen3Eagle3Model",
    "extract_eagle3_context_feature",
]
