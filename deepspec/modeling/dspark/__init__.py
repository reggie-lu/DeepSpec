from .common import DSparkForwardOutput, extract_context_feature
from .qwen3 import Qwen3DSparkModel

# Gemma4 needs transformers.models.gemma4, absent from this env's transformers.
# Import optionally so the Qwen3 path works without it.
try:
    from .gemma4 import Gemma4DSparkModel
except ImportError:
    Gemma4DSparkModel = None

__all__ = [
    "DSparkForwardOutput",
    "extract_context_feature",
    "Gemma4DSparkModel",
    "Qwen3DSparkModel",
]
