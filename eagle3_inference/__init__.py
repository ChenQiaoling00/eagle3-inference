"""
EAGLE3 Inference - Efficient speculative decoding for LLMs

This package provides a clean implementation of EAGLE3 (Lossless Acceleration 
of LLM via Adaptive N-gram Parallel Decoding) for faster LLM inference.
"""

from .inferencer import Eagle3Inferencer
from .draft_model import load_draft_model
from .tree_inferencer import Eagle3TreeInferencer

__version__ = "0.1.0"

__all__ = [
    "Eagle3Inferencer",
    "Eagle3TreeInferencer",
    "load_draft_model",
]

