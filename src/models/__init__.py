"""Model loading. Every model maps a normalised image batch (B, 3, H, W) to class scores (B, 19, H, W)."""
from .registry import load_model

__all__ = ["load_model"]
