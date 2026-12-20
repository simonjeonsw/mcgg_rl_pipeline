"""Re-export facade for `SlotSharedMCGGExtractor`."""

from __future__ import annotations

try:
    from src.train_ppo import SlotSharedMCGGExtractor
except Exception:  # pragma: no cover
    SlotSharedMCGGExtractor = None  # type: ignore

__all__ = ["SlotSharedMCGGExtractor"]
