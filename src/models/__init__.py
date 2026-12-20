"""Model registry & factory for MCGG RL architectures (torch-safe imports)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.models.entity_transformer import (
    EntityPointerActionHead,
    EntityPointerCriticHead,
    EntityPointerMaskablePolicy,
    EntityTransformerExtractor,
    POINTER_ACTION_MAPPING,
    POINTER_GLOBAL_ACTIONS,
    build_entity_padding_mask,
    compute_entity_obs_layout,
    build_pointer_action_spec,
    validate_pointer_action_mapping,
)
from src.models.slot_shared import SlotSharedMCGGExtractor

EXTRACTOR_REGISTRY: Dict[str, Any] = {
    "slot_shared": SlotSharedMCGGExtractor,
    "entity_transformer": EntityTransformerExtractor,
}

POLICY_REGISTRY: Dict[str, Any] = {
    "slot_shared": "MlpPolicy",
    "entity_transformer": EntityPointerMaskablePolicy,
}


def resolve_policy_entry(architecture: str, use_pointer_head: bool = True) -> Any:
    """Resolve the SB3 policy class/name for an architecture and pointer-head toggle."""
    arch = str(architecture).strip().lower()
    if arch not in POLICY_REGISTRY:
        raise ValueError(f"Unknown model architecture {arch!r}; expected one of {sorted(POLICY_REGISTRY)}")
    if arch == "entity_transformer" and not use_pointer_head:
        return "MlpPolicy"
    return POLICY_REGISTRY[arch]


def build_extractor_spec(
    config: Any,
    obs_schema_version: Optional[str] = None,
    architecture_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Build config-driven extractor specification dict without requiring PyTorch."""
    model_cfg = config.raw.get("model", {}) if hasattr(config, "raw") else {}
    arch_raw = architecture_override if architecture_override is not None else model_cfg.get("architecture", "slot_shared")
    arch = str(arch_raw).strip().lower()
    if arch not in EXTRACTOR_REGISTRY:
        raise ValueError(f"Unknown model architecture {arch!r}; expected one of {sorted(EXTRACTOR_REGISTRY)}")
    layout = compute_entity_obs_layout(config, obs_schema_version=obs_schema_version)
    use_pointer_head = bool(model_cfg.get("use_pointer_head", True)) if arch == "entity_transformer" else False
    return {
        "architecture": arch,
        "features_dim": int(model_cfg.get("features_dim", 256)),
        "slot_hidden": int(model_cfg.get("slot_hidden", 64)),
        "shop_proj_dim": int(model_cfg.get("shop_proj_dim", 16)),
        "bench_proj_dim": int(model_cfg.get("bench_proj_dim", 12)),
        "board_proj_dim": int(model_cfg.get("board_proj_dim", 8)),
        "global_hidden": int(model_cfg.get("global_hidden", 128)),
        "net_arch": model_cfg.get("net_arch", {"pi": [256, 128], "vf": [256, 128]}),
        "d_model": int(model_cfg.get("d_model", 128)),
        "nhead": int(model_cfg.get("nhead", 4)),
        "num_layers": int(model_cfg.get("num_layers", 2)),
        "d_ff": int(model_cfg.get("d_ff", 256)),
        "unit_embed_dim": int(model_cfg.get("unit_embed_dim", 32)),
        "use_pointer_head": use_pointer_head,
        "obs_layout": layout,
    }


__all__ = [
    "EXTRACTOR_REGISTRY",
    "POLICY_REGISTRY",
    "POINTER_ACTION_MAPPING",
    "POINTER_GLOBAL_ACTIONS",
    "SlotSharedMCGGExtractor",
    "EntityTransformerExtractor",
    "EntityPointerActionHead",
    "EntityPointerCriticHead",
    "EntityPointerMaskablePolicy",
    "build_entity_padding_mask",
    "compute_entity_obs_layout",
    "build_pointer_action_spec",
    "validate_pointer_action_mapping",
    "resolve_policy_entry",
    "build_extractor_spec",
]
