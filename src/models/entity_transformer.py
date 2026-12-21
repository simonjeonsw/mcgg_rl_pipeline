"""Parameterized Entity-Transformer extractor & Pointer-Style Maskable Policy.

Uses canonical `obs_layout` for `"3.0.0"` (`obs_n == 1759`, `action_n == 65`, 37 commanders).
Uses explicit Q/K/V Scaled Dot-Product Attention with additive `-1e4` masking
(no `nn.MultiheadAttention`) for 100% ONNX opset-17 export compatibility.

Guarded cleanly when `torch` or `sb3_contrib` are unavailable so layout, padding mask,
pointer action-index mapping, and pure-NumPy reference helpers remain strictly torch-free.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.state_schema import get_action_layout, get_observation_size

MASK_VALUE_DEFAULT: float = -1e4

def _default_v3_action_layout() -> Dict[str, int]:
    """Canonical v3.0.0 action layout (action_n == 65)."""
    return {
        "shop_slots": 5,
        "bench_size": 8,
        "max_board_slots": 14,
        "deploy_offset": 8,
        "sell_offset": 16,
        "recall_board_offset": 24,
        "sell_board_offset": 38,
        "card_offset": 61,
        "total": 65,
    }


def build_pointer_action_spec(action_layout: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Dynamically construct pointer action groups & inverse permutation for any `action_layout`."""
    lay = dict(action_layout) if action_layout is not None else _default_v3_action_layout()
    total = int(lay["total"])
    shop_slots = int(lay["shop_slots"])
    bench_size = int(lay["bench_size"])
    max_board_slots = int(lay["max_board_slots"])

    shop_buy = tuple(range(1, 1 + shop_slots))
    bench_deploy = tuple(range(int(lay["deploy_offset"]), int(lay["deploy_offset"]) + bench_size))
    bench_sell = tuple(range(int(lay["sell_offset"]), int(lay["sell_offset"]) + bench_size))
    board_recall = tuple(range(int(lay["recall_board_offset"]), int(lay["recall_board_offset"]) + max_board_slots))
    board_sell = tuple(range(int(lay["sell_board_offset"]), int(lay["sell_board_offset"]) + max_board_slots))
    card_off = int(lay.get("card_offset", -1))
    card_pick = (card_off, card_off + 1) if card_off >= 0 else ()

    slot_set = set(shop_buy + bench_deploy + bench_sell + board_recall + board_sell + card_pick)
    global_actions = tuple(i for i in range(total) if i not in slot_set)

    mapping: Dict[str, Tuple[int, ...]] = {
        "shop_buy": shop_buy,
        "bench_deploy": bench_deploy,
        "bench_sell": bench_sell,
        "board_recall": board_recall,
        "board_sell": board_sell,
        "card_pick": card_pick,
        "global": global_actions,
    }
    concat_order: Tuple[int, ...] = (
        shop_buy
        + bench_deploy
        + bench_sell
        + board_recall
        + board_sell
        + card_pick
        + global_actions
    )
    if len(concat_order) != total or sorted(concat_order) != list(range(total)):
        raise ValueError(
            f"Dynamic pointer action spec failed bijection check for total={total}: len={len(concat_order)}"
        )
    act_to_pos = {act: pos for pos, act in enumerate(concat_order)}
    action_perm = tuple(act_to_pos[i] for i in range(total))
    return {
        "total_actions": total,
        "mapping": mapping,
        "concat_order": concat_order,
        "action_perm": action_perm,
        "global_dim": len(global_actions),
        "has_card_pick": len(card_pick) > 0,
        "group_counts": {k: len(v) for k, v in mapping.items()},
    }


_DEFAULT_POINTER_SPEC = build_pointer_action_spec(_default_v3_action_layout())
POINTER_ACTION_MAPPING: Dict[str, Tuple[int, ...]] = _DEFAULT_POINTER_SPEC["mapping"]
POINTER_SHOP_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["shop_buy"]
POINTER_DEPLOY_BENCH_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["bench_deploy"]
POINTER_SELL_BENCH_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["bench_sell"]
POINTER_RECALL_BOARD_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["board_recall"]
POINTER_SELL_BOARD_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["board_sell"]
POINTER_CARD_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["card_pick"]
POINTER_GLOBAL_ACTIONS: Tuple[int, ...] = POINTER_ACTION_MAPPING["global"]
_POINTER_CONCAT_ORDER: Tuple[int, ...] = _DEFAULT_POINTER_SPEC["concat_order"]
_ACTION_TO_CONCAT_IDX: Dict[int, int] = {act: pos for pos, act in enumerate(_POINTER_CONCAT_ORDER)}
POINTER_ACTION_PERM: Tuple[int, ...] = _DEFAULT_POINTER_SPEC["action_perm"]


def validate_pointer_action_mapping(action_layout: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Verify exact 1-to-1 bijection between pointer groups and action indices `0..total-1`."""
    spec = build_pointer_action_spec(action_layout)
    mapping = spec["mapping"]
    total = int(spec["total_actions"])
    seen: List[int] = []
    for group_actions in mapping.values():
        seen.extend(group_actions)

    expected = list(range(total))
    seen_sorted = sorted(seen)
    duplicates = sorted({a for a in seen if seen.count(a) > 1})
    missing = sorted(set(expected) - set(seen))
    extra = sorted(set(seen) - set(expected))

    if duplicates or missing or extra or seen_sorted != expected:
        raise ValueError(
            f"Pointer action mapping mismatch for total={total}: "
            f"missing={missing}, duplicates={duplicates}, extra={extra}"
        )

    return {
        "total_actions": total,
        "mapped_count": len(seen),
        "duplicates": duplicates,
        "missing": missing,
        "extra": extra,
        "exact_bijection": True,
        "group_counts": dict(spec["group_counts"]),
    }


def compute_entity_obs_layout(config: Any, obs_schema_version: Optional[str] = None) -> Dict[str, int]:
    """Compute exact token slice offsets for canonical `3.0.0` (`obs_n == 1759`)."""
    orig_ver = config.raw.get("obs_schema_version")
    try:
        if obs_schema_version is not None:
            config.raw["obs_schema_version"] = str(obs_schema_version)
        obs_n = int(get_observation_size(config))
        num_units = len(config.units)
        shop_slots = int(config.economy.get("shop_slots", 5))
        bench_size = int(config.board.get("bench_size", 8))
        max_board_slots = int(config.economy.get("max_level", 10)) + 4
        base_dim = 7
        shop_slot_dim = 5 + num_units
        bench_slot_dim = 5 + num_units
        board_slot_dim = 7 + num_units
        shop_offset = base_dim
        bench_offset = shop_offset + shop_slots * shop_slot_dim
        board_offset = bench_offset + bench_size * bench_slot_dim
        tail_offset = board_offset + max_board_slots * board_slot_dim
        tail_dim = obs_n - tail_offset

        num_synergies = len(config.synergies) if config.feature_flags.use_synergies else 0
        item_bag_size = int(config.board.get("item_bag_size", 6)) if config.feature_flags.use_items else 0
        num_item_types = len(config.raw.get("item_archetypes", []))
        extra_items = (3 + item_bag_size * (1 + num_item_types)) if config.feature_flags.use_items else 0
        has_v3_card_offers = 1 if config.feature_flags.use_cards else 0
        card_phase_offset = (tail_offset + num_synergies + extra_items) if config.feature_flags.use_cards else -1
        emblem_dim = len(config.raw.get("emblem_archetypes", [])) if config.feature_flags.use_emblems else 0

        return {
            "obs_n": obs_n,
            "num_units": num_units,
            "base_dim": base_dim,
            "shop_offset": shop_offset,
            "shop_slots": shop_slots,
            "shop_slot_dim": shop_slot_dim,
            "bench_offset": bench_offset,
            "bench_size": bench_size,
            "bench_slot_dim": bench_slot_dim,
            "board_offset": board_offset,
            "max_board_slots": max_board_slots,
            "board_slot_dim": board_slot_dim,
            "tail_offset": tail_offset,
            "tail_dim": tail_dim,
            "card_phase_offset": card_phase_offset,
            "card_offers_dim": 24 if has_v3_card_offers else 0,
            "emblem_dim": emblem_dim,
            "num_tokens": shop_slots + bench_size + max_board_slots + 2 + 1,  # 30 entity tokens
        }
    finally:
        if obs_schema_version is not None:
            if orig_ver is None:
                config.raw.pop("obs_schema_version", None)
            else:
                config.raw["obs_schema_version"] = orig_ver


def _default_v3_layout() -> Dict[str, int]:
    return {
        "obs_n": 1759,
        "num_units": 53,
        "base_dim": 7,
        "shop_offset": 7,
        "shop_slots": 5,
        "shop_slot_dim": 58,
        "bench_offset": 297,
        "bench_size": 8,
        "bench_slot_dim": 58,
        "board_offset": 761,
        "max_board_slots": 14,
        "board_slot_dim": 60,
        "tail_offset": 1601,
        "tail_dim": 158,
        "card_phase_offset": 1666,
        "card_offers_dim": 24,
        "emblem_dim": 7,
        "num_tokens": 30,
    }


def build_entity_padding_mask(
    obs: Any,
    obs_layout: Optional[Dict[str, int]] = None,
    mask_value: float = MASK_VALUE_DEFAULT,
) -> Any:
    """Compute additive `(batch, 30)` padding mask for Shop(5)+Bench(8)+Board(14)+Card(2)+Global(1).

    Returns `0.0` for occupied/active tokens and `mask_value` (`-1e4`) for:
      - empty Shop slots (`occupied_flag <= 0.5`)
      - empty Bench slots (`occupied_flag <= 0.5`)
      - empty Board slots (`occupied_flag <= 0.5`)
      - inactive Card Offer tokens when `card_phase_active <= 0.5`
    Global token (index 29) is always active (`0.0`).

    Works seamlessly for both `numpy.ndarray` and `torch.Tensor` inputs (ONNX-safe).
    """
    lay = obs_layout or _default_v3_layout()
    shop_off = int(lay["shop_offset"])
    shop_n = int(lay["shop_slots"])
    shop_d = int(lay["shop_slot_dim"])
    bench_off = int(lay["bench_offset"])
    bench_n = int(lay["bench_size"])
    bench_d = int(lay["bench_slot_dim"])
    board_off = int(lay["board_offset"])
    board_n = int(lay["max_board_slots"])
    board_d = int(lay["board_slot_dim"])
    card_phase_off = int(lay.get("card_phase_offset", -1))
    card_offers_dim = int(lay.get("card_offers_dim", 0))

    mv = float(mask_value)

    if isinstance(obs, np.ndarray):
        arr = obs if obs.ndim == 2 else obs[None, :]
        b = arr.shape[0]
        shop_occ = arr[:, shop_off : shop_off + shop_n * shop_d].reshape(b, shop_n, shop_d)[:, :, 0] > 0.5
        bench_occ = arr[:, bench_off : bench_off + bench_n * bench_d].reshape(b, bench_n, bench_d)[:, :, 0] > 0.5
        board_occ = arr[:, board_off : board_off + board_n * board_d].reshape(b, board_n, board_d)[:, :, 0] > 0.5
        if card_offers_dim == 24 and 0 <= card_phase_off < arr.shape[1]:
            card_active = np.repeat((arr[:, card_phase_off : card_phase_off + 1] > 0.5), 2, axis=1)
        else:
            card_active = np.zeros((b, 2), dtype=bool)
        global_active = np.ones((b, 1), dtype=bool)
        active = np.concatenate([shop_occ, bench_occ, board_occ, card_active, global_active], axis=1)
        return np.where(active, 0.0, mv).astype(np.float32)

    # PyTorch path (lazy import so module stays strictly torch-free when torch is absent)
    import torch  # type: ignore

    t_obs = obs if obs.dim() == 2 else obs.unsqueeze(0)
    dtype = t_obs.dtype
    obs_n_static = int(lay.get("obs_n", 0))
    if obs_n_static <= 0:
        obs_n_static = int(t_obs.size(1))
    shop_occ = (t_obs[:, shop_off : shop_off + shop_n * shop_d].reshape(-1, shop_n, shop_d)[:, :, 0] > 0.5).to(dtype)
    bench_occ = (t_obs[:, bench_off : bench_off + bench_n * bench_d].reshape(-1, bench_n, bench_d)[:, :, 0] > 0.5).to(dtype)
    board_occ = (t_obs[:, board_off : board_off + board_n * board_d].reshape(-1, board_n, board_d)[:, :, 0] > 0.5).to(dtype)
    if card_offers_dim == 24 and 0 <= card_phase_off < obs_n_static:
        c_flag = (t_obs[:, card_phase_off : card_phase_off + 1] > 0.5).to(dtype)
        card_active = torch.cat([c_flag, c_flag], dim=1)
    else:
        card_active = torch.zeros_like(t_obs[:, :2])
    global_active = torch.ones_like(t_obs[:, :1])
    active = torch.cat([shop_occ, bench_occ, board_occ, card_active, global_active], dim=1)
    return (1.0 - active) * mv


def compute_masked_sdpa_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    pad_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy reference for explicit Scaled Dot-Product Attention with additive `(B, 1, 1, T)` mask.

    Returns `(context, attention_weights)` for verification without PyTorch.
    """
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = np.matmul(q, np.swapaxes(k, -2, -1)) * scale
    if pad_mask is not None:
        scores = scores + pad_mask[:, None, None, :]
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores - scores_max)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    ctx = np.matmul(weights, v)
    return ctx.astype(np.float32), weights.astype(np.float32)


def masked_pool_numpy(seq: np.ndarray, pad_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy reference for masked mean/max pooling over entity tokens (excluding global index -1)."""
    h_ent = seq[:, :-1, :]
    active = (pad_mask[:, :-1] > -0.5).astype(np.float32)
    active_w = active[:, :, None]
    denom = np.maximum(np.sum(active_w, axis=1), 1.0)
    h_mean = np.sum(h_ent * active_w, axis=1) / denom
    has_any = (np.sum(active, axis=1, keepdims=True) > 0.0).astype(np.float32)
    masked_vals = h_ent + (1.0 - active_w) * MASK_VALUE_DEFAULT
    h_max = np.max(masked_vals, axis=1) * has_any
    return h_mean.astype(np.float32), h_max.astype(np.float32)


try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # type: ignore

    class _ExplicitPreLNTransformerBlock(nn.Module):
        """ONNX-opset-17-safe Pre-LN Transformer block using explicit Q/K/V SDPA."""

        def __init__(self, d_model: int = 128, nhead: int = 4, d_ff: int = 256) -> None:
            super().__init__()
            assert d_model % nhead == 0, "d_model must be divisible by nhead"
            self.d_model = d_model
            self.nhead = nhead
            self.head_dim = d_model // nhead
            self.scale = 1.0 / math.sqrt(float(self.head_dim))

            self.norm1 = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)

            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model),
            )

        def forward(self, x: "torch.Tensor", attn_mask: Optional["torch.Tensor"] = None) -> "torch.Tensor":
            b, t, d = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(b, t, self.nhead, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(b, t, self.nhead, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(b, t, self.nhead, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                # attn_mask: (B, 1, 1, T) additive mask (0.0 valid, -1e4 masked)
                scores = scores + attn_mask
            weights = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.out_proj(ctx)
            x = x + self.ffn(self.norm2(x))
            return x

    def _masked_entity_pool(
        h_ent: "torch.Tensor",
        pad_mask: "torch.Tensor",
        num_ent: int,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Masked mean and max pooling over non-global entity tokens (`0..num_ent-1`)."""
        active = (pad_mask[:, :num_ent] > -0.5).to(h_ent.dtype)
        active_w = active.unsqueeze(-1)
        denom = active_w.sum(dim=1).clamp_min(1.0)
        h_mean = (h_ent * active_w).sum(dim=1) / denom
        has_any = (active.sum(dim=1, keepdim=True) > 0.0).to(h_ent.dtype)
        h_max = (h_ent + (1.0 - active_w) * MASK_VALUE_DEFAULT).max(dim=1).values * has_any
        return h_mean, h_max

    class EntityTransformerExtractor(BaseFeaturesExtractor):
        """Tokenizes Shop(5)+Bench(8)+Board(14)+CardOffers(2)+Global(1) = 30 entity tokens."""

        def __init__(
            self,
            observation_space: Any,
            features_dim: int = 256,
            obs_layout: Optional[Dict[str, int]] = None,
            d_model: int = 128,
            nhead: int = 4,
            num_layers: int = 2,
            d_ff: int = 256,
            unit_embed_dim: int = 32,
            **_: Any,
        ) -> None:
            super().__init__(observation_space, features_dim=features_dim)
            lay = obs_layout or _default_v3_layout()
            self.lay = lay
            self.d_model = int(d_model)
            num_units = int(lay["num_units"])
            self.unit_proj = nn.Linear(num_units, int(unit_embed_dim))
            self.shop_proj = nn.Linear(5 + int(unit_embed_dim), self.d_model)
            self.bench_proj = nn.Linear(5 + int(unit_embed_dim), self.d_model)
            self.board_proj = nn.Linear(7 + int(unit_embed_dim), self.d_model)
            self.card_proj = nn.Linear(12, self.d_model)
            global_in = int(lay["base_dim"]) + max(0, int(lay["tail_dim"]) - int(lay.get("card_offers_dim", 0)))
            self.global_proj = nn.Sequential(
                nn.Linear(global_in, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.type_emb = nn.Embedding(5, self.d_model)
            self.register_buffer("shop_type_ids", torch.zeros((1, int(lay["shop_slots"])), dtype=torch.long), persistent=False)
            self.register_buffer("bench_type_ids", torch.ones((1, int(lay["bench_size"])), dtype=torch.long), persistent=False)
            self.register_buffer("board_type_ids", torch.full((1, int(lay["max_board_slots"])), 2, dtype=torch.long), persistent=False)
            self.register_buffer("card_type_ids", torch.full((1, 2), 3, dtype=torch.long), persistent=False)
            self.register_buffer("global_type_ids", torch.full((1, 1), 4, dtype=torch.long), persistent=False)
            self.blocks = nn.ModuleList(
                [_ExplicitPreLNTransformerBlock(self.d_model, int(nhead), int(d_ff)) for _ in range(int(num_layers))]
            )
            self.out_norm = nn.LayerNorm(self.d_model)
            self.fuse = nn.Sequential(
                nn.Linear(self.d_model * 3, features_dim),
                nn.LayerNorm(features_dim),
                nn.ReLU(),
            )
            self._last_tokens: Optional[Tuple[Any, ...]] = None
            self._last_pad_mask: Optional["torch.Tensor"] = None

        def forward_tokens_with_mask(
            self, obs: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            """Pure stateless forward returning `(h_shop, h_bench, h_board, h_card, h_global, pad_mask)`."""
            lay = self.lay
            b = obs.shape[0]
            nu = int(lay["num_units"])

            shop_raw = obs[:, lay["shop_offset"] : lay["bench_offset"]].view(b, lay["shop_slots"], lay["shop_slot_dim"])
            bench_raw = obs[:, lay["bench_offset"] : lay["board_offset"]].view(b, lay["bench_size"], lay["bench_slot_dim"])
            board_raw = obs[:, lay["board_offset"] : lay["tail_offset"]].view(b, lay["max_board_slots"], lay["board_slot_dim"])

            shop_tok = self.shop_proj(torch.cat([shop_raw[:, :, :5], self.unit_proj(shop_raw[:, :, 5 : 5 + nu])], dim=-1))
            bench_tok = self.bench_proj(torch.cat([bench_raw[:, :, :5], self.unit_proj(bench_raw[:, :, 5 : 5 + nu])], dim=-1))
            board_tok = self.board_proj(torch.cat([board_raw[:, :, :7], self.unit_proj(board_raw[:, :, 7 : 7 + nu])], dim=-1))

            tail_raw = obs[:, lay["tail_offset"] :]
            card_dim = int(lay.get("card_offers_dim", 0))
            if card_dim == 24:
                em_dim = int(lay.get("emblem_dim", 7))
                if em_dim > 0:
                    c_raw = tail_raw[:, -(24 + em_dim) : -em_dim].view(b, 2, 12)
                    g_tail = torch.cat([tail_raw[:, : -(24 + em_dim)], tail_raw[:, -em_dim:]], dim=-1)
                else:
                    c_raw = tail_raw[:, -24:].view(b, 2, 12)
                    g_tail = tail_raw[:, :-24]
                card_tok = self.card_proj(c_raw)
            else:
                card_tok = torch.zeros(b, 2, self.d_model, dtype=obs.dtype, device=obs.device)
                g_tail = tail_raw
            g_tok = self.global_proj(torch.cat([obs[:, : lay["base_dim"]], g_tail], dim=-1)).unsqueeze(1)

            shop_tok = shop_tok + self.type_emb(self.shop_type_ids)
            bench_tok = bench_tok + self.type_emb(self.bench_type_ids)
            board_tok = board_tok + self.type_emb(self.board_type_ids)
            card_tok = card_tok + self.type_emb(self.card_type_ids)
            g_tok = g_tok + self.type_emb(self.global_type_ids)

            pad_mask = build_entity_padding_mask(obs, lay, mask_value=MASK_VALUE_DEFAULT)
            attn_mask = pad_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)

            seq = torch.cat([shop_tok, bench_tok, board_tok, card_tok, g_tok], dim=1)
            for blk in self.blocks:
                seq = blk(seq, attn_mask=attn_mask)
            seq = self.out_norm(seq)

            i1 = lay["shop_slots"]
            i2 = i1 + lay["bench_size"]
            i3 = i2 + lay["max_board_slots"]
            i4 = i3 + 2
            return seq[:, :i1], seq[:, i1:i2], seq[:, i2:i3], seq[:, i3:i4], seq[:, i4], pad_mask

        def forward_tokens(
            self, obs: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            h_shop, h_bench, h_board, h_card, h_global, _ = self.forward_tokens_with_mask(obs)
            return h_shop, h_bench, h_board, h_card, h_global

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            h_shop, h_bench, h_board, h_card, h_global, pad_mask = self.forward_tokens_with_mask(obs)
            h_ent = torch.cat([h_shop, h_bench, h_board, h_card], dim=1)
            h_mean, h_max = _masked_entity_pool(h_ent, pad_mask, h_ent.shape[1])
            return self.fuse(torch.cat([h_global, h_mean, h_max], dim=-1))

    class EntityPointerActionHead(nn.Module):
        """ONNX-opset-17-safe factorized pointer head routing logits directly from entity tokens."""

        def __init__(self, d_model: int = 128, action_layout: Optional[Dict[str, int]] = None) -> None:
            super().__init__()
            spec = build_pointer_action_spec(action_layout)
            self.d_model = int(d_model)
            self.has_card_pick = bool(spec["has_card_pick"])
            self.shop_buy_head = nn.Linear(self.d_model, 1)
            self.bench_deploy_head = nn.Linear(self.d_model, 1)
            self.bench_sell_head = nn.Linear(self.d_model, 1)
            self.board_recall_head = nn.Linear(self.d_model, 1)
            self.board_sell_head = nn.Linear(self.d_model, 1)
            self.card_pick_head = nn.Linear(self.d_model, 1)
            self.global_head = nn.Linear(self.d_model, int(spec["global_dim"]))
            self.register_buffer("action_perm", torch.tensor(spec["action_perm"], dtype=torch.long))

        def forward(
            self,
            h_shop: "torch.Tensor",
            h_bench: "torch.Tensor",
            h_board: "torch.Tensor",
            h_card: "torch.Tensor",
            h_global: "torch.Tensor",
        ) -> "torch.Tensor":
            shop_buy = self.shop_buy_head(h_shop).squeeze(-1)
            bench_deploy = self.bench_deploy_head(h_bench).squeeze(-1)
            bench_sell = self.bench_sell_head(h_bench).squeeze(-1)
            board_recall = self.board_recall_head(h_board).squeeze(-1)
            board_sell = self.board_sell_head(h_board).squeeze(-1)
            global_logits = self.global_head(h_global)
            parts = [shop_buy, bench_deploy, bench_sell, board_recall, board_sell]
            if self.has_card_pick:
                parts.append(self.card_pick_head(h_card).squeeze(-1))
            parts.append(global_logits)
            concat_logits = torch.cat(parts, dim=-1)
            return torch.index_select(concat_logits, dim=1, index=self.action_perm)

    class EntityPointerCriticHead(nn.Module):
        """Value head over `[H_global, masked_mean(H_entities), masked_max(H_entities)] -> MLP([256, 128, 1])`."""

        def __init__(self, d_model: int = 128) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(int(d_model) * 3, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
            )

        def forward(
            self,
            h_shop: "torch.Tensor",
            h_bench: "torch.Tensor",
            h_board: "torch.Tensor",
            h_card: "torch.Tensor",
            h_global: "torch.Tensor",
            pad_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            h_ent = torch.cat([h_shop, h_bench, h_board, h_card], dim=1)
            if pad_mask is not None:
                h_mean, h_max = _masked_entity_pool(h_ent, pad_mask, h_ent.shape[1])
            else:
                h_mean = h_ent.mean(dim=1)
                h_max = h_ent.max(dim=1).values
            return self.net(torch.cat([h_global, h_mean, h_max], dim=-1))

except Exception:  # pragma: no cover
    EntityTransformerExtractor = None  # type: ignore
    EntityPointerActionHead = None  # type: ignore
    EntityPointerCriticHead = None  # type: ignore

try:
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy  # type: ignore

    class EntityPointerMaskablePolicy(MaskableActorCriticPolicy):
        """Pointer-Style MaskableActorCriticPolicy routing slot logits directly from entity tokens.

        Action mapping (canonical v3.0.0, action_n == 65):
          - BUY_SHOP_i (1..5) from H_shop[:, i]
          - DEPLOY_BENCH_j (8..15) & SELL_BENCH_j (16..23) from H_bench[:, j]
          - RECALL_BOARD_k (24..37) & SELL_BOARD_k (38..51) from H_board[:, k]
          - PICK_CARD_0/1 (61..62) from H_card[:, 0..1]
          - Global actions (0, 6, 7, 52..60, 63, 64) from H_global

        Critic head: concat([H_global, masked_mean(H_entities), masked_max(H_entities)]) -> MLP([256, 128, 1]).
        """

        def __init__(
            self,
            *args: Any,
            use_pointer_head: bool = True,
            action_layout: Optional[Dict[str, int]] = None,
            **kwargs: Any,
        ) -> None:
            self.use_pointer_head = bool(use_pointer_head)
            self.pointer_action_layout = dict(action_layout) if action_layout is not None else None
            validate_pointer_action_mapping(self.pointer_action_layout)
            super().__init__(*args, **kwargs)
            if self.use_pointer_head:
                d_model = int(getattr(self.pi_features_extractor, "d_model", 128))
                self.pointer_actor_head = EntityPointerActionHead(
                    d_model=d_model,
                    action_layout=self.pointer_action_layout,
                )
                self.pointer_critic_head = EntityPointerCriticHead(d_model=d_model)
                # SB3-compatible orthogonal init for pointer heads
                for _mod in self.pointer_actor_head.modules():
                    if isinstance(_mod, nn.Linear):
                        nn.init.orthogonal_(_mod.weight, gain=0.01)
                        if _mod.bias is not None:
                            nn.init.constant_(_mod.bias, 0.0)
                _critic_linears = [m for m in self.pointer_critic_head.net.modules() if isinstance(m, nn.Linear)]
                for _idx, _mod in enumerate(_critic_linears):
                    _gain = 1.0 if _idx == len(_critic_linears) - 1 else float(np.sqrt(2.0))
                    nn.init.orthogonal_(_mod.weight, gain=_gain)
                    if _mod.bias is not None:
                        nn.init.constant_(_mod.bias, 0.0)
                # Freeze unused SB3 MLP/fuse branches so optimizer only tracks active pointer params
                _unused_modules = [
                    getattr(self, "mlp_extractor", None),
                    getattr(self, "action_net", None),
                    getattr(self, "value_net", None),
                    getattr(getattr(self, "pi_features_extractor", None), "fuse", None),
                    getattr(getattr(self, "vf_features_extractor", None), "fuse", None),
                ]
                for _um in _unused_modules:
                    if _um is not None:
                        for _p in _um.parameters():
                            _p.requires_grad = False
                if hasattr(self, "optimizer") and self.optimizer is not None:
                    _active_params = [p for p in self.parameters() if p.requires_grad]
                    self.optimizer = self.optimizer_class(
                        _active_params,
                        lr=self.optimizer.param_groups[0]["lr"],
                        **self.optimizer_kwargs,
                    )

        def _pointer_logits_from_obs(self, obs: "torch.Tensor") -> Tuple["torch.Tensor", Tuple[Any, ...], Any]:
            h_shop, h_bench, h_board, h_card, h_global, pad_mask = self.pi_features_extractor.forward_tokens_with_mask(obs)
            logits = self.pointer_actor_head(h_shop, h_bench, h_board, h_card, h_global)
            return logits, (h_shop, h_bench, h_board, h_card, h_global), pad_mask

        def _pointer_values_from_obs(self, obs: "torch.Tensor") -> "torch.Tensor":
            h_shop, h_bench, h_board, h_card, h_global, pad_mask = self.vf_features_extractor.forward_tokens_with_mask(obs)
            return self.pointer_critic_head(h_shop, h_bench, h_board, h_card, h_global, pad_mask=pad_mask)

        def forward(
            self,
            obs: "torch.Tensor",
            deterministic: bool = False,
            action_masks: Optional[np.ndarray] = None,
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            if not self.use_pointer_head:
                return super().forward(obs, deterministic=deterministic, action_masks=action_masks)
            logits, pi_tokens, pi_mask = self._pointer_logits_from_obs(obs)
            distribution = self.action_dist.proba_distribution(action_logits=logits)
            if action_masks is not None:
                distribution.apply_masking(action_masks)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
            if self.share_features_extractor:
                values = self.pointer_critic_head(*pi_tokens, pad_mask=pi_mask)
            else:
                values = self._pointer_values_from_obs(obs)
            return actions, values, log_prob

        def get_distribution(
            self,
            obs: "torch.Tensor",
            action_masks: Optional[np.ndarray] = None,
        ) -> Any:
            if not self.use_pointer_head:
                return super().get_distribution(obs, action_masks=action_masks)
            logits, _, _ = self._pointer_logits_from_obs(obs)
            distribution = self.action_dist.proba_distribution(action_logits=logits)
            if action_masks is not None:
                distribution.apply_masking(action_masks)
            return distribution

        def predict_values(self, obs: "torch.Tensor") -> "torch.Tensor":
            if not self.use_pointer_head:
                return super().predict_values(obs)
            return self._pointer_values_from_obs(obs)

        def evaluate_actions(
            self,
            obs: "torch.Tensor",
            actions: "torch.Tensor",
            action_masks: Optional[np.ndarray] = None,
        ) -> Tuple["torch.Tensor", "torch.Tensor", Optional["torch.Tensor"]]:
            if not self.use_pointer_head:
                return super().evaluate_actions(obs, actions, action_masks=action_masks)
            logits, pi_tokens, pi_mask = self._pointer_logits_from_obs(obs)
            distribution = self.action_dist.proba_distribution(action_logits=logits)
            if action_masks is not None:
                distribution.apply_masking(action_masks)
            log_prob = distribution.log_prob(actions)
            entropy = distribution.entropy()
            if self.share_features_extractor:
                values = self.pointer_critic_head(*pi_tokens, pad_mask=pi_mask)
            else:
                values = self._pointer_values_from_obs(obs)
            return values, log_prob, entropy

        def _predict(
            self,
            observation: "torch.Tensor",
            deterministic: bool = False,
            action_masks: Optional[np.ndarray] = None,
        ) -> "torch.Tensor":
            return self.get_distribution(observation, action_masks=action_masks).get_actions(deterministic=deterministic)

except Exception:  # pragma: no cover
    EntityPointerMaskablePolicy = None  # type: ignore


__all__ = [
    "MASK_VALUE_DEFAULT",
    "POINTER_SHOP_ACTIONS",
    "POINTER_DEPLOY_BENCH_ACTIONS",
    "POINTER_SELL_BENCH_ACTIONS",
    "POINTER_RECALL_BOARD_ACTIONS",
    "POINTER_SELL_BOARD_ACTIONS",
    "POINTER_CARD_ACTIONS",
    "POINTER_GLOBAL_ACTIONS",
    "POINTER_ACTION_MAPPING",
    "POINTER_ACTION_PERM",
    "build_pointer_action_spec",
    "validate_pointer_action_mapping",
    "compute_entity_obs_layout",
    "build_entity_padding_mask",
    "compute_masked_sdpa_numpy",
    "masked_pool_numpy",
    "EntityTransformerExtractor",
    "EntityPointerActionHead",
    "EntityPointerCriticHead",
    "EntityPointerMaskablePolicy",
]
