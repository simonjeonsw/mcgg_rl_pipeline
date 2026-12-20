"""Configuration loader and validator for MCGG RL pipeline.

All game balance parameters and feature flags are loaded strictly from
`configs/mcgg_config.json` so simulation and training code never hardcode values.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/mcgg_rl_pipeline")


@dataclass(frozen=True)
class FeatureFlags:
    use_melee_ranged_roles: bool = True
    use_items: bool = False
    use_cards: bool = False
    use_synergies: bool = True
    use_commanders: bool = False
    use_emblems: bool = True
    use_lobby_bots: bool = False
    use_spatial_combat: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureFlags":
        return cls(
            use_melee_ranged_roles=bool(data.get("use_melee_ranged_roles", True)),
            use_items=bool(data.get("use_items", False)),
            use_cards=bool(data.get("use_cards", False)),
            use_synergies=bool(data.get("use_synergies", True)),
            use_commanders=bool(data.get("use_commanders", False)),
            use_emblems=bool(data.get("use_emblems", True)),
            use_lobby_bots=bool(data.get("use_lobby_bots", False)),
            use_spatial_combat=bool(data.get("use_spatial_combat", False)),
        )


@dataclass(frozen=True)
class UnitDef:
    id: str
    name: str
    cost: int
    role: str
    synergies: List[str]
    base_hp: float
    base_atk: float
    attack_range: int
    attack_speed: float
    shop_rollable: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnitDef":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            cost=int(data["cost"]),
            role=str(data.get("role", "melee")),
            synergies=[str(s) for s in data.get("synergies", [])],
            base_hp=float(data["base_hp"]),
            base_atk=float(data["base_atk"]),
            attack_range=int(data.get("attack_range", 1)),
            attack_speed=float(data.get("attack_speed", 0.75)),
            shop_rollable=bool(data.get("shop_rollable", True)),
        )


@dataclass(frozen=True)
class SynergyDef:
    id: str
    thresholds: List[int]
    bonus_hp: float
    bonus_atk: float
    bonus_def: float = 0.0
    bonus_aspd_pct: float = 0.0
    lifesteal_pct: float = 0.0
    start_mana: float = 0.0
    shield_pct: float = 0.0
    tier_modifiers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    special_mechanics: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SynergyDef":
        return cls(
            id=str(data["id"]),
            thresholds=sorted(int(t) for t in data.get("thresholds", [])),
            bonus_hp=float(data.get("bonus_hp", 0.0)),
            bonus_atk=float(data.get("bonus_atk", 0.0)),
            bonus_def=float(data.get("bonus_def", 0.0)),
            bonus_aspd_pct=float(data.get("bonus_aspd_pct", 0.0)),
            lifesteal_pct=float(data.get("lifesteal_pct", 0.0)),
            start_mana=float(data.get("start_mana", 0.0)),
            shield_pct=float(data.get("shield_pct", 0.0)),
            tier_modifiers=dict(data.get("tier_modifiers", {})),
            special_mechanics=dict(data.get("special_mechanics", {})),
        )


@dataclass
class MCGGConfig:
    schema_version: str
    feature_flags: FeatureFlags
    economy: Dict[str, Any]
    board: Dict[str, Any]
    shop_odds_by_level: Dict[int, Dict[int, float]]
    pool_sizes_by_cost: Dict[int, int]
    roles: List[str]
    synergies: List[SynergyDef]
    units: List[UnitDef]
    items: List[Dict[str, Any]] = field(default_factory=list)
    cards: List[Dict[str, Any]] = field(default_factory=list)
    combat: Dict[str, Any] = field(default_factory=dict)
    rewards: Dict[str, Any] = field(default_factory=dict)
    manual_notes_metadata: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def unit_by_id(self) -> Dict[str, UnitDef]:
        return {u.id: u for u in self.units}

    @property
    def synergy_by_id(self) -> Dict[str, SynergyDef]:
        return {s.id: s for s in self.synergies}

    @property
    def obs_schema_version(self) -> str:
        return str(self.raw.get("obs_schema_version", self.schema_version or "3.0.0"))


def resolve_config_path(rel_or_abs: str | Path, project_root: Optional[Path] = None) -> Path:
    """Resolve a project-relative (or absolute) config asset path portably on Windows and Linux."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    root = project_root if project_root is not None else resolve_project_root()
    return (root / p).resolve()


def resolve_project_root(explicit_root: Optional[str | Path] = None) -> Path:
    """Resolve pipeline root from explicit arg, DRIVE_ROOT env, or local repo root."""
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    env_root = os.environ.get("DRIVE_ROOT")
    if env_root:
        p = Path(env_root).expanduser()
        if p.exists():
            return p.resolve()
    return Path(__file__).resolve().parent.parent


def get_fast_bot_combat(config: MCGGConfig) -> bool:
    """Safely read `lobby_bots.fast_bot_vs_bot_combat` with strict `False` default."""
    return bool(config.raw.get("lobby_bots", {}).get("fast_bot_vs_bot_combat", False))


def validate_config_dict(data: Dict[str, Any]) -> None:
    """Validate required sections and numeric invariants in mcgg_config.json."""
    required_keys = [
        "feature_flags",
        "economy",
        "board",
        "shop_odds_by_level",
        "pool_sizes_by_cost",
        "units",
        "combat",
        "rewards",
    ]
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"mcgg_config.json missing required keys: {missing}")

    if not data["units"]:
        raise ValueError("mcgg_config.json must define at least one unit in 'units'.")

    rewards_dict = data.get("rewards")
    if not isinstance(rewards_dict, dict):
        raise ValueError("mcgg_config.json 'rewards' must be a JSON object.")
    required_reward_keys = [
        "win_round",
        "lose_round",
        "win_match",
        "lose_match",
        "hp_delta_weight",
        "synergy_step_bonus",
        "illegal_action_penalty",
        "star_2_upgrade_bonus",
        "star_3_upgrade_bonus",
        "star_3_high_cost_multiplier",
        "star_3_five_cost_bonus",
        "interest_earned_weight",
        "ultra_synergy_bonus",
        "placement_rewards",
    ]
    missing_rewards = [k for k in required_reward_keys if k not in rewards_dict]
    if missing_rewards:
        raise ValueError(f"mcgg_config.json 'rewards' missing required keys: {missing_rewards}")

    for level_str, odds in data["shop_odds_by_level"].items():
        total = sum(float(v) for v in odds.values())
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"shop_odds_by_level[{level_str}] must sum to 1.0, got {total:.4f}"
            )

    if int(data["economy"].get("shop_slots", 0)) <= 0:
        raise ValueError("economy.shop_slots must be positive.")
    if int(data["board"].get("bench_size", 0)) <= 0:
        raise ValueError("board.bench_size must be positive.")

    lobby_bots_dict = data.get("lobby_bots")
    if not isinstance(lobby_bots_dict, dict):
        raise ValueError("mcgg_config.json missing required 'lobby_bots' object.")
    fast_combat_dict = lobby_bots_dict.get("fast_combat")
    if not isinstance(fast_combat_dict, dict):
        raise ValueError("mcgg_config.json 'lobby_bots' missing required 'fast_combat' object.")
    cal_dict = fast_combat_dict.get("calibration")
    if not isinstance(cal_dict, dict):
        raise ValueError("mcgg_config.json 'lobby_bots.fast_combat' missing required 'calibration' object.")
    required_cal_keys = [
        "max_agent_placement_diff",
        "max_avg_round_diff",
        "max_elim_round_ks",
        "min_speedup",
    ]
    missing_cal = [k for k in required_cal_keys if k not in cal_dict]
    if missing_cal:
        raise ValueError(
            f"mcgg_config.json 'lobby_bots.fast_combat.calibration' missing required keys: {missing_cal}"
        )

    sc_dict = data.get("spatial_combat")
    if isinstance(sc_dict, dict) and "backend" in sc_dict:
        backend_val = str(sc_dict.get("backend", "auto")).strip().lower()
        if backend_val not in ("auto", "numba", "python", "soa_python"):
            raise ValueError(
                f"mcgg_config.json 'spatial_combat.backend' invalid: {backend_val!r}; "
                "expected one of ('auto', 'numba', 'python', 'soa_python')."
            )

    model_dict = data.get("model")
    if isinstance(model_dict, dict):
        if "architecture" in model_dict:
            arch_val = str(model_dict["architecture"]).strip().lower()
            if arch_val not in ("slot_shared", "entity_transformer"):
                raise ValueError(
                    f"mcgg_config.json 'model.architecture' invalid: {arch_val!r}; "
                    "expected 'slot_shared' or 'entity_transformer'."
                )
        for pos_k in ("features_dim", "slot_hidden", "d_model", "nhead", "num_layers", "d_ff", "unit_embed_dim"):
            if pos_k in model_dict and int(model_dict[pos_k]) <= 0:
                raise ValueError(f"mcgg_config.json 'model.{pos_k}' must be > 0, got {model_dict[pos_k]!r}.")
        if "d_model" in model_dict and "nhead" in model_dict:
            if int(model_dict["d_model"]) % int(model_dict["nhead"]) != 0:
                raise ValueError(
                    f"mcgg_config.json 'model.d_model' ({model_dict['d_model']}) must be divisible by "
                    f"'model.nhead' ({model_dict['nhead']})."
                )

    card_enc = data.get("card_obs_encoding")
    if isinstance(card_enc, dict):
        for denom_k in ("gold_norm", "exp_norm", "cap_norm", "item_norm", "crystal_norm", "hero_norm", "reroll_norm", "combat_norm", "shield_div", "heal_div"):
            if denom_k in card_enc and float(card_enc[denom_k]) <= 0.0:
                raise ValueError(
                    f"mcgg_config.json 'card_obs_encoding.{denom_k}' must be > 0, got {card_enc[denom_k]!r}."
                )

    tr_dict = data.get("training")
    if isinstance(tr_dict, dict):
        for unit_k in ("gamma", "gae_lambda", "round_gamma", "prep_gamma"):
            if unit_k in tr_dict:
                v_f = float(tr_dict[unit_k])
                if not (0.0 < v_f <= 1.0):
                    raise ValueError(
                        f"mcgg_config.json 'training.{unit_k}' must be in (0, 1], got {v_f!r}."
                    )
        if "discount_mode" in tr_dict:
            dm = str(tr_dict["discount_mode"]).strip().lower()
            if dm not in ("step", "round_boundary"):
                raise ValueError(
                    f"mcgg_config.json 'training.discount_mode' invalid: {dm!r}; "
                    "expected 'step' or 'round_boundary'."
                )
        cur_d = tr_dict.get("curriculum")
        if isinstance(cur_d, dict) and "stat_mode" in cur_d:
            sm = str(cur_d["stat_mode"]).strip().lower()
            if sm not in ("window", "ema"):
                raise ValueError(
                    f"mcgg_config.json 'training.curriculum.stat_mode' invalid: {sm!r}; "
                    "expected 'window' or 'ema'."
                )


def load_config(config_path: Optional[str | Path] = None) -> MCGGConfig:
    """Load and validate MCGGConfig from JSON file."""
    if config_path is None:
        path = resolve_project_root() / "configs" / "mcgg_config.json"
    else:
        path = Path(config_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    validate_config_dict(data)

    shop_odds = {
        int(lvl): {int(cost): float(prob) for cost, prob in odds.items()}
        for lvl, odds in data["shop_odds_by_level"].items()
    }
    pool_sizes = {int(c): int(n) for c, n in data["pool_sizes_by_cost"].items()}

    return MCGGConfig(
        schema_version=str(data.get("schema_version", "1.0.0")),
        feature_flags=FeatureFlags.from_dict(data["feature_flags"]),
        economy=dict(data["economy"]),
        board=dict(data["board"]),
        shop_odds_by_level=shop_odds,
        pool_sizes_by_cost=pool_sizes,
        roles=[str(r) for r in data.get("roles", ["melee", "ranged"])],
        synergies=[SynergyDef.from_dict(s) for s in data.get("synergies", [])],
        units=[UnitDef.from_dict(u) for u in data["units"]],
        items=list(data.get("items", [])),
        cards=list(data.get("cards", [])),
        combat=dict(data["combat"]),
        rewards=dict(data["rewards"]),
        manual_notes_metadata=dict(data.get("manual_notes_metadata", {})),
        raw=data,
    )
