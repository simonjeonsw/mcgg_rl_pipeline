"""Training callbacks (`ActorFreezeWarmupCallback`, `AuxRewardAnnealCallback`, `AdaptiveCommanderCurriculumCallback`, `should_refresh_self_play_pool`).

Extracted from `src/train_ppo.py` as real implementations (re-exported by `src.train_ppo`
for 100% backward compatibility).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config_loader import MCGGConfig

try:
    from stable_baselines3.common.callbacks import BaseCallback as _SB3BaseCallback  # type: ignore
except ImportError:
    class _SB3BaseCallback:  # type: ignore
        def __init__(self, verbose: int = 0) -> None:
            self.verbose = verbose
            self.num_timesteps = 0
            self.model: Any = None
            self.training_env: Any = None
            self.locals: Dict[str, Any] = {}



def _get_callback_training_env(callback: Any) -> Any:
    """Safely resolve a callback's VecEnv across SB3 versions (including 2.9+ read-only property)."""
    override = getattr(callback, "_training_env", None)
    if override is not None:
        return override
    model = getattr(callback, "model", None)
    if model is not None and hasattr(model, "get_env"):
        try:
            env = model.get_env()
            if env is not None:
                return env
        except Exception:
            pass
    try:
        return getattr(callback, "training_env", None)
    except (AttributeError, AssertionError):
        return None


class ActorFreezeWarmupCallback(_SB3BaseCallback):
    """Freeze actor modules for the first `freeze_steps` of `model.learn()` so the critic calibrates on-policy.

    Freezes `pi_features_extractor`, `mlp_extractor.policy_net`, and `action_net` (`requires_grad=False`)
    so early PPO `value_loss` updates calibrate `mlp_extractor.value_net` + `value_net` (and any unshared
    `vf_features_extractor`) without catastrophic forgetting of the BC-pretrained actor, then cleanly restores
    original `requires_grad` flags once `freeze_steps` have elapsed or when training ends.
    """

    def __init__(self, freeze_steps: int = 0, verbose: int = 1) -> None:
        super().__init__(verbose=verbose)
        self.freeze_steps: int = max(0, int(freeze_steps))
        self._start_timesteps: int = 0
        self.is_frozen: bool = False
        self._saved_grad_flags: List[Tuple[Any, bool]] = []
        self.unfreeze_count: int = 0

    def _actor_modules(self) -> List[Any]:
        if self.model is None or getattr(self.model, "policy", None) is None:
            return []
        from src.training.onnx_exporter import get_actor_modules

        return list(get_actor_modules(self.model.policy))

    def freeze(self) -> None:
        if self.is_frozen:
            return
        seen: set[int] = set()
        self._saved_grad_flags = []
        for mod in self._actor_modules():
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    self._saved_grad_flags.append((p, bool(p.requires_grad)))
                    p.requires_grad = False
        self.is_frozen = True
        if self.verbose:
            print(
                f"[train_ppo] ActorFreezeWarmupCallback: froze {len(self._saved_grad_flags)} actor tensors "
                f"for first {self.freeze_steps:,} steps (on-policy critic calibration)."
            )

    def unfreeze(self) -> None:
        if not self.is_frozen and not self._saved_grad_flags:
            return
        for p, orig_flag in self._saved_grad_flags:
            p.requires_grad = orig_flag
        restored = len(self._saved_grad_flags)
        self._saved_grad_flags = []
        was_frozen = self.is_frozen
        self.is_frozen = False
        if was_frozen:
            self.unfreeze_count += 1
            if self.verbose:
                print(
                    f"[train_ppo] ActorFreezeWarmupCallback: unfroze {restored} actor tensors "
                    f"@ {int(self.num_timesteps):,} steps."
                )

    def _on_training_start(self) -> None:
        self._start_timesteps = int(self.num_timesteps)
        if self.freeze_steps > 0:
            self.freeze()

    def _on_step(self) -> bool:
        if self.is_frozen and (int(self.num_timesteps) - self._start_timesteps) >= self.freeze_steps:
            self.unfreeze()
        return True

    def _on_training_end(self) -> None:
        self.unfreeze()


class AuxRewardAnnealCallback(_SB3BaseCallback):
    """Linearly anneal non-terminal auxiliary shaping weight (`aux_reward_scale`) across training steps."""

    def __init__(
        self,
        total_timesteps: int,
        start_scale: float = 1.0,
        end_scale: float = 1.0,
        update_every_steps: int = 4096,
        max_ipc_failures: int = 3,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.total_timesteps = max(1, int(total_timesteps))
        self.start_scale = max(0.0, min(1.0, float(start_scale)))
        self.end_scale = max(0.0, min(1.0, float(end_scale)))
        self.update_every_steps = max(1, int(update_every_steps))
        self.max_ipc_failures = max(1, int(max_ipc_failures))
        self.ipc_failure_count = 0
        self._start_timesteps = 0
        self._last_update_step = 0
        self.current_scale = self.start_scale

    def compute_scale(self, steps_elapsed: int) -> float:
        frac = max(0.0, min(1.0, float(steps_elapsed) / float(self.total_timesteps)))
        return self.start_scale + (self.end_scale - self.start_scale) * frac

    def _apply_scale(self, scale: float) -> None:
        self.current_scale = max(0.0, min(1.0, float(scale)))
        _env = _get_callback_training_env(self)
        if _env is not None and hasattr(_env, "env_method"):
            try:
                _env.env_method("set_aux_reward_scale", self.current_scale)
                self.ipc_failure_count = 0
            except Exception as exc:
                self.ipc_failure_count += 1
                print(
                    f"[AuxRewardAnnealCallback] env_method('set_aux_reward_scale') failed "
                    f"({self.ipc_failure_count}/{self.max_ipc_failures}): {exc}"
                )
                if self.ipc_failure_count >= self.max_ipc_failures:
                    raise RuntimeError(
                        f"AuxRewardAnnealCallback aborted after {self.ipc_failure_count} IPC failures"
                    ) from exc

    def _on_training_start(self) -> None:
        self._start_timesteps = int(self.num_timesteps)
        self._last_update_step = int(self.num_timesteps)
        self._apply_scale(self.start_scale)

    def _on_step(self) -> bool:
        if abs(self.end_scale - self.start_scale) < 1e-6:
            return True
        if (int(self.num_timesteps) - self._last_update_step) >= self.update_every_steps:
            self._last_update_step = int(self.num_timesteps)
            self._apply_scale(self.compute_scale(int(self.num_timesteps) - self._start_timesteps))
        return True


def should_refresh_self_play_pool(
    candidate_avg_placement: Optional[float],
    best_avg_placement: float,
    regression_margin: float = 0.25,
) -> bool:
    """Gate self-play opponent pool refreshes to avoid overwriting with degraded policies."""
    if candidate_avg_placement is None:
        return False
    if not (best_avg_placement < float("inf")):
        return True
    return float(candidate_avg_placement) <= (float(best_avg_placement) + max(0.0, float(regression_margin)))


class AdaptiveCommanderCurriculumCallback(_SB3BaseCallback):
    """Up-weight bottom-quartile Commanders during training rollouts while keeping evaluation strictly uniform."""

    def __init__(
        self,
        commander_ids: Sequence[str],
        update_every_episodes: int = 60,
        max_weight: float = 2.0,
        window_size: int = 20,
        stat_mode: str = "window",
        ema_alpha: float = 0.2,
        min_episodes_per_cmd: int = 1,
        max_ipc_failures: int = 3,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        mode = str(stat_mode).strip().lower()
        if mode not in ("window", "ema"):
            raise ValueError(f"Invalid curriculum stat_mode={stat_mode!r}; expected 'window' or 'ema'.")
        self.commander_ids = [str(c) for c in commander_ids]
        self.stat_mode = mode
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.min_episodes_per_cmd = max(1, int(min_episodes_per_cmd))
        self.update_every_episodes = max(1, int(update_every_episodes))
        self.max_weight = max(1.0, float(max_weight))
        self.window_size = max(1, int(window_size))
        self.max_ipc_failures = max(1, int(max_ipc_failures))
        self.ipc_failure_count = 0
        self.placement_windows: Dict[str, deque] = {cid: deque(maxlen=self.window_size) for cid in self.commander_ids}
        self.placement_ema: Dict[str, float] = {}
        self.episode_counts: Dict[str, int] = {cid: 0 for cid in self.commander_ids}
        self.total_episodes = 0
        self._last_update_episodes = 0
        self.update_count = 0
        self.last_weights: Dict[str, float] = {cid: 1.0 for cid in self.commander_ids}

    @classmethod
    def from_config(cls, commander_ids: Sequence[str], config: MCGGConfig, verbose: int = 1) -> "AdaptiveCommanderCurriculumCallback":
        cur_cfg = config.raw.get("training", {}).get("curriculum", {})
        return cls(
            commander_ids=commander_ids,
            update_every_episodes=int(cur_cfg.get("update_every_episodes", 60)),
            max_weight=float(cur_cfg.get("max_weight", 2.0)),
            window_size=int(cur_cfg.get("window_size", 20)),
            stat_mode=str(cur_cfg.get("stat_mode", "window")),
            ema_alpha=float(cur_cfg.get("ema_alpha", 0.2)),
            min_episodes_per_cmd=int(cur_cfg.get("min_episodes_per_cmd", 1)),
            max_ipc_failures=int(config.raw.get("training", {}).get("callback_ipc_max_failures", 3)),
            verbose=verbose,
        )

    def record_episode(self, commander_id: str, placement: int) -> None:
        if commander_id not in self.placement_windows:
            return
        pl = float(max(1, min(8, int(placement))))
        self.placement_windows[commander_id].append(pl)
        if commander_id not in self.placement_ema:
            self.placement_ema[commander_id] = pl
        else:
            self.placement_ema[commander_id] = self.ema_alpha * pl + (1.0 - self.ema_alpha) * self.placement_ema[commander_id]
        self.episode_counts[commander_id] += 1
        self.total_episodes += 1

    def compute_weights(self) -> Dict[str, float]:
        observed = []
        for cid in self.commander_ids:
            if self.episode_counts.get(cid, 0) < self.min_episodes_per_cmd:
                continue
            if self.stat_mode == "ema":
                if cid in self.placement_ema:
                    observed.append((cid, float(self.placement_ema[cid])))
            else:
                win = self.placement_windows.get(cid, ())
                if len(win) > 0:
                    observed.append((cid, sum(win) / len(win)))
        if len(observed) < 4:
            return {cid: 1.0 for cid in self.commander_ids}
        observed.sort(key=lambda pair: pair[1], reverse=True)
        bottom_q = max(1, len(observed) // 4)
        worst_set = {cid for cid, _ in observed[:bottom_q]}
        weights = {cid: (self.max_weight if cid in worst_set else 1.0) for cid in self.commander_ids}
        self.last_weights = weights
        return weights

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", []) if isinstance(self.locals, dict) else []
        dones = self.locals.get("dones", []) if isinstance(self.locals, dict) else []
        for idx, info in enumerate(infos):
            is_done = bool(dones[idx]) if idx < len(dones) else False
            if is_done and isinstance(info, dict):
                cid = str(info.get("commander_id", ""))
                pl = int(info.get("placement", 0))
                if cid and pl > 0:
                    self.record_episode(cid, pl)
        if (self.total_episodes - self._last_update_episodes) >= self.update_every_episodes:
            self._last_update_episodes = self.total_episodes
            self.update_count += 1
            weights = self.compute_weights()
            _env = _get_callback_training_env(self)
            if _env is not None and hasattr(_env, "env_method"):
                try:
                    _env.env_method("set_commander_sampling_weights", weights)
                    self.ipc_failure_count = 0
                except Exception as exc:
                    self.ipc_failure_count += 1
                    print(
                        f"[AdaptiveCommanderCurriculumCallback] env_method('set_commander_sampling_weights') failed "
                        f"({self.ipc_failure_count}/{self.max_ipc_failures}): {exc}"
                    )
                    if self.ipc_failure_count >= self.max_ipc_failures:
                        raise RuntimeError(
                            f"AdaptiveCommanderCurriculumCallback aborted after {self.ipc_failure_count} IPC failures"
                        ) from exc
        return True


__all__ = [
    "ActorFreezeWarmupCallback",
    "AuxRewardAnnealCallback",
    "AdaptiveCommanderCurriculumCallback",
    "should_refresh_self_play_pool",
]
