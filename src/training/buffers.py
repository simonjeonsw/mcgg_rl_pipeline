"""Top-level, picklable rollout buffers for MaskablePPO (v3.1.0)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


def resolve_round_ended_flags(
    infos: Optional[Any] = None,
    n_envs: int = 1,
    round_ended: Optional[Any] = None,
) -> Any:
    """Normalize round_ended flags from explicit bool array or SB3 infos list."""
    if round_ended is not None:
        arr = np.asarray(round_ended, dtype=bool).reshape(-1)
        if arr.size == n_envs:
            return arr
        out = np.zeros((n_envs,), dtype=bool)
        take = min(n_envs, int(arr.size))
        out[:take] = arr[:take]
        return out
    out = np.zeros((n_envs,), dtype=bool)
    if infos is not None:
        for i, info in enumerate(infos):
            if i >= n_envs:
                break
            if isinstance(info, dict):
                out[i] = bool(info.get("round_ended", False))
    return out


def compute_round_aware_gae(
    rewards: Any,
    values: Any,
    episode_starts: Any,
    step_gammas: Any,
    last_values: Any,
    dones: Any,
    gae_lambda: float = 0.95,
) -> Tuple[Any, Any]:
    """Pure-NumPy GAE(lambda) using per-step discount factors (round_gamma on round_ended, prep_gamma intra-round)."""
    rew = np.asarray(rewards, dtype=np.float32)
    val = np.asarray(values, dtype=np.float32)
    ep_starts = np.asarray(episode_starts, dtype=np.float32)
    gammas = np.asarray(step_gammas, dtype=np.float32)
    last_val_np = np.asarray(last_values, dtype=np.float32).reshape(-1)
    dones_np = np.asarray(dones, dtype=np.float32).reshape(-1)

    buffer_size = int(rew.shape[0])
    adv = np.zeros_like(rew, dtype=np.float32)
    last_gae_lam = np.zeros(rew.shape[1:], dtype=np.float32)
    lam = float(gae_lambda)
    for step in reversed(range(buffer_size)):
        if step == buffer_size - 1:
            next_non_terminal = 1.0 - dones_np
            next_values = last_val_np
        else:
            next_non_terminal = 1.0 - ep_starts[step + 1]
            next_values = val[step + 1]
        g = gammas[step]
        delta = rew[step] + g * next_values * next_non_terminal - val[step]
        last_gae_lam = delta + g * lam * next_non_terminal * last_gae_lam
        adv[step] = last_gae_lam
    returns = adv + val
    return adv, returns


try:
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer as _BaseMaskableRolloutBuffer  # type: ignore

    HAS_SB3_MASKABLE_BUFFER = True
except ImportError:
    HAS_SB3_MASKABLE_BUFFER = False

    class _BaseMaskableRolloutBuffer:  # type: ignore
        """Minimal torch-free base class allowing pure unit verification without sb3_contrib."""

        def __init__(
            self,
            buffer_size: int,
            observation_space: Any = None,
            action_space: Any = None,
            device: Any = "cpu",
            gae_lambda: float = 0.96,
            gamma: float = 0.996,
            n_envs: int = 1,
        ) -> None:
            self.buffer_size = int(buffer_size)
            self.observation_space = observation_space
            self.action_space = action_space
            self.device = device
            self.gae_lambda = float(gae_lambda)
            self.gamma = float(gamma)
            self.n_envs = int(n_envs)
            self.pos = 0
            self.full = False
            self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        def reset(self) -> None:
            self.pos = 0
            self.full = False
            self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
            self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        def add(
            self,
            obs: Any = None,
            action: Any = None,
            reward: Any = 0.0,
            episode_start: Any = 0.0,
            value: Any = 0.0,
            log_prob: Any = 0.0,
            action_masks: Any = None,
        ) -> None:
            self.rewards[self.pos] = np.asarray(reward, dtype=np.float32).reshape(self.n_envs)
            self.values[self.pos] = np.asarray(value, dtype=np.float32).reshape(self.n_envs)
            self.episode_starts[self.pos] = np.asarray(episode_start, dtype=np.float32).reshape(self.n_envs)
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True


class RoundAwareMaskableRolloutBuffer(_BaseMaskableRolloutBuffer):
    """Picklable MaskableRolloutBuffer applying `prep_gamma` intra-round and `round_gamma` at round boundaries."""

    def __init__(
        self,
        *args: Any,
        round_gamma: float = 0.96,
        prep_gamma: float = 1.0,
        **kwargs: Any,
    ) -> None:
        self.round_gamma = float(round_gamma)
        self.prep_gamma = float(prep_gamma)
        super().__init__(*args, **kwargs)
        self.step_gammas = np.full((self.buffer_size, self.n_envs), self.prep_gamma, dtype=np.float32)
        self._pending_round_ended: Optional[np.ndarray] = None
        self._last_added_idx: Optional[int] = None

    def reset(self) -> None:
        super().reset()
        self.step_gammas = np.full((self.buffer_size, self.n_envs), self.prep_gamma, dtype=np.float32)
        self._pending_round_ended = None
        self._last_added_idx = None

    def set_pending_round_ended_from_infos(self, infos: Any) -> None:
        self._pending_round_ended = resolve_round_ended_flags(infos=infos, n_envs=int(self.n_envs))

    def set_pending_round_ended(self, round_ended: Any) -> None:
        self._pending_round_ended = resolve_round_ended_flags(n_envs=int(self.n_envs), round_ended=round_ended)

    def update_last_step_gammas_from_infos(self, infos: Any) -> bool:
        """Retroactively update `step_gammas` for the most recently added transition (post-`add()` helper; note SB3 `collect_rollouts()` invokes `callback.on_step()` BEFORE `rollout_buffer.add()`, so callbacks MUST use `set_pending_round_ended_from_infos()`)."""
        if self._last_added_idx is None:
            return False
        idx = int(self._last_added_idx)
        if not (0 <= idx < self.buffer_size):
            return False
        flags = resolve_round_ended_flags(infos=infos, n_envs=int(self.n_envs))
        self.step_gammas[idx] = np.where(flags, self.round_gamma, self.prep_gamma).astype(np.float32)
        return True

    def add(
        self,
        *args: Any,
        round_ended: Optional[Any] = None,
        infos: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        idx = int(self.pos)
        super().add(*args, **kwargs)
        self._last_added_idx = idx
        flags: Optional[np.ndarray] = None
        if round_ended is not None:
            flags = resolve_round_ended_flags(n_envs=int(self.n_envs), round_ended=round_ended)
        elif infos is not None:
            flags = resolve_round_ended_flags(infos=infos, n_envs=int(self.n_envs))
        elif self._pending_round_ended is not None:
            flags = self._pending_round_ended
            self._pending_round_ended = None
        if flags is not None:
            self.step_gammas[idx] = np.where(flags, self.round_gamma, self.prep_gamma).astype(np.float32)
        else:
            self.step_gammas[idx] = np.float32(self.prep_gamma)

    def compute_returns_and_advantage(self, last_values: Any, dones: Any) -> None:
        if hasattr(last_values, "clone"):
            last_values_np = last_values.clone().cpu().numpy().flatten()
        else:
            last_values_np = np.asarray(last_values, dtype=np.float32).flatten()
        adv, ret = compute_round_aware_gae(
            rewards=self.rewards,
            values=self.values,
            episode_starts=self.episode_starts,
            step_gammas=self.step_gammas,
            last_values=last_values_np,
            dones=dones,
            gae_lambda=float(self.gae_lambda),
        )
        self.advantages = adv
        self.returns = ret


__all__ = [
    "HAS_SB3_MASKABLE_BUFFER",
    "RoundAwareMaskableRolloutBuffer",
    "resolve_round_ended_flags",
    "compute_round_aware_gae",
]
