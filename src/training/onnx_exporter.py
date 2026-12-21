"""ONNX opset-17 export & single-branch feature extraction helpers.

Supports both standard MLP policies (`SlotSharedMCGGExtractor` and
`EntityTransformerExtractor` with `use_pointer_head=False`) AND
pointer-head policies (`EntityPointerMaskablePolicy` with
`pointer_actor_head`), exporting to the exact same ONNX contract:
  input:  "obs"           float32[batch, obs_dim]   (1759 for canonical v3.0.0)
  output: "action_logits" float32[batch, action_n]  (65 for canonical v3.0.0)
  opset:  17
"""

from __future__ import annotations

import copy
import inspect
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _extract_branch_features(policy: Any, obs_t: Any, branch: str = "pi") -> Any:
    """Extract features for a single policy branch ('pi' or 'vf') without tuple-return or UserWarning.

    In SB3 / `sb3-contrib`, `ActorCriticPolicy.extract_features(obs, features_extractor)` returns a
    `(pi_features, vf_features)` tuple and emits a `UserWarning` whenever `share_features_extractor=False`.
    Dispatching through `BaseModel.extract_features(policy, obs_t, extractor)` runs ONLY the requested
    branch's extractor, always returns a single Tensor for both shared and decoupled policies, and emits
    zero warnings. Falls back cleanly to `extractor(obs_t)` when `policy` is a lightweight mock or SB3 is absent.
    """
    if branch not in ("pi", "vf"):
        raise ValueError(f"Unsupported policy branch '{branch}'; expected 'pi' or 'vf'.")
    extractor = policy.pi_features_extractor if branch == "pi" else policy.vf_features_extractor
    try:
        from stable_baselines3.common.policies import BaseModel  # type: ignore

        if isinstance(policy, BaseModel):
            return BaseModel.extract_features(policy, obs_t, extractor)
    except ImportError:
        pass
    return extractor(obs_t)


def _policy_uses_pointer_head(policy: Any) -> bool:
    """Return True if `policy` exposes an active `pointer_actor_head`."""
    return bool(getattr(policy, "use_pointer_head", False)) and hasattr(policy, "pointer_actor_head")



def get_actor_modules(policy: Any) -> list[Any]:
    """Return all active actor nn.Modules for both standard MLP and pointer-head policies."""
    if policy is None:
        return []
    if _policy_uses_pointer_head(policy):
        raw_mods = (
            getattr(policy, "pi_features_extractor", None),
            getattr(policy, "pointer_actor_head", None),
        )
    else:
        raw_mods = (
            getattr(policy, "pi_features_extractor", None),
            getattr(getattr(policy, "mlp_extractor", None), "policy_net", None),
            getattr(policy, "action_net", None),
        )
    return [m for m in raw_mods if m is not None]


def get_critic_modules(policy: Any, include_vf_extractor: bool = True) -> list[Any]:
    """Return all active critic nn.Modules for both standard MLP and pointer-head policies."""
    if policy is None:
        return []
    mods: list[Any] = []
    if include_vf_extractor:
        vf_ext = getattr(policy, "vf_features_extractor", None)
        if vf_ext is not None:
            mods.append(vf_ext)
    if _policy_uses_pointer_head(policy) and hasattr(policy, "pointer_critic_head"):
        mods.append(policy.pointer_critic_head)
    else:
        v_net_mlp = getattr(getattr(policy, "mlp_extractor", None), "value_net", None)
        v_net = getattr(policy, "value_net", None)
        if v_net_mlp is not None:
            mods.append(v_net_mlp)
        if v_net is not None:
            mods.append(v_net)
    return mods


def forward_actor_logits(policy: Any, obs_t: Any) -> Any:
    """Compute raw `(batch, action_n)` actor logits for both standard MLP and pointer-head policies."""
    if _policy_uses_pointer_head(policy):
        pi_ext = policy.pi_features_extractor
        if hasattr(pi_ext, "forward_tokens_with_mask"):
            h_shop, h_bench, h_board, h_card, h_global, _ = pi_ext.forward_tokens_with_mask(obs_t)
        else:
            h_shop, h_bench, h_board, h_card, h_global = pi_ext.forward_tokens(obs_t)
        return policy.pointer_actor_head(h_shop, h_bench, h_board, h_card, h_global)
    feats = _extract_branch_features(policy, obs_t, branch="pi")
    latent_pi = policy.mlp_extractor.forward_actor(feats)
    return policy.action_net(latent_pi)


def forward_critic_values(policy: Any, obs_t: Any, detach_extractor: bool = False) -> Any:
    """Compute 1D `(batch,)` value estimates for both standard MLP and pointer-head policies."""
    if _policy_uses_pointer_head(policy) and hasattr(policy, "pointer_critic_head"):
        vf_ext = policy.vf_features_extractor
        if detach_extractor:
            import torch  # type: ignore

            with torch.no_grad():
                if hasattr(vf_ext, "forward_tokens_with_mask"):
                    h_shop, h_bench, h_board, h_card, h_global, pad_mask = vf_ext.forward_tokens_with_mask(obs_t)
                else:
                    h_shop, h_bench, h_board, h_card, h_global = vf_ext.forward_tokens(obs_t)
                    pad_mask = getattr(vf_ext, "_last_pad_mask", None)
        else:
            if hasattr(vf_ext, "forward_tokens_with_mask"):
                h_shop, h_bench, h_board, h_card, h_global, pad_mask = vf_ext.forward_tokens_with_mask(obs_t)
            else:
                h_shop, h_bench, h_board, h_card, h_global = vf_ext.forward_tokens(obs_t)
                pad_mask = getattr(vf_ext, "_last_pad_mask", None)
        return policy.pointer_critic_head(
            h_shop, h_bench, h_board, h_card, h_global, pad_mask=pad_mask
        ).squeeze(-1)

    if detach_extractor:
        import torch  # type: ignore

        with torch.no_grad():
            vf_feat = _extract_branch_features(policy, obs_t, branch="vf")
    else:
        vf_feat = _extract_branch_features(policy, obs_t, branch="vf")
    lat_vf = policy.mlp_extractor.forward_critic(vf_feat)
    return policy.value_net(lat_vf).squeeze(-1)

def _export_policy_to_onnx(
    model: Any,
    obs_dim: int,
    onnx_path: Path,
    metadata_props: Optional[Dict[str, str]] = None,
    export_mode: str = "auto",
    opset_version: int = 17,
) -> Optional[str]:
    """Export trained MaskablePPO actor logits network to ONNX atomically (opset 17).

    Automatically supports:
      1) Standard actor path (`slot_shared` and `entity_transformer` with `use_pointer_head=False`):
         `obs -> pi_features_extractor -> mlp_extractor.policy_net -> action_net -> action_logits`
      2) Pointer actor path (`entity_transformer` with `use_pointer_head=True`):
         `obs -> pi_features_extractor.forward_tokens -> pointer_actor_head -> action_logits`

    Deep-copies ONLY the pure actor `nn.Module` submodules on CPU inside `torch.no_grad()` so:
      1) mid-training callbacks never move a live CUDA policy off GPU,
      2) post-`learn()` non-leaf autograd tensors retained on `model.policy.action_dist.distribution`
         are never deep-copied,
      3) temp file + `os.replace` guarantees SubprocVecEnv workers never read a partial ONNX file,
      4) optional `metadata_props` (e.g. `project_version`, `git_commit`, `architecture`) are embedded.
    """
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
    except ImportError:
        return None

    class OnnxableActor(nn.Module):
        def __init__(self, feat_ext: nn.Module, pi_net: nn.Module, act_net: nn.Module) -> None:
            super().__init__()
            self.feat_ext = feat_ext
            self.pi_net = pi_net
            self.act_net = act_net

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            features = self.feat_ext(obs)
            latent_pi = self.pi_net(features)
            return self.act_net(latent_pi)

    class OnnxablePointerActor(nn.Module):
        def __init__(self, feat_ext: nn.Module, ptr_head: nn.Module) -> None:
            super().__init__()
            self.feat_ext = feat_ext
            self.ptr_head = ptr_head

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            if hasattr(self.feat_ext, "forward_tokens_with_mask"):
                h_shop, h_bench, h_board, h_card, h_global = self.feat_ext.forward_tokens_with_mask(obs)[:5]
            else:
                h_shop, h_bench, h_board, h_card, h_global = self.feat_ext.forward_tokens(obs)
            return self.ptr_head(h_shop, h_bench, h_board, h_card, h_global)

    with torch.no_grad():
        feat_ext = copy.deepcopy(model.policy.pi_features_extractor).eval().cpu()
        if _policy_uses_pointer_head(model.policy):
            ptr_head = copy.deepcopy(model.policy.pointer_actor_head).eval().cpu()
            actor: nn.Module = OnnxablePointerActor(feat_ext, ptr_head).eval()
        else:
            pi_net = copy.deepcopy(model.policy.mlp_extractor.policy_net).eval().cpu()
            act_net = copy.deepcopy(model.policy.action_net).eval().cpu()
            actor = OnnxableActor(feat_ext, pi_net, act_net).eval()

        import warnings

        mode_l = str(export_mode or "auto").strip().lower()
        if mode_l not in ("auto", "dynamo", "legacy"):
            raise ValueError(f"Unsupported onnx export_mode={export_mode!r}; expected 'auto', 'dynamo', or 'legacy'.")
        target_opset = max(17, int(opset_version))
        dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
        export_sig_params = inspect.signature(torch.onnx.export).parameters
        has_dynamo = "dynamo" in export_sig_params

        def _verify_ort_parity(candidate_path: Path) -> bool:
            try:
                import numpy as np  # type: ignore
                import onnxruntime as ort  # type: ignore

                sess = ort.InferenceSession(str(candidate_path), providers=["CPUExecutionProvider"])
                in_names = [i.name for i in sess.get_inputs()]
                out_names = [o.name for o in sess.get_outputs()]
                if in_names != ["obs"] or out_names != ["action_logits"]:
                    return False
                for batch_n in (1, 4):
                    test_x = torch.randn((batch_n, obs_dim), dtype=torch.float32)
                    ref_y = actor(test_x).cpu().numpy()
                    ort_y = sess.run(["action_logits"], {"obs": test_x.numpy()})[0]
                    if ort_y.shape != ref_y.shape:
                        return False
                    if not np.isfinite(ort_y).all():
                        return False
                    if float(np.max(np.abs(ort_y - ref_y))) > 1e-4:
                        return False
                return True
            except ImportError:
                return True
            except Exception as ver_exc:
                logger.debug("ONNX parity check failed for %s: %s", candidate_path, ver_exc)
                return False

        def _try_dynamo_export(out_file: Path) -> bool:
            if not has_dynamo:
                return False
            try:
                import onnxscript  # noqa: F401  # type: ignore
            except ImportError:
                return False
            try:
                dyn_kwargs: Dict[str, Any] = {
                    "opset_version": target_opset,
                    "input_names": ["obs"],
                    "output_names": ["action_logits"],
                    "dynamo": True,
                }
                if "dynamic_shapes" in export_sig_params and hasattr(torch, "export") and hasattr(torch.export, "Dim"):
                    dyn_kwargs["dynamic_shapes"] = {"obs": {0: torch.export.Dim("batch", min=1)}}
                else:
                    dyn_kwargs["dynamic_axes"] = {"obs": {0: "batch"}, "action_logits": {0: "batch"}}
                if "verify" in export_sig_params:
                    dyn_kwargs["verify"] = False
                torch.onnx.export(actor, (dummy_obs,), str(out_file), **dyn_kwargs)
                return _verify_ort_parity(out_file)
            except Exception as dyn_exc:
                logger.debug("Dynamo ONNX export unavailable/incompatible (%s); falling back if auto.", dyn_exc)
                if out_file.exists():
                    out_file.unlink(missing_ok=True)
                return False

        def _run_legacy_export(out_file: Path) -> None:
            legacy_kwargs: Dict[str, Any] = {
                "opset_version": target_opset,
                "input_names": ["obs"],
                "output_names": ["action_logits"],
                "dynamic_axes": {"obs": {0: "batch"}, "action_logits": {0: "batch"}},
            }
            if has_dynamo:
                legacy_kwargs["dynamo"] = False
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*legacy TorchScript-based ONNX export.*",
                    category=DeprecationWarning,
                )
                warnings.filterwarnings(
                    "ignore",
                    message=r".*legacy TorchScript-based ONNX export.*",
                    category=UserWarning,
                )
                torch.onnx.export(actor, dummy_obs, str(out_file), **legacy_kwargs)

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = onnx_path.with_name(f"{onnx_path.name}.tmp.{os.getpid()}")
        export_backend = "legacy"
        try:
            if mode_l == "dynamo":
                if not _try_dynamo_export(tmp_path):
                    raise RuntimeError(
                        f"ONNX export_mode='dynamo' failed for {onnx_path} (ensure onnxscript is installed and opset/ORT parity passes)."
                    )
                export_backend = "dynamo"
            elif mode_l == "auto":
                if _try_dynamo_export(tmp_path):
                    export_backend = "dynamo"
                else:
                    _run_legacy_export(tmp_path)
                    export_backend = "legacy_fallback"
            else:
                _run_legacy_export(tmp_path)
                export_backend = "legacy"

            merged_meta: Dict[str, str] = {str(k): str(v) for k, v in (metadata_props or {}).items()}
            merged_meta["onnx_export_backend"] = export_backend
            if merged_meta:
                try:
                    import onnx  # type: ignore

                    onnx_model = onnx.load(str(tmp_path))
                    existing = {p.key: p for p in onnx_model.metadata_props}
                    for mk, mv in merged_meta.items():
                        k_s, v_s = str(mk), str(mv)
                        if k_s in existing:
                            existing[k_s].value = v_s
                        else:
                            entry = onnx_model.metadata_props.add()
                            entry.key = k_s
                            entry.value = v_s
                    onnx.save(onnx_model, str(tmp_path))
                except Exception as meta_exc:
                    logger.warning("Failed to embed ONNX metadata props for %s: %s", onnx_path, meta_exc)
            os.replace(str(tmp_path), str(onnx_path))
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    return str(onnx_path)


__all__ = [
    "_extract_branch_features",
    "_policy_uses_pointer_head",
    "get_actor_modules",
    "get_critic_modules",
    "forward_actor_logits",
    "forward_critic_values",
    "_export_policy_to_onnx",
]
