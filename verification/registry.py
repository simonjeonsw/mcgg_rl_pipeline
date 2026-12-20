"""Generic, parameterized, 2-lane hybrid (parallel + serial) verification suite registry & runner.

Reusable across any Python project:
- Register suites via `@register_suite(name=..., domain=..., tier=..., parallel_safe=...)`.
- Filter by `profile` ("fast_gate" | "full"), `domains`, or explicit `suites`.
- Lane 1 runs `parallel_safe=True` suites across `ProcessPoolExecutor(max_workers=workers)`
  using top-level module+function dispatch (100% picklable on Linux fork/spawn and Windows spawn).
- Lane 2 runs `parallel_safe=False` suites (e.g., Torch/SB3/ONNX or suites that manage their own
  internal worker fan-out) sequentially in the main process to avoid OOM, OpenMP contention,
  or nested process pools.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import inspect
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SuiteSpec:
    """Metadata descriptor for a single registered verification suite."""

    name: str
    domain: str
    tier: str  # "fast_gate" | "stress"
    parallel_safe: bool
    module_name: str
    func_name: str
    fn: Callable[..., Dict[str, Any]]
    description: str = ""


def resolve_worker_count(workers: Any = "auto", max_auto: int = 4) -> int:
    """Resolve worker count from int or 'auto' (capped to avoid Colab RAM spikes)."""
    if workers is None or str(workers).strip().lower() == "auto":
        return max(1, min(int(max_auto), int(os.cpu_count() or 1)))
    val = int(workers)
    return max(1, val)


def _invoke_suite_fn(fn: Callable[..., Dict[str, Any]], project_root: Path, options: Dict[str, Any]) -> Dict[str, Any]:
    """Call `fn(project_root)` or `fn(project_root, options)` depending on its parameter count."""
    sig = inspect.signature(fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) >= 2:
        return fn(project_root, options)
    return fn(project_root)


def _worker_execute_suite(
    module_name: str,
    func_name: str,
    project_root_str: str,
    options: Dict[str, Any],
) -> Tuple[Dict[str, Any], float]:
    """Top-level picklable worker entrypoint for ProcessPoolExecutor (Windows spawn & Linux safe)."""
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_k, "1")
    root = Path(project_root_str).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module(module_name)
    fn = getattr(mod, func_name)
    t0 = time.perf_counter()
    res = _invoke_suite_fn(fn, root, options)
    elapsed = round(time.perf_counter() - t0, 4)
    return res, elapsed


class SuiteRegistry:
    """Parameterized registry and 2-lane executor for verification suites."""

    def __init__(self) -> None:
        self._specs: Dict[str, SuiteSpec] = {}
        self._order: List[str] = []

    def register(
        self,
        *,
        name: str,
        domain: str,
        tier: str = "fast_gate",
        parallel_safe: bool = True,
        description: str = "",
    ) -> Callable[[Callable[..., Dict[str, Any]]], Callable[..., Dict[str, Any]]]:
        if tier not in ("fast_gate", "stress"):
            raise ValueError(f"Unsupported suite tier: {tier!r}")

        def _decorator(fn: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
            doc_line = description or ((fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else "")
            spec = SuiteSpec(
                name=name,
                domain=domain,
                tier=tier,
                parallel_safe=bool(parallel_safe),
                module_name=fn.__module__,
                func_name=fn.__name__,
                fn=fn,
                description=doc_line,
            )
            if name not in self._specs:
                self._order.append(name)
            self._specs[name] = spec
            return fn

        return _decorator

    def list_specs(self) -> List[SuiteSpec]:
        return [self._specs[k] for k in self._order]

    def select(
        self,
        *,
        profile: str = "fast_gate",
        domains: Optional[Sequence[str]] = None,
        suites: Optional[Sequence[str]] = None,
    ) -> List[SuiteSpec]:
        """Select suites by profile, domains, and/or explicit suite names while preserving registration order."""
        profile_l = str(profile or "fast_gate").strip().lower()
        if profile_l not in ("fast_gate", "full"):
            raise ValueError(f"Unsupported profile {profile!r}; expected 'fast_gate' or 'full'")

        selected = self.list_specs()

        if suites:
            wanted = {s.strip() for s in suites if s.strip()}
            unknown = sorted(wanted - set(self._specs.keys()))
            if unknown:
                raise ValueError(f"Unknown suite name(s): {unknown}")
            selected = [sp for sp in selected if sp.name in wanted]
        else:
            if profile_l == "fast_gate":
                selected = [sp for sp in selected if sp.tier == "fast_gate"]
            if domains:
                dom_set = {d.strip().lower() for d in domains if d.strip()}
                known_doms = {sp.domain.lower() for sp in self.list_specs()}
                unknown_doms = sorted(dom_set - known_doms)
                if unknown_doms:
                    raise ValueError(f"Unknown domain(s): {unknown_doms}; available: {sorted(known_doms)}")
                selected = [sp for sp in selected if sp.domain.lower() in dom_set]

        return selected

    def run(
        self,
        project_root: Path,
        *,
        profile: str = "fast_gate",
        domains: Optional[Sequence[str]] = None,
        suites: Optional[Sequence[str]] = None,
        workers: Any = "auto",
        options: Optional[Dict[str, Any]] = None,
        pre_parallel_hook: Optional[Callable[[Path], None]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, float], int]:
        """Execute selected suites using 2-lane hybrid scheduling (parallel pool + serial main)."""
        specs = self.select(profile=profile, domains=domains, suites=suites)
        eff_workers = resolve_worker_count(workers)
        run_opts = dict(options or {})
        run_opts.setdefault("workers", eff_workers)
        run_opts.setdefault("profile", str(profile or "fast_gate").strip().lower())

        parallel_specs = [sp for sp in specs if sp.parallel_safe]
        serial_specs = [sp for sp in specs if not sp.parallel_safe]

        results_map: Dict[str, Dict[str, Any]] = {}
        timings_map: Dict[str, float] = {}

        # Lane 1: parallel_safe suites
        use_pool = eff_workers > 1 and len(parallel_specs) > 1
        if use_pool and pre_parallel_hook is not None:
            pre_parallel_hook(project_root)

        if use_pool:
            max_w = min(eff_workers, len(parallel_specs))
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
                fut_to_spec = {
                    pool.submit(
                        _worker_execute_suite,
                        sp.module_name,
                        sp.func_name,
                        str(project_root.resolve()),
                        run_opts,
                    ): sp
                    for sp in parallel_specs
                }
                for fut in concurrent.futures.as_completed(fut_to_spec):
                    sp = fut_to_spec[fut]
                    try:
                        res, elapsed = fut.result()
                    except Exception as exc:
                        tb = traceback.format_exc()
                        raise RuntimeError(
                            f"[verify] Suite '{sp.name}' (domain={sp.domain}) failed in worker:\n{tb}"
                        ) from exc
                    results_map[sp.name] = res
                    timings_map[sp.name] = elapsed
        else:
            for sp in parallel_specs:
                t0 = time.perf_counter()
                results_map[sp.name] = _invoke_suite_fn(sp.fn, project_root, run_opts)
                timings_map[sp.name] = round(time.perf_counter() - t0, 4)

        # Lane 2: serial / Torch / ONNX / internally-sharded suites in main process
        for sp in serial_specs:
            t0 = time.perf_counter()
            results_map[sp.name] = _invoke_suite_fn(sp.fn, project_root, run_opts)
            timings_map[sp.name] = round(time.perf_counter() - t0, 4)

        # Assemble deterministic registration-ordered report & timings
        ordered_report: Dict[str, Any] = {"project_root": str(project_root)}
        ordered_timings: Dict[str, float] = {}
        for sp in specs:
            ordered_report[sp.name] = results_map[sp.name]
            ordered_timings[sp.name] = timings_map[sp.name]

        return ordered_report, ordered_timings, eff_workers


DEFAULT_REGISTRY = SuiteRegistry()


def register_suite(
    *,
    name: str,
    domain: str,
    tier: str = "fast_gate",
    parallel_safe: bool = True,
    description: str = "",
) -> Callable[[Callable[..., Dict[str, Any]]], Callable[..., Dict[str, Any]]]:
    """Register a verification suite on the default global registry."""
    return DEFAULT_REGISTRY.register(
        name=name,
        domain=domain,
        tier=tier,
        parallel_safe=parallel_safe,
        description=description,
    )
