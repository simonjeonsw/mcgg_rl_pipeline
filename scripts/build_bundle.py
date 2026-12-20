"""Build a single deterministic text bundle of project source, config, DB, doc, and launcher files.

Strictly stdlib-only (Python 3.10-3.13 compatible, torch-free).

Usage examples:
    python3 scripts/build_bundle.py
    python3 scripts/build_bundle.py --project-root "." --output "MCGG_FULL_CODE_AND_DB_BUNDLE.txt"
    python3 scripts/build_bundle.py --dry-run
    python3 scripts/build_bundle.py --include-ext .py .json .md --max-file-bytes 1048576
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_INCLUDE_EXTS: Tuple[str, ...] = (
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".bat",
    ".sh",
    ".ps1",
    ".md",
    ".txt",
    ".csv",
    ".xml",
    ".ipynb",
)

DEFAULT_EXCLUDE_DIRS: Tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    "checkpoints",
    "checkpoints*",
    "debug_snapshots",
    "assets/visual_db",
)

DEFAULT_BINARY_EXTS: Tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".webp",
    ".ico",
    ".onnx",
    ".pt",
    ".pth",
    ".zip",
    ".tar",
    ".gz",
    ".pkl",
    ".npy",
    ".npz",
    ".bin",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
    ".pyo",
    ".pdf",
)

DEFAULT_OUTPUT_NAME = "MCGG_FULL_CODE_AND_DB_BUNDLE.txt"
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB


def _normalize_exts(exts: Sequence[str]) -> Tuple[str, ...]:
    normalized: List[str] = []
    for raw in exts:
        for part in raw.split(","):
            token = part.strip().lower()
            if not token:
                continue
            if not token.startswith("."):
                token = f".{token}"
            if token not in normalized:
                normalized.append(token)
    return tuple(normalized)


def _normalize_exclude_patterns(patterns: Sequence[str]) -> Tuple[str, ...]:
    normalized: List[str] = []
    for raw in patterns:
        for part in raw.split(","):
            token = part.strip().replace("\\", "/").strip("/")
            if token and token not in normalized:
                normalized.append(token)
    return tuple(normalized)


def _is_excluded_path(rel_posix: str, parts: Tuple[str, ...], exclude_patterns: Sequence[str]) -> bool:
    for pat in exclude_patterns:
        if "/" in pat:
            if rel_posix == pat or rel_posix.startswith(pat + "/") or fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            for part in parts[:-1]:  # directory components
                if part == pat or fnmatch.fnmatch(part, pat):
                    return True
    return False


def _detect_project_version(project_root: Path) -> str:
    cfg_path = project_root / "configs" / "mcgg_config.json"
    if not cfg_path.is_file():
        return "unknown"
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(data.get("project_version", "unknown"))
    except Exception:
        return "unknown"


def _is_probably_binary(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def collect_files(
    project_root: Path,
    output_path: Path,
    include_exts: Tuple[str, ...],
    exclude_patterns: Tuple[str, ...],
    max_file_bytes: int,
) -> Tuple[List[Tuple[str, Path, int]], Dict[str, int]]:
    """Return deterministically sorted (rel_posix, abs_path, size_bytes) list and skip counters."""
    included: List[Tuple[str, Path, int]] = []
    skipped: Counter[str] = Counter()
    output_resolved = output_path.resolve()
    include_set = set(include_exts)
    binary_set = set(DEFAULT_BINARY_EXTS)

    for p in sorted(project_root.rglob("*"), key=lambda x: x.as_posix().lower()):
        if not p.is_file():
            continue
        try:
            if p.resolve() == output_resolved:
                skipped["output_bundle"] += 1
                continue
        except OSError:
            skipped["stat_error"] += 1
            continue

        rel = p.relative_to(project_root)
        rel_posix = rel.as_posix()
        parts = rel.parts

        if _is_excluded_path(rel_posix, parts, exclude_patterns):
            skipped["excluded_dir"] += 1
            continue

        ext = p.suffix.lower()
        if ext in binary_set:
            skipped["binary_ext"] += 1
            continue

        if ext not in include_set:
            skipped["non_matching_ext"] += 1
            continue

        try:
            size = p.stat().st_size
        except OSError:
            skipped["stat_error"] += 1
            continue

        if size > max_file_bytes:
            skipped["exceeds_max_bytes"] += 1
            continue

        if _is_probably_binary(p):
            skipped["binary_content"] += 1
            continue

        included.append((rel_posix, p, size))

    included.sort(key=lambda item: item[0])
    return included, dict(sorted(skipped.items()))


def build_header(
    project_root: Path,
    output_path: Path,
    included: Sequence[Tuple[str, Path, int]],
    skipped: Dict[str, int],
    max_file_bytes: int,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    version = _detect_project_version(project_root)
    total_bytes = sum(sz for _, _, sz in included)
    ext_counts: Counter[str] = Counter(Path(rel).suffix.lower() or "<no_ext>" for rel, _, _ in included)
    ext_summary = ", ".join(f"{ext}:{cnt}" for ext, cnt in sorted(ext_counts.items()))
    total_skipped = sum(skipped.values())
    skip_summary = ", ".join(f"{k}:{v}" for k, v in sorted(skipped.items())) if skipped else "none"

    lines = [
        "=" * 80,
        f"MCGG RL PIPELINE v{version} FULL CODE & DB BUNDLE",
        f"Generated UTC: {now_utc}",
        f"Project Root: {project_root.name}",
        f"Output File: {output_path.name}",
        f"Files Included: {len(included)} | Total Source Bytes: {total_bytes:,} | Max File Bytes: {max_file_bytes:,}",
        f"Per-Extension Counts: {ext_summary}",
        f"Files Skipped: {total_skipped} ({skip_summary})",
        "-" * 80,
        "Manifest:",
    ]
    for rel, _, sz in included:
        lines.append(f"  - {rel} ({sz:,} bytes)")
    lines.append("=" * 80)
    lines.append("")
    return "\n".join(lines) + "\n"


def build_bundle(
    project_root: Path,
    output_path: Path,
    include_exts: Tuple[str, ...],
    exclude_patterns: Tuple[str, ...],
    max_file_bytes: int,
    dry_run: bool = False,
) -> Dict[str, object]:
    included, skipped = collect_files(
        project_root=project_root,
        output_path=output_path,
        include_exts=include_exts,
        exclude_patterns=exclude_patterns,
        max_file_bytes=max_file_bytes,
    )
    total_source_bytes = sum(sz for _, _, sz in included)
    ext_counts = dict(sorted(Counter(Path(rel).suffix.lower() or "<no_ext>" for rel, _, _ in included).items()))

    if dry_run:
        return {
            "dry_run": True,
            "project_root": str(project_root),
            "output_path": str(output_path),
            "files_included": len(included),
            "total_source_bytes": total_source_bytes,
            "per_extension_counts": ext_counts,
            "skipped": skipped,
            "manifest": [rel for rel, _, _ in included],
        }

    chunks: List[str] = [build_header(project_root, output_path, included, skipped, max_file_bytes)]
    for rel, p, _ in included:
        content = p.read_text(encoding="utf-8", errors="replace")
        chunks.append(f"\n==================== FILE: {rel} ====================\n")
        chunks.append(content)
        if content and not content.endswith("\n"):
            chunks.append("\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(chunks), encoding="utf-8", newline="\n")
    bundle_bytes = output_path.stat().st_size

    return {
        "dry_run": False,
        "project_root": str(project_root),
        "output_path": str(output_path),
        "files_included": len(included),
        "total_source_bytes": total_source_bytes,
        "bundle_bytes": bundle_bytes,
        "per_extension_counts": ext_counts,
        "skipped": skipped,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a deterministic single-file code & DB bundle for the MCGG RL pipeline."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Project root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output bundle path (default: <project-root>/{DEFAULT_OUTPUT_NAME}).",
    )
    parser.add_argument(
        "--include-ext",
        nargs="+",
        default=list(DEFAULT_INCLUDE_EXTS),
        help="Extensions to include (space or comma separated, e.g. .py .json .md).",
    )
    parser.add_argument(
        "--exclude-dir",
        nargs="+",
        default=list(DEFAULT_EXCLUDE_DIRS),
        help="Directory names, glob patterns, or relative dir paths to exclude.",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Skip individual files larger than this byte limit (default: {DEFAULT_MAX_FILE_BYTES}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files and summary stats without writing the bundle file.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    if not project_root.is_dir():
        print(f"ERROR: project root does not exist: {project_root}", file=sys.stderr)
        return 1

    output_path = args.output
    if output_path is None:
        output_path = project_root / DEFAULT_OUTPUT_NAME
    elif not output_path.is_absolute():
        output_path = project_root / output_path

    include_exts = _normalize_exts(args.include_ext)
    exclude_patterns = _normalize_exclude_patterns(args.exclude_dir)
    summary = build_bundle(
        project_root=project_root,
        output_path=output_path,
        include_exts=include_exts,
        exclude_patterns=exclude_patterns,
        max_file_bytes=int(args.max_file_bytes),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
