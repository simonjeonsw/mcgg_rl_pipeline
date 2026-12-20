"""Build a deterministic, parameterized text bundle (single or split) of project files.

Strictly stdlib-only (Python 3.10-3.13 compatible, torch-free, project-agnostic).
100% compatible with `scripts/unpack_bundle.py --verify-bytes` across Windows (CRLF) and Linux/Colab (LF).

Usage examples:
    python3 scripts/build_bundle.py
    python3 scripts/build_bundle.py --profile ai_slim
    python3 scripts/build_bundle.py --profile code_only --output MCGG_CODE_ONLY_BUNDLE.txt
    python3 scripts/build_bundle.py --profile full --split-max-bytes 1200000
    python3 scripts/build_bundle.py --include-dir src verification --dry-run
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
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
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    "*.egg-info",
    "checkpoints",
    "checkpoints*",
    "debug_snapshots",
    "data",
    "assets",
    "assets/visual_db",
    "assets/card_visual_db",
    "logs",
    "runs",
)

DEFAULT_EXCLUDE_FILES: Tuple[str, ...] = (
    "*BUNDLE*.txt",
    "*bundle*.txt",
    "* ([0-9]).*",
    "* ([0-9][0-9]).*",
    "*.tmp",
    "*.bak",
    "*.orig",
    "*.swp",
    ".DS_Store",
    "Thumbs.db",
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
    ".7z",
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
    ".mp4",
    ".avi",
    ".mkv",
)

DEFAULT_OUTPUT_NAME = "MCGG_FULL_CODE_AND_DB_BUNDLE.txt"
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_VERSION_CONFIG_REL = "configs/mcgg_config.json"


@dataclass(frozen=True)
class BundleProfile:
    """Reusable profile definition controlling default includes, excludes, and output naming."""

    name: str
    description: str
    default_output_name: str
    include_exts: Tuple[str, ...]
    include_dirs: Optional[Tuple[str, ...]] = None  # None = entire project root
    include_root_files: bool = True
    extra_exclude_dirs: Tuple[str, ...] = ()
    extra_exclude_files: Tuple[str, ...] = ()
    strip_notebook_outputs: bool = False


BUILTIN_PROFILES: Dict[str, BundleProfile] = {
    "full": BundleProfile(
        name="full",
        description="Complete project code, configs, DBs, docs, scripts, verification, and notebooks.",
        default_output_name=DEFAULT_OUTPUT_NAME,
        include_exts=DEFAULT_INCLUDE_EXTS,
        include_dirs=None,
        include_root_files=True,
        extra_exclude_dirs=(),
        extra_exclude_files=(),
        strip_notebook_outputs=False,
    ),
    "ai_slim": BundleProfile(
        name="ai_slim",
        description="LLM/Agent-optimized bundle: skips duplicate CSV mirrors, legacy OCR logs, and notebook cell outputs.",
        default_output_name="MCGG_AI_SLIM_BUNDLE.txt",
        include_exts=(".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".bat", ".sh", ".md", ".txt", ".xml", ".ipynb"),
        include_dirs=None,
        include_root_files=True,
        extra_exclude_dirs=(),
        extra_exclude_files=(
            "db/*.csv",
            "configs/extracted_raw_summary.json",
            "configs/image_extracted_notes.md",
            "configs/rename_unit_stats.ps1",
            "scripts/Unpack Bundle.py",
        ),
        strip_notebook_outputs=True,
    ),
    "code_only": BundleProfile(
        name="code_only",
        description="Source code, verification, scripts, requirements, and notebook (no DB/docs/large configs).",
        default_output_name="MCGG_CODE_ONLY_BUNDLE.txt",
        include_exts=(".py", ".ipynb", ".txt", ".bat", ".sh"),
        include_dirs=("src", "verification", "scripts"),
        include_root_files=True,
        extra_exclude_dirs=(),
        extra_exclude_files=("scripts/Unpack Bundle.py",),
        strip_notebook_outputs=True,
    ),
    "src_only": BundleProfile(
        name="src_only",
        description="Core `src/` package + root bootstrap/requirements only.",
        default_output_name="MCGG_SRC_ONLY_BUNDLE.txt",
        include_exts=(".py", ".ipynb", ".txt"),
        include_dirs=("src",),
        include_root_files=True,
        extra_exclude_dirs=(),
        extra_exclude_files=(),
        strip_notebook_outputs=True,
    ),
    "verify_only": BundleProfile(
        name="verify_only",
        description="Modular `verification/` package + root bootstrap/requirements only.",
        default_output_name="MCGG_VERIFY_ONLY_BUNDLE.txt",
        include_exts=(".py", ".ipynb", ".txt"),
        include_dirs=("verification",),
        include_root_files=True,
        extra_exclude_dirs=(),
        extra_exclude_files=(),
        strip_notebook_outputs=True,
    ),
}


@dataclass(frozen=True)
class BundledFile:
    """Normalized in-memory representation of a file ready to be written into a bundle."""

    rel_posix: str
    abs_path: Path
    content: str
    norm_bytes: int
    disk_bytes: int
    sha256: str


def _normalize_exts(exts: Sequence[str]) -> Tuple[str, ...]:
    normalized: List[str] = []
    for raw in exts:
        for part in str(raw).split(","):
            token = part.strip().lower()
            if not token:
                continue
            if not token.startswith("."):
                token = f".{token}"
            if token not in normalized:
                normalized.append(token)
    return tuple(normalized)


def _normalize_patterns(patterns: Sequence[str]) -> Tuple[str, ...]:
    normalized: List[str] = []
    for raw in patterns:
        for part in str(raw).split(","):
            token = part.strip().replace("\\", "/").strip("/")
            if token and token not in normalized:
                normalized.append(token)
    return tuple(normalized)


def _is_excluded_dir(rel_dir_posix: str, dir_name: str, exclude_dir_patterns: Sequence[str]) -> bool:
    for pat in exclude_dir_patterns:
        if "/" in pat:
            if rel_dir_posix == pat or rel_dir_posix.startswith(pat + "/") or fnmatch.fnmatch(rel_dir_posix, pat):
                return True
        else:
            if dir_name == pat or fnmatch.fnmatch(dir_name, pat):
                return True
    return False


def _is_excluded_file(rel_posix: str, file_name: str, exclude_file_patterns: Sequence[str]) -> bool:
    for pat in exclude_file_patterns:
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            if fnmatch.fnmatch(file_name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
    return False


def _is_allowed_by_include_dirs(
    rel_posix: str,
    include_dirs: Optional[Tuple[str, ...]],
    include_root_files: bool,
) -> bool:
    if not include_dirs:
        return True
    if "/" not in rel_posix:
        return bool(include_root_files)
    for inc in include_dirs:
        if rel_posix == inc or rel_posix.startswith(inc + "/"):
            return True
    return False


def _detect_project_version(project_root: Path, version_config_rel: str = DEFAULT_VERSION_CONFIG_REL) -> str:
    cfg_path = project_root / version_config_rel
    if not cfg_path.is_file():
        return "unknown"
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(data.get("project_version", data.get("version", "unknown")))
    except Exception:
        return "unknown"


def _is_probably_binary(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _strip_ipynb_outputs(raw_text: str) -> str:
    """Strip cell outputs and execution counts from a Jupyter notebook JSON string."""
    try:
        nb = json.loads(raw_text)
        if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
            return raw_text
        for cell in nb["cells"]:
            if isinstance(cell, dict):
                if "outputs" in cell:
                    cell["outputs"] = []
                if "execution_count" in cell:
                    cell["execution_count"] = None
                meta = cell.get("metadata")
                if isinstance(meta, dict):
                    meta.pop("executionInfo", None)
                    meta.pop("outputId", None)
                    meta.pop("colab", None)
        return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    except Exception:
        return raw_text


def _read_normalized_text(path: Path, *, strip_notebook_outputs: bool = False) -> str:
    """Read file as UTF-8, strip leading UTF-8 BOM, normalize line endings to LF."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    text = raw.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_notebook_outputs and path.suffix.lower() == ".ipynb":
        text = _strip_ipynb_outputs(text)
    return text


def collect_files(
    project_root: Path,
    output_path: Path,
    include_exts: Tuple[str, ...],
    exclude_dir_patterns: Tuple[str, ...],
    exclude_file_patterns: Tuple[str, ...],
    max_file_bytes: int,
    *,
    include_dirs: Optional[Tuple[str, ...]] = None,
    include_root_files: bool = True,
    strip_notebook_outputs: bool = False,
) -> Tuple[List[BundledFile], Dict[str, int]]:
    """Fast `os.walk` with in-place directory pruning; returns deterministic `BundledFile` list and skip counters."""
    included: List[BundledFile] = []
    skipped: Counter[str] = Counter()
    output_resolved = output_path.resolve()
    include_set = set(include_exts)
    binary_set = set(DEFAULT_BINARY_EXTS)
    inc_dirs_norm = _normalize_patterns(include_dirs) if include_dirs else None

    for dirpath, dirnames, filenames in os.walk(project_root, topdown=True):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(project_root)
        rel_dir_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()

        # In-place directory pruning prevents descending into .git/, checkpoints*/, data/, etc.
        kept_dirs: List[str] = []
        for dname in sorted(dirnames, key=str.lower):
            child_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if _is_excluded_dir(child_rel, dname, exclude_dir_patterns):
                skipped["pruned_dir"] += 1
                continue
            if inc_dirs_norm is not None:
                relevant = any(
                    child_rel == inc
                    or child_rel.startswith(inc + "/")
                    or inc.startswith(child_rel + "/")
                    for inc in inc_dirs_norm
                )
                if not relevant:
                    skipped["outside_include_dir"] += 1
                    continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames, key=str.lower):
            p = cur_dir / fname
            if not p.is_file():
                continue
            try:
                if p.resolve() == output_resolved:
                    skipped["output_bundle"] += 1
                    continue
            except OSError:
                skipped["stat_error"] += 1
                continue

            rel_posix = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname

            if not _is_allowed_by_include_dirs(rel_posix, inc_dirs_norm, include_root_files):
                skipped["outside_include_dir"] += 1
                continue

            if _is_excluded_file(rel_posix, fname, exclude_file_patterns):
                skipped["excluded_file"] += 1
                continue

            ext = PurePosixPath(fname).suffix.lower()
            if ext in binary_set:
                skipped["binary_ext"] += 1
                continue

            if ext not in include_set:
                skipped["non_matching_ext"] += 1
                continue

            try:
                disk_size = p.stat().st_size
            except OSError:
                skipped["stat_error"] += 1
                continue

            if disk_size > max_file_bytes:
                skipped["exceeds_max_bytes"] += 1
                continue

            if _is_probably_binary(p):
                skipped["binary_content"] += 1
                continue

            content = _read_normalized_text(p, strip_notebook_outputs=strip_notebook_outputs)
            encoded = content.encode("utf-8")
            norm_size = len(encoded)
            if norm_size > max_file_bytes:
                skipped["exceeds_max_bytes"] += 1
                continue

            sha = hashlib.sha256(encoded).hexdigest().upper()
            included.append(
                BundledFile(
                    rel_posix=rel_posix,
                    abs_path=p,
                    content=content,
                    norm_bytes=norm_size,
                    disk_bytes=disk_size,
                    sha256=sha,
                )
            )

    included.sort(key=lambda item: item.rel_posix)
    return included, dict(sorted(skipped.items()))


def find_duplicate_files(included: Sequence[BundledFile]) -> List[List[str]]:
    """Return groups of bundled files having identical normalized SHA256 content."""
    by_sha: Dict[str, List[str]] = defaultdict(list)
    for item in included:
        if item.norm_bytes > 0:
            by_sha[item.sha256].append(item.rel_posix)
    return [sorted(paths) for paths in by_sha.values() if len(paths) > 1]


def build_header(
    project_root: Path,
    output_path: Path,
    included: Sequence[BundledFile],
    skipped: Dict[str, int],
    max_file_bytes: int,
    *,
    profile_name: str = "full",
    bundle_title: Optional[str] = None,
    version_config_rel: str = DEFAULT_VERSION_CONFIG_REL,
    part_info: Optional[Tuple[int, int]] = None,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    version = _detect_project_version(project_root, version_config_rel=version_config_rel)
    total_bytes = sum(item.norm_bytes for item in included)
    ext_counts: Counter[str] = Counter(PurePosixPath(item.rel_posix).suffix.lower() or "<no_ext>" for item in included)
    ext_summary = ", ".join(f"{ext}:{cnt}" for ext, cnt in sorted(ext_counts.items()))
    total_skipped = sum(skipped.values())
    skip_summary = ", ".join(f"{k}:{v}" for k, v in sorted(skipped.items())) if skipped else "none"

    title_line = bundle_title or f"MCGG RL PIPELINE v{version} FULL CODE & DB BUNDLE"
    if part_info is not None:
        title_line = f"{title_line} [PART {part_info[0]}/{part_info[1]}]"

    lines = [
        "=" * 80,
        title_line,
        f"Generated UTC: {now_utc}",
        f"Project Root: {project_root.name} | Profile: {profile_name} | Line Endings: LF (UTF-8)",
        f"Output File: {output_path.name}",
        f"Files Included: {len(included)} | Total Source Bytes: {total_bytes:,} | Max File Bytes: {max_file_bytes:,}",
        f"Per-Extension Counts: {ext_summary}",
        f"Files Skipped: {total_skipped} ({skip_summary})",
        "-" * 80,
        "Manifest:",
    ]
    for item in included:
        lines.append(f"  - {item.rel_posix} ({item.norm_bytes:,} bytes)")
    lines.append("=" * 80)
    lines.append("")
    return "\n".join(lines) + "\n"


def _render_bundle_text(
    project_root: Path,
    output_path: Path,
    included: Sequence[BundledFile],
    skipped: Dict[str, int],
    max_file_bytes: int,
    *,
    profile_name: str,
    bundle_title: Optional[str],
    version_config_rel: str,
    part_info: Optional[Tuple[int, int]] = None,
) -> str:
    chunks: List[str] = [
        build_header(
            project_root=project_root,
            output_path=output_path,
            included=included,
            skipped=skipped,
            max_file_bytes=max_file_bytes,
            profile_name=profile_name,
            bundle_title=bundle_title,
            version_config_rel=version_config_rel,
            part_info=part_info,
        )
    ]
    for item in included:
        chunks.append(f"\n==================== FILE: {item.rel_posix} ====================\n")
        chunks.append(item.content)
        if item.content and not item.content.endswith("\n"):
            chunks.append("\n")
    return "".join(chunks)


def _partition_files_by_bytes(included: Sequence[BundledFile], split_max_bytes: int) -> List[List[BundledFile]]:
    """Greedily partition files in deterministic path order into parts <= `split_max_bytes`."""
    parts: List[List[BundledFile]] = []
    cur: List[BundledFile] = []
    cur_bytes = 0
    overhead_per_file = 96
    for item in included:
        est = item.norm_bytes + overhead_per_file
        if cur and (cur_bytes + est) > split_max_bytes:
            parts.append(cur)
            cur = [item]
            cur_bytes = est
        else:
            cur.append(item)
            cur_bytes += est
    if cur:
        parts.append(cur)
    return parts


def _dir_breakdown(included: Sequence[BundledFile]) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    for item in included:
        top = item.rel_posix.split("/", 1)[0] if "/" in item.rel_posix else "<root>"
        entry = stats.setdefault(top, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += item.norm_bytes
    return dict(sorted(stats.items(), key=lambda kv: -kv[1]["bytes"]))


def build_bundle(
    project_root: Path,
    output_path: Path,
    include_exts: Tuple[str, ...],
    exclude_dir_patterns: Tuple[str, ...],
    max_file_bytes: int,
    *,
    exclude_file_patterns: Tuple[str, ...] = DEFAULT_EXCLUDE_FILES,
    include_dirs: Optional[Tuple[str, ...]] = None,
    include_root_files: bool = True,
    profile_name: str = "full",
    bundle_title: Optional[str] = None,
    version_config_rel: str = DEFAULT_VERSION_CONFIG_REL,
    strip_notebook_outputs: bool = False,
    split_max_bytes: int = 0,
    dry_run: bool = False,
) -> Dict[str, object]:
    included, skipped = collect_files(
        project_root=project_root,
        output_path=output_path,
        include_exts=include_exts,
        exclude_dir_patterns=exclude_dir_patterns,
        exclude_file_patterns=exclude_file_patterns,
        max_file_bytes=max_file_bytes,
        include_dirs=include_dirs,
        include_root_files=include_root_files,
        strip_notebook_outputs=strip_notebook_outputs,
    )
    total_source_bytes = sum(item.norm_bytes for item in included)
    ext_counts = dict(
        sorted(Counter(PurePosixPath(item.rel_posix).suffix.lower() or "<no_ext>" for item in included).items())
    )
    duplicates = find_duplicate_files(included)
    dir_stats = _dir_breakdown(included)

    if dry_run:
        return {
            "dry_run": True,
            "profile": profile_name,
            "project_root": str(project_root),
            "output_path": str(output_path),
            "files_included": len(included),
            "total_source_bytes": total_source_bytes,
            "per_extension_counts": ext_counts,
            "directory_breakdown": dir_stats,
            "duplicate_file_groups": duplicates,
            "skipped": skipped,
            "manifest": [item.rel_posix for item in included],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_outputs: List[Dict[str, object]] = []

    if split_max_bytes and split_max_bytes > 0 and total_source_bytes > split_max_bytes:
        parts = _partition_files_by_bytes(included, split_max_bytes)
        stem = output_path.stem
        suffix = output_path.suffix or ".txt"
        total_parts = len(parts)
        for idx, part_files in enumerate(parts, 1):
            part_path = output_path.parent / f"{stem}_part{idx:02d}{suffix}"
            text = _render_bundle_text(
                project_root=project_root,
                output_path=part_path,
                included=part_files,
                skipped=skipped,
                max_file_bytes=max_file_bytes,
                profile_name=profile_name,
                bundle_title=bundle_title,
                version_config_rel=version_config_rel,
                part_info=(idx, total_parts),
            )
            part_path.write_text(text, encoding="utf-8", newline="\n")
            written_outputs.append(
                {
                    "path": str(part_path),
                    "files": len(part_files),
                    "bundle_bytes": part_path.stat().st_size,
                }
            )
        bundle_bytes = sum(int(x["bundle_bytes"]) for x in written_outputs)
    else:
        text = _render_bundle_text(
            project_root=project_root,
            output_path=output_path,
            included=included,
            skipped=skipped,
            max_file_bytes=max_file_bytes,
            profile_name=profile_name,
            bundle_title=bundle_title,
            version_config_rel=version_config_rel,
            part_info=None,
        )
        output_path.write_text(text, encoding="utf-8", newline="\n")
        bundle_bytes = output_path.stat().st_size
        written_outputs.append(
            {
                "path": str(output_path),
                "files": len(included),
                "bundle_bytes": bundle_bytes,
            }
        )

    return {
        "dry_run": False,
        "profile": profile_name,
        "project_root": str(project_root),
        "output_path": str(output_path),
        "outputs": written_outputs,
        "files_included": len(included),
        "total_source_bytes": total_source_bytes,
        "bundle_bytes": bundle_bytes,
        "per_extension_counts": ext_counts,
        "directory_breakdown": dir_stats,
        "duplicate_file_groups": duplicates,
        "skipped": skipped,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a deterministic, parameterized code & DB bundle (single or split) compatible with unpack_bundle.py."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Project root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=tuple(BUILTIN_PROFILES.keys()),
        default="full",
        help="Bundle preset: 'full' (all files), 'ai_slim' (no duplicate CSV/legacy logs/nb outputs), 'code_only', 'src_only', 'verify_only'.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output bundle path (default: profile-specific name under <project-root>).",
    )
    parser.add_argument(
        "--include-dir",
        nargs="+",
        default=None,
        help="Optional relative directories to include (overrides profile include_dirs, e.g. src verification).",
    )
    parser.add_argument(
        "--no-root-files",
        action="store_true",
        help="When --include-dir or a scoped profile is used, exclude top-level root files.",
    )
    parser.add_argument(
        "--include-ext",
        nargs="+",
        default=None,
        help="Extensions to include (overrides profile defaults; space or comma separated).",
    )
    parser.add_argument(
        "--exclude-dir",
        nargs="+",
        default=None,
        help="Replace default excluded directory patterns.",
    )
    parser.add_argument(
        "--add-exclude-dir",
        nargs="+",
        default=[],
        help="Append additional excluded directory patterns on top of defaults/profile.",
    )
    parser.add_argument(
        "--exclude-file",
        nargs="+",
        default=None,
        help="Replace default excluded file glob patterns.",
    )
    parser.add_argument(
        "--add-exclude-file",
        nargs="+",
        default=[],
        help="Append additional excluded file glob patterns on top of defaults/profile.",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Skip individual files larger than this byte limit (default: {DEFAULT_MAX_FILE_BYTES}).",
    )
    parser.add_argument(
        "--split-max-bytes",
        type=int,
        default=0,
        help="Optional max bytes per output part (0 = single file; >0 writes *_part01.txt, *_part02.txt...).",
    )
    parser.add_argument(
        "--strip-notebook-outputs",
        action="store_true",
        default=None,
        help="Force stripping .ipynb cell outputs and execution counts.",
    )
    parser.add_argument(
        "--keep-notebook-outputs",
        action="store_true",
        default=False,
        help="Preserve .ipynb cell outputs even in slim profiles.",
    )
    parser.add_argument(
        "--bundle-title",
        type=str,
        default=None,
        help="Optional custom header title (for reusing this bundler on other projects).",
    )
    parser.add_argument(
        "--version-config",
        type=str,
        default=DEFAULT_VERSION_CONFIG_REL,
        help=f"Relative JSON config path for version auto-detection (default: {DEFAULT_VERSION_CONFIG_REL}).",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List built-in bundle profiles and exit 0.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files, directory breakdown, and duplicate warnings without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.list_profiles:
        print("Available bundle profiles:")
        for p in BUILTIN_PROFILES.values():
            print(f"  - {p.name:12s} -> {p.default_output_name:34s} | {p.description}")
        return 0

    project_root = args.project_root.resolve()
    if not project_root.is_dir():
        print(f"ERROR: project root does not exist: {project_root}", file=sys.stderr)
        return 1

    prof = BUILTIN_PROFILES[args.profile]
    output_path = args.output
    if output_path is None:
        output_path = project_root / prof.default_output_name
    elif not output_path.is_absolute():
        output_path = project_root / output_path

    include_exts = _normalize_exts(args.include_ext if args.include_ext is not None else prof.include_exts)

    base_exc_dirs = args.exclude_dir if args.exclude_dir is not None else list(DEFAULT_EXCLUDE_DIRS)
    exclude_dir_patterns = _normalize_patterns(
        list(base_exc_dirs) + list(prof.extra_exclude_dirs) + list(args.add_exclude_dir or [])
    )

    base_exc_files = args.exclude_file if args.exclude_file is not None else list(DEFAULT_EXCLUDE_FILES)
    exclude_file_patterns = _normalize_patterns(
        list(base_exc_files) + list(prof.extra_exclude_files) + list(args.add_exclude_file or [])
    )

    include_dirs = _normalize_patterns(args.include_dir) if args.include_dir is not None else prof.include_dirs
    include_root_files = False if args.no_root_files else prof.include_root_files

    if args.keep_notebook_outputs:
        strip_nb = False
    elif args.strip_notebook_outputs is True:
        strip_nb = True
    else:
        strip_nb = prof.strip_notebook_outputs

    summary = build_bundle(
        project_root=project_root,
        output_path=output_path,
        include_exts=include_exts,
        exclude_dir_patterns=exclude_dir_patterns,
        exclude_file_patterns=exclude_file_patterns,
        max_file_bytes=int(args.max_file_bytes),
        include_dirs=include_dirs,
        include_root_files=include_root_files,
        profile_name=prof.name,
        bundle_title=args.bundle_title,
        version_config_rel=str(args.version_config),
        strip_notebook_outputs=strip_nb,
        split_max_bytes=int(args.split_max_bytes),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
