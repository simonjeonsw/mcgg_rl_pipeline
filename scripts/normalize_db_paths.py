"""Config-driven project-relative POSIX path normalizer for DB & config JSON/CSV files.

Reads target files, keys, and relative prefixes strictly from
`configs/mcgg_config.json["db_path_normalization"]["targets"]` so zero OS-specific
paths or hardcoded filenames exist in Python code.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import resolve_project_root

ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]|^/(?:content|mnt|home|Users)\b")


def normalize_single_path(
    raw_val: str,
    relative_prefix: str = "",
    strip_markers: List[str] | None = None,
    fallback_relative: str = "",
) -> str:
    """Convert any absolute OS path into a portable project-relative POSIX path."""
    s = str(raw_val or "").strip()
    if not s:
        return s
    posix = s.replace("\\", "/")
    if not ABS_PATH_RE.search(s):
        return posix

    for marker in strip_markers or []:
        m_posix = marker.replace("\\", "/")
        idx = posix.lower().find(m_posix.lower())
        if idx >= 0:
            return posix[idx:].lstrip("/")

    if relative_prefix:
        fname = posix.rsplit("/", 1)[-1]
        if fname:
            return f"{relative_prefix.rstrip('/')}/{fname}"

    if fallback_relative:
        return fallback_relative.replace("\\", "/").lstrip("/")

    return posix.rsplit("/", 1)[-1]


def _normalize_records(
    obj: Any,
    path_keys: List[str],
    relative_prefix: str,
    strip_markers: List[str],
    fallback_relative: str,
) -> int:
    changed = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in path_keys and isinstance(v, str):
                norm = normalize_single_path(v, relative_prefix, strip_markers, fallback_relative)
                if norm != v:
                    obj[k] = norm
                    changed += 1
            elif isinstance(v, (dict, list)):
                changed += _normalize_records(v, path_keys, relative_prefix, strip_markers, fallback_relative)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                changed += _normalize_records(item, path_keys, relative_prefix, strip_markers, fallback_relative)
    return changed


def normalize_db_paths(project_root: Path) -> Dict[str, Any]:
    cfg_path = project_root / "configs" / "mcgg_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    targets = cfg.get("db_path_normalization", {}).get("targets", [])
    summary: Dict[str, Any] = {}

    for tgt in targets:
        json_rel = str(tgt["json_path"])
        csv_rel = str(tgt.get("csv_path", "")).strip()
        path_keys = [str(k) for k in tgt.get("path_keys", [])]
        rel_prefix = str(tgt.get("relative_prefix", ""))
        strip_markers = [str(m) for m in tgt.get("strip_markers", [])]
        fallback_rel = str(tgt.get("fallback_relative", ""))

        jp = project_root / json_rel
        json_changed = 0
        if jp.exists():
            data = json.loads(jp.read_text(encoding="utf-8"))
            json_changed = _normalize_records(data, path_keys, rel_prefix, strip_markers, fallback_rel)
            if json_changed > 0:
                jp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        csv_changed = 0
        if csv_rel:
            cp = project_root / csv_rel
            if cp.exists():
                with cp.open("r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    fieldnames = list(reader.fieldnames or [])
                    rows = list(reader)
                for row in rows:
                    for pk in path_keys:
                        if pk in row and isinstance(row[pk], str):
                            norm = normalize_single_path(row[pk], rel_prefix, strip_markers, fallback_rel)
                            if norm != row[pk]:
                                row[pk] = norm
                                csv_changed += 1
                if csv_changed > 0 and fieldnames:
                    with cp.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)

        summary[json_rel] = {"json_paths_normalized": json_changed, "csv_paths_normalized": csv_changed}

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize DB/config OS paths to project-relative POSIX paths.")
    parser.add_argument("--project-root", type=str, default=None)
    args = parser.parse_args()
    root = resolve_project_root(args.project_root)
    res = normalize_db_paths(root)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
