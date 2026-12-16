"""Safe plain-text/structured data extractor for MCGG RL pipeline.

Strict boundary:
- Scans ONLY non-encrypted, plain-text/structured files:
  .json, .csv, .xml, .ini, .yaml, .yml
- Explicitly skips binaries, executables, libraries, archives, and any file
  containing NUL bytes or non-text encodings.
- Never unpacks, decrypts, decompiles, or reverse-engineers game binaries.
- Merges user-provided manual observation notes into configs/mcgg_config.json
  and writes a summary to configs/extracted_raw_summary.json.
"""

from __future__ import annotations

import argparse
import configparser
import copy
import csv
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - optional in pure-stdlib environments
    yaml = None

from src.config_loader import resolve_project_root, validate_config_dict


ALLOWED_EXTENSIONS = {".json", ".csv", ".xml", ".ini", ".yaml", ".yml"}
MAX_TEXT_FILE_BYTES = 5 * 1024 * 1024  # 5 MB safety cap for plain-text configs


def is_plain_text_file(path: Path) -> bool:
    """Return True only if file extension is allowlisted and bytes look like UTF-8 text."""
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False
    try:
        size = path.stat().st_size
        if size == 0 or size > MAX_TEXT_FILE_BYTES:
            return False
        with path.open("rb") as f:
            sample = f.read(4096)
        if b"\x00" in sample:
            return False
        sample.decode("utf-8-sig", errors="strict")
        return True
    except (OSError, UnicodeDecodeError):
        return False


def parse_structured_file(path: Path) -> Tuple[str, Any]:
    """Parse a single allowlisted plain-text structured file."""
    ext = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8-sig")

    if ext == ".json":
        return "json", json.loads(raw_text)

    if ext == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return "csv", list(reader)

    if ext == ".xml":
        root = ET.fromstring(raw_text)
        return "xml", {"root_tag": root.tag, "child_count": len(list(root))}

    if ext == ".ini":
        parser = configparser.ConfigParser()
        parser.read_string(raw_text)
        return "ini", {sec: dict(parser[sec]) for sec in parser.sections()}

    if ext in {".yaml", ".yml"}:
        if yaml is not None:
            return "yaml", yaml.safe_load(raw_text)
        # Lightweight key: value fallback if PyYAML is not installed
        parsed: Dict[str, str] = {}
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            k, v = stripped.split(":", 1)
            parsed[k.strip()] = v.strip()
        return "yaml_fallback", parsed

    raise ValueError(f"Unsupported extension: {ext}")


def _deep_merge(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge dict updates into base without mutating inputs."""
    result = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_manual_notes(notes_path: Path) -> Dict[str, Any]:
    """Load user-provided manual observation notes (.json/.yaml/.txt)."""
    ext = notes_path.suffix.lower()
    text = notes_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return {}

    if ext == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Manual notes JSON must be an object/dict.")
        return data

    if ext in {".yaml", ".yml"} and yaml is not None:
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError("Manual notes YAML must be a mapping.")
        return data

    # Plain-text / markdown note: parse key=value lines or embedded JSON object
    if text.startswith("{"):
        return json.loads(text)

    notes_dict: Dict[str, Any] = {}
    free_lines: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            notes_dict[k.strip()] = v.strip()
        else:
            free_lines.append(s)
    if free_lines:
        notes_dict["observations"] = free_lines
    return notes_dict


def scan_directory(input_dir: Path) -> Dict[str, Any]:
    """Scan directory for allowlisted plain-text structured files only."""
    scanned_files: List[Dict[str, Any]] = []
    skipped_counts: Dict[str, int] = {}
    parse_errors: List[Dict[str, str]] = []

    for root, _, files in os.walk(input_dir):
        for fname in sorted(files):
            fpath = Path(root) / fname
            ext = fpath.suffix.lower() or "<no_ext>"
            if not is_plain_text_file(fpath):
                skipped_counts[ext] = skipped_counts.get(ext, 0) + 1
                continue
            try:
                fmt, content = parse_structured_file(fpath)
                top_keys: List[str] = []
                if isinstance(content, dict):
                    top_keys = [str(k) for k in list(content.keys())[:20]]
                elif isinstance(content, list):
                    top_keys = [f"list[{len(content)}]"]
                scanned_files.append(
                    {
                        "relative_path": str(fpath.relative_to(input_dir)),
                        "format": fmt,
                        "size_bytes": fpath.stat().st_size,
                        "top_keys": top_keys,
                        "sample_data": content if fmt == "ini" else None,
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive
                parse_errors.append(
                    {"relative_path": str(fpath.relative_to(input_dir)), "error": str(exc)}
                )

    return {
        "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "ingested_count": len(scanned_files),
        "skipped_by_extension": skipped_counts,
        "parse_errors": parse_errors,
        "ingested_files": scanned_files,
    }


def build_normalized_config(
    base_config_path: Path,
    raw_summary: Optional[Dict[str, Any]] = None,
    manual_notes: Optional[Dict[str, Any]] = None,
    notes_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize extracted metadata and manual notes into mcgg_config schema."""
    with base_config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if manual_notes:
        allowed_override_keys = {
            "feature_flags",
            "economy",
            "board",
            "shop_odds_by_level",
            "pool_sizes_by_cost",
            "roles",
            "synergies",
            "units",
            "items",
            "cards",
            "combat",
            "rewards",
        }
        overrides = {k: v for k, v in manual_notes.items() if k in allowed_override_keys}
        if overrides:
            config = _deep_merge(config, overrides)

        meta = config.setdefault("manual_notes_metadata", {"notes_count": 0, "sources": []})
        meta["notes_count"] = int(meta.get("notes_count", 0)) + 1
        if notes_source and notes_source not in meta.get("sources", []):
            meta.setdefault("sources", []).append(notes_source)
        if "observations" in manual_notes:
            meta["observations"] = manual_notes["observations"]

    if raw_summary is not None:
        meta = config.setdefault("manual_notes_metadata", {"notes_count": 0, "sources": []})
        meta["last_scan_utc"] = raw_summary["scanned_at_utc"]
        meta["last_scan_ingested_files"] = raw_summary["ingested_count"]

    validate_config_dict(config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Safely ingest plain-text configs & manual notes into mcgg_config.json."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Pipeline root directory (defaults to DRIVE_ROOT or local repo root).",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Optional directory to scan for plain-text .json/.csv/.xml/.ini/.yaml files.",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Optional path to user-provided manual observation notes (.json/.yaml/.txt).",
    )
    args = parser.parse_args()

    project_root = resolve_project_root(args.project_root)
    configs_dir = project_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    base_config_path = configs_dir / "mcgg_config.json"
    summary_path = configs_dir / "extracted_raw_summary.json"

    raw_summary: Optional[Dict[str, Any]] = None
    if args.input_dir:
        input_dir = Path(args.input_dir).expanduser().resolve()
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        raw_summary = scan_directory(input_dir)
    else:
        raw_summary = {
            "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_dir": None,
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
            "ingested_count": 0,
            "skipped_by_extension": {},
            "parse_errors": [],
            "ingested_files": [],
        }

    manual_notes: Optional[Dict[str, Any]] = None
    if args.notes:
        notes_path = Path(args.notes).expanduser().resolve()
        manual_notes = load_manual_notes(notes_path)
        raw_summary["manual_notes_source"] = str(notes_path)
        raw_summary["manual_notes_keys"] = sorted(manual_notes.keys())

    normalized = build_normalized_config(
        base_config_path=base_config_path,
        raw_summary=raw_summary,
        manual_notes=manual_notes,
        notes_source=args.notes,
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(raw_summary, f, indent=2, ensure_ascii=False)

    with base_config_path.open("w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2, ensure_ascii=False)

    print(
        f"[safe_data_extractor] Ingested {raw_summary['ingested_count']} plain-text files; "
        f"wrote {summary_path} and {base_config_path}."
    )


if __name__ == "__main__":
    main()
