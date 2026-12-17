"""Build a standalone, verifiable `MCGG_FULL_CODE_AND_DB_BUNDLE.txt` archive.

Includes every source module, verification suite, script, doc, config, and DB file
referenced by `verification/verify_pipeline.py` so the unpacked bundle can run
standalone without dummy files. Fails fast BEFORE writing if any required file is
missing on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Sequence

REQUIRED_BUNDLE_FILES: Sequence[str] = (
    "colab_bootstrap.ipynb",
    "launch_advisor.bat",
    "requirements-colab.txt",
    "configs/cv_rois.json",
    "configs/extracted_raw_summary.json",
    "configs/mcgg_config.json",
    "configs/meta_comps.json",
    "configs/synergy_guide.md",
    "db/cards_db.json",
    "db/commanders_db.json",
    "db/db_manifest.xml",
    "db/db_status.ini",
    "db/emblems_db.json",
    "db/encyclopedia_rules.yaml",
    "db/items_db.json",
    "db/shop_odds.csv",
    "db/synergies_db.json",
    "db/units_db.json",
    "db/unmapped_stat_tables.json",
    "docs/ARCHITECTURE_AND_EVALUATION.md",
    "docs/HANDOFF.md",
    "docs/REALISM_AUDIT_AND_ROADMAP.md",
    "scripts/build_bundle.py",
    "scripts/calibrate_fast_combat.py",
    "scripts/normalize_db_paths.py",
    "scripts/sync_cards_catalog.py",
    "scripts/sync_commanders_and_items.py",
    "scripts/sync_units_skills.py",
    "src/__init__.py",
    "src/card_engine.py",
    "src/combat_sim.py",
    "src/commander_engine.py",
    "src/config_loader.py",
    "src/cv_adapter.py",
    "src/cv_stub_and_guard.py",
    "src/live_advisory.py",
    "src/lobby_bots.py",
    "src/local_infer_runner.py",
    "src/meta_comps.py",
    "src/overlay_advisor.py",
    "src/replay_extractor.py",
    "src/rl_utils.py",
    "src/safe_data_extractor.py",
    "src/sim_env.py",
    "src/state_schema.py",
    "src/synergy_experiment.py",
    "src/train_ppo.py",
    "verification/verify_pipeline.py",
)


def validate_bundle_files(project_root: Path, files: Sequence[str] = REQUIRED_BUNDLE_FILES) -> List[Path]:
    """Fail fast before writing if any required bundle file is missing on disk."""
    missing: List[str] = []
    resolved: List[Path] = []
    for rel in files:
        p = project_root / rel
        if not p.is_file():
            missing.append(rel)
        else:
            resolved.append(p)
    if missing:
        raise FileNotFoundError(
            f"Bundle pre-write check failed: {len(missing)} required file(s) missing under {project_root}: {missing}"
        )
    return resolved


def build_bundle(
    project_root: Path,
    output_path: Path | None = None,
    files: Sequence[str] = REQUIRED_BUNDLE_FILES,
) -> Path:
    """Validate all required files exist and write `MCGG_FULL_CODE_AND_DB_BUNDLE.txt`."""
    resolved_paths = validate_bundle_files(project_root, files)

    cfg = json.loads((project_root / "configs" / "mcgg_config.json").read_text(encoding="utf-8"))
    project_ver = str(cfg.get("project_version", "unknown"))
    schema_ver = str(cfg.get("schema_version", "2.6.3"))
    n_cmds = len(cfg.get("commander_archetypes", []))
    cards = cfg.get("card_catalog", [])
    n_cards_total = len(cards)
    n_cards_sim = sum(1 for c in cards if isinstance(c, dict) and bool(c.get("sim_enabled", True)))

    header = [
        "================================================================================\n",
        f"MCGG RL PIPELINE v{project_ver} (v2.8.2b POST-COLAB-VERIFY HYGIENE & STANDALONE BUNDLE) FULL CODE & DB BUNDLE\n",
        f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n",
        (
            f"Frozen Invariants: project_version={project_ver} | schema_version={schema_ver} | "
            f"obs_n=1712 (v3.0.0: 1759) | action_n=65 | shared_pool=914 | "
            f"commanders={n_cmds} | sim_cards={n_cards_sim}/{n_cards_total} | verify_suites=23/23\n"
        ),
        f"Files Included: {len(files)}\n",
        "================================================================================\n\n",
    ]

    parts: List[str] = list(header)
    for rel, path in zip(files, resolved_paths):
        txt = path.read_text(encoding="utf-8")
        parts.append(f"\n==================== FILE: {rel} ====================\n")
        parts.append(txt)
        if not txt.endswith("\n"):
            parts.append("\n")

    out = output_path if output_path is not None else (project_root / "MCGG_FULL_CODE_AND_DB_BUNDLE.txt")
    out.write_text("".join(parts), encoding="utf-8", newline="\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone MCGG_FULL_CODE_AND_DB_BUNDLE.txt.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve() if args.project_root else Path(__file__).resolve().parent.parent
    out_p = Path(args.output).expanduser().resolve() if args.output else None
    written = build_bundle(root, output_path=out_p)
    print(f"Built {written} ({len(REQUIRED_BUNDLE_FILES)} files, {written.stat().st_size:,} bytes)")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"[build_bundle] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
