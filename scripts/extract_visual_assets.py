"""Extract and verify visual assets (synergy icons, card crops, digit templates) for MCGG v2.8.2c."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.visual_db import SynergyIconDB, load_visual_db_config


def verify_icon_directory(project_root: Path, icon_dir: Path) -> Dict[str, Any]:
    config = load_config(project_root / "configs" / "mcgg_config.json")
    vis_cfg = load_visual_db_config(project_root)
    syn_ids = [s.id for s in config.synergies]
    db = SynergyIconDB(syn_ids, visual_cfg=vis_cfg, icon_dir=None)
    result = db.load_directory(icon_dir)
    result["total_synergies"] = len(syn_ids)
    result["loaded_count"] = len(result["loaded"])
    result["missing_count"] = len(result["missing"])
    result["coverage_ratio"] = round(len(result["loaded"]) / max(1, len(syn_ids)), 4)
    return result


def scaffold_asset_dirs(project_root: Path) -> List[str]:
    vis_cfg = load_visual_db_config(project_root)
    paths = vis_cfg.get("paths", {})
    created: List[str] = []
    for key in ("synergy_icons_dir", "card_artwork_db_dir", "digit_templates_dir"):
        rel = paths.get(key)
        if rel:
            p = project_root / rel
            p.mkdir(parents=True, exist_ok=True)
            created.append(str(p))
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="MCGG v2.8.2c visual asset extractor and verifier.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--verify-icon-dir", type=str, default=None, help="Verify icon filenames against synergies_db.json.")
    parser.add_argument("--scaffold", action="store_true", help="Create empty asset directories from visual_db_config.json.")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    if args.scaffold:
        created = scaffold_asset_dirs(root)
        print(json.dumps({"scaffolded": created}, indent=2, ensure_ascii=False))

    if args.verify_icon_dir:
        report = verify_icon_directory(root, Path(args.verify_icon_dir))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["missing_count"] == 0 else 1

    if not args.scaffold:
        created = scaffold_asset_dirs(root)
        print(json.dumps({"status": "ready", "asset_dirs": created}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
