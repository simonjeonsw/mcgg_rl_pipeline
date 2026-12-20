@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"
echo Starting MCGG v2.8.2c Advisory-Only Live HUD Overlay...
echo Hotkeys: F7=Reset Match  F8=Click-Through Lock  F9=Pause  F10=Debug Snapshot
python -m src.overlay_advisor --project-root "%ROOT%" --interval-ms 350 --hud-width 460 --hud-font-scale 1.0 --hud-max-height-ratio 0.90 --ocr-threads 2 --lookahead-skip-prob 0.85 --snapshot-fresh-capture
pause
