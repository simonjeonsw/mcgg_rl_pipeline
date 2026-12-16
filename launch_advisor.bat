@echo off
cd /d "%~dp0"
echo Starting MCGG Advisory-Only Live HUD Overlay...
echo Hotkeys: F7=Reset Match  F8=Click-Through Lock  F9=Pause  F10=Debug Snapshot
python -m src.overlay_advisor --project-root "%~dp0" --interval-ms 350
pause
