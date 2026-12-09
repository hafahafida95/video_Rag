
@echo off
cd /d "%~dp0"
echo Installation des dependances (uv sync)...
uv sync
echo Lancement de VideoRAG...
uv run streamlit run app.py
pause
