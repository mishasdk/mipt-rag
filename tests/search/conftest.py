import sys
from pathlib import Path

# Пакет приложения — app/src (так же его запускает uvicorn: src.main:app).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
