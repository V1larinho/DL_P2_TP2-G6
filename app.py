"""Ponto de entrada na raiz do repositorio para alojamento cloud (Render / Docker)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

os.environ.setdefault("CODEBRIM_BACKEND", "onnx")

from app import servir  # noqa: E402

if __name__ == "__main__":
    porta_env = os.environ.get("PORT", "").strip()
    porta = int(porta_env) if porta_env.isdigit() else 7860
    servir(revelar=False, anotador="render", share=False, porta=porta, cloud=True)
