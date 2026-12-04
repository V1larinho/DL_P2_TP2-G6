"""Prepara e publica a aplicacao Gradio num Hugging Face Space (Docker CPU, 16 GB RAM gratis, 24/7).

Nao inclui imagens do CODEBRIM (`data/raw/`, 15,5 GB, licenca nao-comercial), enviando apenas:
  - src/ (inferencia + app + dependencias mininas)
  - modelos/cabeca_vits14.pt (12 KB)
  - runs/emb_vits14.npy + runs/emb_vits14_index.csv (~12,5 MB)
  - data/splits.csv (~0,7 MB, apenas metadados sem imagens)

Uso:
  python scripts/publicar_hf_space.py --apenas-preparar
  python scripts/publicar_hf_space.py --space-id <utilizador>/codebrim-inspector
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SAIDA_BUILD = RAIZ / "runs" / "hf_space_build"

FICHEIROS_SRC = [
    "src/comum.py",
    "src/dados.py",
    "src/extrair.py",
    "src/probe.py",
    "src/baseline.py",
    "src/al.py",
    "src/inferencia.py",
    "src/app.py",
]

ARTEFACTOS = [
    "modelos/cabeca_vits14.pt",
    "runs/emb_vits14.npy",
    "runs/emb_vits14_index.csv",
    "data/splits.csv",
]

DOCKERFILE = """FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip \\
 && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir "gradio==6.30.0" "timm>=1.0" "scikit-learn>=1.5" "numpy>=1.26" "pandas>=2.2" "scipy>=1.13" "pillow>=10.0" "PyYAML>=6.0" "matplotlib>=3.9"

COPY --chown=user:user . /app
USER user

ENV HOME=/home/user \\
    PATH=/home/user/.local/bin:$PATH \\
    HF_HOME=/home/user/.cache/huggingface \\
    PYTHONUNBUFFERED=1 \\
    GRADIO_SERVER_NAME=0.0.0.0 \\
    GRADIO_SERVER_PORT=7860

EXPOSE 7860
CMD ["python", "-u", "app.py"]
"""

APP_ROOT = """from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import app  # noqa: E402

if __name__ == "__main__":
    porta = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    raise SystemExit(app.servir(revelar=False, anotador="hf_space", share=False, porta=porta, cloud=True))
"""

README_SPACE = """---
title: CODEBRIM Inspector (TP2-G6)
emoji: 🏗️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# CODEBRIM Inspector — Tema C / Active Learning (TP2-G6)

Interface web do projeto P2 (UTAD Deep Learning Aplicado 2026/2027), baseada em **DINOv2 ViT-S/14 congelado** + cabeça linear calibrada (`T* = 1.33`, `Macro-F1 val = 0.7958`).

- **Inspeção Automática:** carregue 1 fotografia ou um lote sem rótulos para detetar defeitos multi-rótulo, verificar OOD, gerar mapas de atenção `[CLS] -> patches`, priorizar por `BALD`/`Entropia`/`BADGE`/`Margem` e exportar CSV.
- **Nota de licença:** as imagens originais do CODEBRIM (`15,5 GB`, licença não-comercial) não são redistribuídas neste servidor; a anotação interativa sobre recortes CODEBRIM decorre apenas em execução local.
"""


def preparar_bundle(destino: Path = SAIDA_BUILD) -> tuple[Path, float]:
    """Cria a pasta autocontida pronta a subir para um Hugging Face Space."""
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True, exist_ok=True)

    for rel in FICHEIROS_SRC + ARTEFACTOS:
        origem = RAIZ / rel
        if not origem.exists():
            raise FileNotFoundError(f"ficheiro em falta para deploy cloud: {origem}")
        alvo = destino / rel
        alvo.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem, alvo)

    (destino / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (destino / "app.py").write_text(APP_ROOT, encoding="utf-8")
    (destino / "README.md").write_text(README_SPACE, encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in destino.rglob("*") if p.is_file())
    return destino, total_bytes / (1024 * 1024)


def publicar(space_id: str | None = None, nome_space: str = "codebrim-inspector", privado: bool = False) -> str:
    """Cria (se preciso) e envia o bundle preparado para Hugging Face Spaces."""
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise RuntimeError(
            "Sem sessao iniciada no Hugging Face. Execute primeiro no terminal:\n"
            "  hf auth login\n"
            "e volte a correr `python scripts/publicar_hf_space.py`."
        )

    api = HfApi(token=token)
    if not space_id:
        user_info = api.whoami()
        username = user_info.get("name") or user_info.get("fullname")
        if not username:
            raise RuntimeError("Nao foi possivel obter o utilizador Hugging Face; passe --space-id <user>/<nome>.")
        space_id = f"{username}/{nome_space}"

    destino, mb = preparar_bundle()
    print(f"Bundle preparado em {destino} ({mb:.1f} MB). A publicar em https://huggingface.co/spaces/{space_id} ...")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        private=privado,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(destino),
        commit_message="Deploy CODEBRIM Inspector (Gradio 6 + DINOv2 CPU)",
    )
    url = f"https://huggingface.co/spaces/{space_id}"
    print(f"[OK] Publicado com sucesso! Acompanhe o build Docker (~2 min) em:\n  {url}")
    return url


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apenas-preparar", action="store_true", help="gera o bundle em runs/hf_space_build/ sem fazer upload")
    ap.add_argument("--space-id", default=None, help="identificador <user>/<space> no Hugging Face")
    ap.add_argument("--nome-space", default="codebrim-inspector")
    ap.add_argument("--privado", action="store_true")
    args = ap.parse_args(argv)

    if args.apenas_preparar:
        destino, mb = preparar_bundle()
        print(f"[OK] Bundle Hugging Face Space preparado em {destino} ({mb:.2f} MB, sem imagens data/raw).")
        return 0

    try:
        publicar(space_id=args.space_id, nome_space=args.nome_space, privado=args.privado)
        return 0
    except Exception as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
