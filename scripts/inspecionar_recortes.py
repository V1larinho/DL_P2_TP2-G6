"""Inspecao visual de 5 recortes reais por classe do CODEBRIM (C1.2b / verificacao IA-2).

Desenha uma grelha 6x5 em paper/figuras/amostra_classes.png com o nome do ficheiro,
particao e rotulo multi-rotulo completo lido de data/splits.csv (gerado dos XML).

Uso: python scripts/inspecionar_recortes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import comum as C  # noqa: E402
from dados import excluir_sem_rotulo  # noqa: E402


def main() -> int:
    df = C.carregar("data/splits.csv")
    df, _ = excluir_sem_rotulo(df)
    Y = C.matriz_rotulos(df)
    rng = np.random.default_rng(0)

    fig, axs = plt.subplots(len(C.CLASSES), 5, figsize=(13.5, 13.0), dpi=180)
    inspecionados = []
    for row_i, cls in enumerate(C.CLASSES):
        pos = np.flatnonzero(Y[:, row_i] > 0)
        escolhidos = rng.choice(pos, size=5, replace=False)
        for col_j, idx in enumerate(escolhidos):
            ax = axs[row_i, col_j]
            rel = df.path.iloc[idx]
            img = Image.open(C.caminho_imagem(rel)).convert("RGB")
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_j == 0:
                ax.set_ylabel(cls, fontsize=9, fontweight="bold")
            nome = Path(rel).name.replace("image_", "img").replace("_crop_", "_c")
            lbl = str(df.label.iloc[idx])
            ax.set_title(f"{nome}\n[{df.split.iloc[idx]}] {lbl}", fontsize=6.5)
            inspecionados.append({"classe_alvo": cls, "path": rel, "label": lbl, "tamanho": img.size})

    fig.suptitle("Inspeção visual CODEBRIM — 5 recortes reais por classe (multi-rótulo de XML)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    destino = C.PAPEL / "figuras" / "amostra_classes.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino)
    plt.close(fig)
    print(f"escrito {destino} ({len(inspecionados)} recortes verificados)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
