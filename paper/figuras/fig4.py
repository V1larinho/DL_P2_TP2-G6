"""Figura 4 — XAI (Grad-CAM CNN + Atencao DINOv2 em recortes adquiridos) e t-SNE do pool (300 DPI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
import comum as C  # noqa: E402


def main() -> int:
    ex_info = json.loads((C.RUNS / "xai_exemplos.json").read_text(encoding="utf-8"))["exemplos"]
    mapas = np.load(C.RUNS / "xai_mapas.npz")
    origs, cams, attns = mapas["origs"], mapas["cams"], mapas["attns"]
    Z = np.load(C.RUNS / "tsne_pool.npy")

    df = C.carregar("data/splits.csv")
    from dados import excluir_sem_rotulo
    df, _ = excluir_sem_rotulo(df)
    df = df.reset_index(drop=True)
    pool = np.flatnonzero(df.split.values == "train")
    pos_pool = {int(g): i for i, g in enumerate(pool)}

    fig = plt.figure(figsize=(14.0, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.28)

    # Parte superior: 3 linhas x 6 recortes (Original, Grad-CAM CNN, Atencao DINOv2)
    gs_top = gs[0].subgridspec(3, len(ex_info), wspace=0.08, hspace=0.14)
    for j, ex in enumerate(ex_info):
        ax0 = fig.add_subplot(gs_top[0, j])
        ax0.imshow(origs[j])
        ax0.set_title(f"{ex['classe_foco']}\n({ex['estrategia_top']})", fontsize=8, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])
        if j == 0:
            ax0.set_ylabel("Original", fontsize=8.5, fontweight="bold")

        ax1 = fig.add_subplot(gs_top[1, j])
        ax1.imshow(origs[j])
        ax1.imshow(cams[j], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax1.set_xticks([]); ax1.set_yticks([])
        if j == 0:
            ax1.set_ylabel("Grad-CAM\n(CNN)", fontsize=8.5, fontweight="bold")

        ax2 = fig.add_subplot(gs_top[2, j])
        ax2.imshow(origs[j])
        ax2.imshow(attns[j], cmap="inferno", alpha=0.50, vmin=0, vmax=1)
        ax2.set_xticks([]); ax2.set_yticks([])
        if j == 0:
            ax2.set_ylabel("Atenção [CLS]\n(DINOv2)", fontsize=8.5, fontweight="bold")

    # Parte inferior: t-SNE comparando adquiridos ate 20% (ronda 6, seed 0)
    ests_tsne = [("aleatoria", "Aleatória (20%)"), ("bald", "BALD (20%)"), ("coreset", "CoreSet (20%)"), ("badge", "BADGE (20%)")]
    gs_bot = gs[1].subgridspec(1, 4, wspace=0.12)
    lab0 = np.load(C.RUNS / "al_porclasse" / "aleatoria" / "seed0" / "lab_r00.npy")
    l0_pos = [pos_pool[int(i)] for i in lab0]
    set_l0 = set(lab0.tolist())

    for j, (est, tit) in enumerate(ests_tsne):
        ax = fig.add_subplot(gs_bot[0, j])
        ax.scatter(Z[:, 0], Z[:, 1], s=3, c="#cbd5e1", alpha=0.35, rasterized=True, label="Pool U")
        ax.scatter(Z[l0_pos, 0], Z[l0_pos, 1], s=7, c="#64748b", alpha=0.65, label="L0 (5%)")
        lab20 = np.load(C.RUNS / "al_porclasse" / est / "seed0" / "lab_r06.npy")
        novos_pos = [pos_pool[int(i)] for i in lab20 if int(i) not in set_l0]
        ax.scatter(Z[novos_pos, 0], Z[novos_pos, 1], s=8, c="#dc2626" if est != "aleatoria" else "#2563eb", alpha=0.75, label="Adquiridos")
        ax.set_title(tit, fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.legend(fontsize=7, loc="lower left", markerscale=1.4)

    fig.suptitle("Explicabilidade (Grad-CAM & Atenção DINOv2) e cobertura t-SNE do pool (20% dos rótulos)", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.92, bottom=0.04, left=0.06, right=0.98)
    destino = C.PAPEL / "figuras" / "fig4_xai_tsne.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"escrito {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
