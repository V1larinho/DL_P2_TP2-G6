"""Figura 2 — Curvas de eficiencia de rotulos nos 3 backbones com bandas de desvio e alvo 95% (300 DPI)."""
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

BACKBONES = [
    ("cnn", "CNN — EfficientNet-B0 (fine-tune)"),
    ("vit", "Transformer — ViT-S/16 (fine-tune)"),
    ("dino", "DINOv2 ViT-S/14 (congelado, referência)"),
]
ESTRATEGIAS = ["aleatoria", "entropia", "margem", "bald", "coreset", "badge"]
CORES = {
    "aleatoria": "#111827",
    "entropia": "#2563eb",
    "margem": "#059669",
    "bald": "#dc2626",
    "coreset": "#d97706",
    "badge": "#7c3aed",
}


def main() -> int:
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=300, sharey=True)
    for ax, (nome, titulo) in zip(axs, BACKBONES):
        r = json.loads((C.PAPEL / "tabelas" / nome / "resumo_avaliacao.json").read_text(encoding="utf-8"))
        for e in ESTRATEGIAS:
            if e not in r["curvas"]:
                continue
            c = r["curvas"][e]
            f, m, sd = np.array(c["fracao"]) * 100, np.array(c["f1"]), np.array(c["sd"])
            ax.plot(
                f, m,
                marker="o", ms=2.6, lw=1.7,
                ls="--" if e == "aleatoria" else "-",
                color=CORES[e], label=e,
            )
            ax.fill_between(f, m - sd, m + sd, color=CORES[e], alpha=0.10)

        teto = float(np.mean(list(r["teto"].values())))
        ax.axhline(teto, ls=":", c="#475569", lw=1.2, label=f"teto 100% ({teto:.3f})")
        ax.axhline(0.95 * teto, ls="-.", c="#94a3b8", lw=1.0, label=f"95% teto ({0.95*teto:.3f})")
        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rótulos usados (% do pool)")
        ax.set_xlim(4.5, 40.5)
        ax.set_ylim(0.71, 0.915)
        ax.grid(alpha=0.25)

    axs[0].set_ylabel("Macro-F1 no teste (média ± dp em 3 seeds)")
    axs[-1].legend(fontsize=7.2, ncol=2, loc="lower right", frameon=True)
    fig.suptitle("Curvas de eficiência de rótulos — CODEBRIM (Emenda 1, L inicial = 5% por classe)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    destino = C.PAPEL / "figuras" / "fig2_curvas_al.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"escrito {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
