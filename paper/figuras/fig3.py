"""Figura 3 — Classes raras/criticas vs orcamento e composicao do conjunto rotulado L (300 DPI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
import comum as C  # noqa: E402

CORES = {
    "aleatoria": "#111827",
    "entropia": "#2563eb",
    "margem": "#059669",
    "bald": "#dc2626",
    "coreset": "#d97706",
    "badge": "#7c3aed",
}


def _curva_classe(raiz: Path, estrategia: str, classe: str):
    dfs = [pd.read_csv(raiz / estrategia / f"seed{s}" / "rondas.csv") for s in (0, 1, 2)]
    frac = dfs[0]["fracao"].values * 100
    M = np.stack([d[f"f1_{classe}"].values for d in dfs])
    return frac, M.mean(0), M.std(0)


def main() -> int:
    env = json.loads((C.RUNS / "enviesamento.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=300)

    # Painel (0,0): Eflorescencia (mais rara) na CNN (onde ganho e significativo)
    ax = axs[0, 0]
    for e in ("aleatoria", "coreset", "bald", "badge", "entropia"):
        f, m, sd = _curva_classe(C.RUNS / "al_ft" / "cnn", e, "Efflorescence")
        ax.plot(f, m, marker="o", ms=2.2, lw=1.6, ls="--" if e == "aleatoria" else "-", color=CORES[e], label=e)
        ax.fill_between(f, m - sd, m + sd, color=CORES[e], alpha=0.08)
    ax.set_title("A. Eflorescência (mais rara, 8,4%) — CNN EfficientNet-B0", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Rótulos usados (% do pool)")
    ax.set_ylabel("F1 no teste")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="lower right")

    # Painel (0,1): Corrosao e Armadura Exposta na CNN vs DINOv2 (Eflorescencia)
    ax = axs[0, 1]
    for e in ("aleatoria", "bald", "entropia", "coreset", "badge"):
        f, m, sd = _curva_classe(C.RUNS / "al_porclasse", e, "Efflorescence")
        ax.plot(f, m, marker="o", ms=2.2, lw=1.6, ls="--" if e == "aleatoria" else "-", color=CORES[e], label=e)
    ax.set_title("B. Eflorescência (mais rara) — DINOv2 congelado", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Rótulos usados (% do pool)")
    ax.set_ylabel("F1 no teste")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="lower right")

    # Painel (1,0): Composicao de L a 20% (ronda 6) vs prevalencia do pool
    ax = axs[1, 0]
    classes_alvo = ["Efflorescence", "CorrosionStain", "ExposedBars", "Crack", "Spallation", "Background"]
    nomes_pt = ["Efloresc.", "Corrosão", "Armadura", "Fissura", "Delamin.", "Fundo"]
    ests_bar = ["aleatoria", "entropia", "bald", "coreset", "badge"]
    x = np.arange(len(classes_alvo))
    larg = 0.14
    prev = [100 * env["prevalencia_pool"][c] for c in classes_alvo]
    ax.bar(x - 2.5 * larg, prev, width=larg, color="#cbd5e1", edgecolor="#475569", lw=0.6, label="Pool (100%)")
    for k, e in enumerate(ests_bar):
        c20 = env["por_estrategia"][e]["curva"][6]
        vals = [100 * c20[f"frac_{c}"] for c in classes_alvo]
        ax.bar(x + (k - 1.5) * larg, vals, width=larg, color=CORES[e], alpha=0.88, label=e)
    ax.set_xticks(x)
    ax.set_xticklabels(nomes_pt, fontsize=8.5)
    ax.set_ylabel("Frequência no conjunto L (%)")
    ax.set_title("C. Composição do conjunto rotulado L a 20% vs Pool", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.0, ncol=3, loc="upper right")

    # Painel (1,1): Enriquecimento de Eflorescencia e Multi-rotulo ao longo das rondas
    ax = axs[1, 1]
    for e in ("aleatoria", "entropia", "bald", "coreset", "badge"):
        curva = env["por_estrategia"][e]["curva"]
        f = [c["fracao"] * 100 for c in curva]
        multi = [100 * c["multi_frac"] for c in curva]
        ax.plot(f, multi, marker="s", ms=2.2, lw=1.6, ls="--" if e == "aleatoria" else "-", color=CORES[e], label=e)
    ax.axhline(100 * env["multi_rotulo_pool"], ls=":", c="#475569", lw=1.2, label=f"Pool ({100*env['multi_rotulo_pool']:.1f}%)")
    ax.set_title("D. Enviesamento para recortes multi-rótulo (≥2 defeitos) em L", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Rótulos usados (% do pool)")
    ax.set_ylabel("Fração multi-rótulo em L (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")

    fig.suptitle("Classes raras/críticas e enviesamento da aquisição ativa (CODEBRIM)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    destino = C.PAPEL / "figuras" / "fig3_raras_composicao.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"escrito {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
