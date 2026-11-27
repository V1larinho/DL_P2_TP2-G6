"""Figura 1 — Diagrama vetorial do ciclo de Active Learning pool-based e 3 backbones (300 DPI + SVG)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
import comum as C  # noqa: E402


def _caixa(ax, x, y, w, h, titulo, texto, cor_fundo="#eff6ff", cor_borda="#1d4ed8"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=cor_fundo, edgecolor=cor_borda, linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, titulo, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.text(x + w / 2, y + h * 0.30, texto, ha="center", va="center", fontsize=7.8, color="#334155")


def _seta(ax, x1, y1, x2, y2, label="", rad=0.0, dx_lbl=0.0, dy_lbl=0.025):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linewidth=1.5, color="#334155",
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2 + dx_lbl, (y1 + y2) / 2 + dy_lbl, label,
                ha="center", va="center", fontsize=7.6, color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def main() -> int:
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Ciclo Experimental de Active Learning Pool-Based (CODEBRIM · Emenda 1)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a")

    # Caixas principais do ciclo
    _caixa(ax, 0.04, 0.56, 0.21, 0.26,
           "1. Conjunto Rotulado L",
           "L0 = 5% por classe (~315 recortes)\n+ K = 2,5% (161) por ronda\nOrçamento: 5% → 40% (14 rondas)",
           "#ecfeff", "#0e7490")

    _caixa(ax, 0.37, 0.56, 0.26, 0.26,
           "2. Treino (3 Backbones)",
           "• CNN EfficientNet-B0 (fine-tune)\n• ViT-S/16 (fine-tune)\n• DINOv2 ViT-S/14 (congelado + linear)",
           "#eff6ff", "#1d4ed8")

    _caixa(ax, 0.75, 0.56, 0.21, 0.26,
           "3. Inferência em U",
           "Pool não rotulado (6 438 − |L|)\nExtração de probs p(x) e h(x)\nLimiares & T* só na validação (611)",
           "#f5f3ff", "#6d28d9")

    _caixa(ax, 0.56, 0.14, 0.28, 0.24,
           "4. Aquisição (6 Estratégias)",
           "Aleatória · Entropia · Margem\nBALD (MC-Dropout T=10)\nCoreSet (k-center) · BADGE (grad+km++)",
           "#fff7ed", "#c2410c")

    _caixa(ax, 0.16, 0.14, 0.26, 0.24,
           "5. Oráculo / Assistente",
           "Simulação: revela Y[novos] do CODEBRIM\nApp Gradio: humano anota fila K\n(previsão oculta anti-ancoragem)",
           "#f0fdf4", "#15803d")

    _caixa(ax, 0.37, 0.43, 0.26, 0.08,
           "Teste Congelado (628 · 135 imagens)",
           "Macro-F1, ALC, F1 raras, ECE, Grad-CAM/t-SNE",
           "#fef2f2", "#b91c1c")

    # Setas do ciclo
    _seta(ax, 0.25, 0.69, 0.37, 0.69, "re-treino de raiz", dy_lbl=0.04)
    _seta(ax, 0.63, 0.69, 0.75, 0.69, "h(x), logits", dy_lbl=0.04)
    _seta(ax, 0.855, 0.56, 0.74, 0.38, "seleciona K", rad=-0.12, dx_lbl=0.07)
    _seta(ax, 0.56, 0.26, 0.42, 0.26, "fila ordenada", dy_lbl=0.04)
    _seta(ax, 0.26, 0.38, 0.145, 0.56, "L ← L ∪ novos", rad=-0.12, dx_lbl=-0.07)
    _seta(ax, 0.50, 0.56, 0.50, 0.51, "", rad=0.0)

    out_png = C.PAPEL / "figuras" / "fig1_ciclo_al.png"
    out_svg = C.PAPEL / "figuras" / "fig1_ciclo_al.svg"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"escrito {out_png} e {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
