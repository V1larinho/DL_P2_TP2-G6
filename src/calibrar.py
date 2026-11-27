"""Calibracao de probabilidades (Tabela 3 e Figura de ECE — dono: A5 / PL13).

Combina:
  1. DINOv2 congelado (18 corridas completas x 15 rondas): ECE antes e depois de
     temperature scaling (T* ajustado exclusivamente na validacao).
  2. CNN e ViT com fine-tuning (36 corridas completas): ECE nao calibrado a 5%, 20% e 40%.
  3. Confirmacao GPU (RTX 5060, seed 0 — ambito declarado de 1 seed): temperature
     scaling na validacao para Teto 100%, Aleatoria 20% e subconjunto Ativo 20% (CoreSet r06)
     em CNN e ViT, medindo o ganho de calibracao no teste sem fuga de validacao.

Uso:
  python src/calibrar.py [--sem-ft]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import probe  # noqa: E402
from baseline import ece_macro  # noqa: E402


def _carregar_rondas(raiz: Path, estrategias: list[str], seeds=(0, 1, 2)) -> dict:
    dados = {}
    for e in estrategias:
        for s in seeds:
            p = raiz / e / f"seed{s}" / "rondas.csv"
            if p.exists():
                dados[(e, s)] = pd.read_csv(p)
    return dados


def _resumo_ece_dino(raiz: Path, estrategias: list[str], seeds=(0, 1, 2)) -> tuple[pd.DataFrame, dict]:
    dados = _carregar_rondas(raiz, estrategias, seeds)
    linhas = []
    curvas = {}
    for e in estrategias:
        dfs = [dados[(e, s)] for s in seeds if (e, s) in dados]
        if not dfs:
            continue
        frac = dfs[0]["fracao"].values
        e_antes = np.stack([d["ece"].values for d in dfs])
        e_depois = np.stack([d["ece_calibrado"].values for d in dfs])
        t_vals = np.stack([d["T_val"].values for d in dfs])
        i20 = int(np.argmin(np.abs(frac - 0.20)))
        linhas.append({
            "backbone": "DINOv2 ViT-S/14 (congelado)",
            "estrategia": e,
            "ece_5_antes": round(float(e_antes[:, 0].mean()), 4),
            "ece_5_depois": round(float(e_depois[:, 0].mean()), 4),
            "ece_20_antes": round(float(e_antes[:, i20].mean()), 4),
            "ece_20_depois": round(float(e_depois[:, i20].mean()), 4),
            "ece_40_antes": round(float(e_antes[:, -1].mean()), 4),
            "ece_40_depois": round(float(e_depois[:, -1].mean()), 4),
            "T_20": round(float(t_vals[:, i20].mean()), 3),
            "T_40": round(float(t_vals[:, -1].mean()), 3),
        })
        curvas[e] = {
            "fracao": frac.tolist(),
            "antes": e_antes.mean(0).tolist(),
            "antes_sd": e_antes.std(0).tolist(),
            "depois": e_depois.mean(0).tolist(),
            "depois_sd": e_depois.std(0).tolist(),
            "T_val": t_vals.mean(0).tolist(),
        }
    return pd.DataFrame(linhas), curvas


def _resumo_ece_ft(raiz: Path, titulo: str, estrategias: list[str], seeds=(0, 1, 2)) -> pd.DataFrame:
    dados = _carregar_rondas(raiz, estrategias, seeds)
    linhas = []
    for e in estrategias:
        dfs = [dados[(e, s)] for s in seeds if (e, s) in dados]
        if not dfs:
            continue
        frac = dfs[0]["fracao"].values
        e_antes = np.stack([d["ece"].values for d in dfs])
        i20 = int(np.argmin(np.abs(frac - 0.20)))
        linhas.append({
            "backbone": titulo,
            "estrategia": e,
            "ece_5_antes": round(float(e_antes[:, 0].mean()), 4),
            "ece_20_antes": round(float(e_antes[:, i20].mean()), 4),
            "ece_40_antes": round(float(e_antes[:, -1].mean()), 4),
        })
    return pd.DataFrame(linhas)


def confirmacao_ft_gpu() -> list[dict]:
    """Avalia temperature scaling na GPU (seed 0) para CNN e ViT: Teto 100%, Aleatoria 20%, CoreSet 20%."""
    import torch
    import al_ft

    X, Y, df = al_ft.carregar_imagens(224)
    pool = np.flatnonzero(df.split.values == "train")
    va = np.flatnonzero(df.split.values == "val")
    te = np.flatnonzero(df.split.values == "test")

    lab_aleat_20 = np.load(C.RUNS / "al_porclasse" / "aleatoria" / "seed0" / "lab_r06.npy")
    lab_core_20 = np.load(C.RUNS / "al_porclasse" / "coreset" / "seed0" / "lab_r06.npy")
    condicoes = [
        ("teto_100%", pool),
        ("aleatoria_20%", lab_aleat_20),
        ("coreset_20%_L_r06", lab_core_20),
    ]

    resultados = []
    modelos_dir = C.RAIZ / "modelos"
    modelos_dir.mkdir(exist_ok=True)
    for bb in ("cnn", "vit"):
        for nome_cond, idx_tr in condicoes:
            t0 = time.time()
            rede = al_ft.treinar(bb, X, Y, np.sort(idx_tr), seed=0, dropout=0.0)
            if bb == "cnn" and nome_cond == "teto_100%":
                torch.save({"state_dict": rede.state_dict(), "backbone": bb, "seed": 0}, modelos_dir / "cnn_effb0_s0.pt")
            Fva = al_ft.caracteristicas(rede, X, va)
            Fte = al_ft.caracteristicas(rede, X, te)
            cab = al_ft._cabeca_cpu(rede)
            del rede
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            l_va = probe.logits_de(cab, Fva)
            l_te = probe.logits_de(cab, Fte)
            T = probe.temperatura(l_va, Y[va])
            P_antes = 1.0 / (1.0 + np.exp(-l_te))
            P_depois = 1.0 / (1.0 + np.exp(-l_te / max(float(T), 1e-3)))
            lim = probe.limiares_por_classe(Y[va], 1.0 / (1.0 + np.exp(-l_va)))
            resultados.append({
                "backbone": bb,
                "condicao": nome_cond,
                "seed": 0,
                "n_rotulos": int(len(idx_tr)),
                "T_val": round(float(T), 3),
                "ece_antes": round(float(ece_macro(Y[te], P_antes)), 4),
                "ece_depois": round(float(ece_macro(Y[te], P_depois)), 4),
                "f1_teste": round(float(C.macro_f1(Y[te], P_antes, lim)), 4),
                "segundos": round(time.time() - t0, 1),
            })
            print(
                f"  FT T-scaling {bb}/{nome_cond}: T*={T:.3f}  "
                f"ECE {resultados[-1]['ece_antes']:.4f} -> {resultados[-1]['ece_depois']:.4f}  "
                f"({resultados[-1]['segundos']:.1f}s)",
                flush=True,
            )
    return resultados


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-ft", action="store_true", help="reaproveita runs/calibracao_ft.json se existir")
    a = ap.parse_args(argv)

    estrategias = ["aleatoria", "entropia", "margem", "bald", "coreset", "badge"]
    df_dino, curvas_dino = _resumo_ece_dino(C.RUNS / "al_porclasse", estrategias)
    df_cnn = _resumo_ece_ft(C.RUNS / "al_ft" / "cnn", "CNN (EfficientNet-B0, fine-tune)", estrategias)
    df_vit = _resumo_ece_ft(C.RUNS / "al_ft" / "vit", "Transformer (ViT-S/16, fine-tune)", estrategias)

    cal_ft_path = C.RUNS / "calibracao_ft.json"
    if a.sem_ft and cal_ft_path.exists():
        import json

        ft_conf = json.loads(cal_ft_path.read_text(encoding="utf-8"))["confirmacao_gpu"]
    else:
        print("A correr confirmacao GPU de temperature scaling (CNN + ViT, seed 0)...")
        ft_conf = confirmacao_ft_gpu()
        C.escrever_json({"confirmacao_gpu": ft_conf, "ambito": "seed 0 (validacao -> teste)"}, cal_ft_path)

    # Tabela 3 completa em Markdown e CSV
    df_dino_csv = df_dino.copy()
    df_dino_csv.to_csv(C.PAPEL / "tabelas" / "tabela3_calibracao_completa.csv", index=False)

    md_path = C.PAPEL / "tabelas" / "tabela3_calibracao_completa.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# Tabela 3 — Calibracao (ECE marginal por classe, 10 bins, antes vs depois de Temperature Scaling)\n\n")
        fh.write("## 3A. DINOv2 ViT-S/14 congelado (media das 3 seeds, 18 corridas)\n\n")
        fh.write("| Estrategia | ECE 5% (antes -> depois) | ECE 20% (antes -> depois) | ECE 40% (antes -> depois) | T* (20%) | T* (40%) |\n")
        fh.write("| --- | --- | --- | --- | --- | --- |\n")
        for _, r in df_dino.sort_values("ece_40_depois").iterrows():
            fh.write(
                f"| {r['estrategia']} | {r['ece_5_antes']:.4f} -> {r['ece_5_depois']:.4f} | "
                f"{r['ece_20_antes']:.4f} -> {r['ece_20_depois']:.4f} | "
                f"{r['ece_40_antes']:.4f} -> {r['ece_40_depois']:.4f} | "
                f"{r['T_20']:.3f} | {r['T_40']:.3f} |\n"
            )
        fh.write("\n## 3B. CNN e ViT (ECE nao calibrado nas 3 seeds, 36 corridas)\n\n")
        fh.write("| Backbone | Estrategia | ECE 5% | ECE 20% | ECE 40% |\n")
        fh.write("| --- | --- | --- | --- | --- |\n")
        for _, r in pd.concat([df_cnn, df_vit], ignore_index=True).iterrows():
            fh.write(f"| {r['backbone']} | {r['estrategia']} | {r['ece_5_antes']:.4f} | {r['ece_20_antes']:.4f} | {r['ece_40_antes']:.4f} |\n")

        fh.write("\n## 3C. Confirmacao GPU de Temperature Scaling em CNN e ViT (seed 0; T* ajustado na validacao)\n\n")
        fh.write("| Backbone | Condicao | n rotulos | T* (val) | ECE antes | ECE depois | F1 teste |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for r in ft_conf:
            fh.write(
                f"| {r['backbone']} | {r['condicao']} | {r['n_rotulos']} | {r['T_val']:.3f} | "
                f"{r['ece_antes']:.4f} | {r['ece_depois']:.4f} | {r['f1_teste']:.4f} |\n"
            )

    C.escrever_json(
        {
            "dino_resumo": df_dino.to_dict(orient="records"),
            "dino_curvas": curvas_dino,
            "cnn_ece": df_cnn.to_dict(orient="records"),
            "vit_ece": df_vit.to_dict(orient="records"),
            "ft_confirmacao": ft_conf,
        },
        C.RUNS / "calibracao_resumo.json",
    )

    # Figura dedicada de calibracao
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    cores = {
        "aleatoria": "#111827",
        "entropia": "#2563eb",
        "margem": "#059669",
        "bald": "#dc2626",
        "coreset": "#d97706",
        "badge": "#7c3aed",
    }
    ax0 = axs[0]
    for e in ("aleatoria", "entropia", "bald", "badge", "coreset"):
        c = curvas_dino[e]
        f = np.array(c["fracao"]) * 100
        ax0.plot(f, c["antes"], ls="--", lw=1.4, color=cores[e], alpha=0.65, label=f"{e} (antes)")
        ax0.plot(f, c["depois"], ls="-", marker="o", ms=2.5, lw=1.8, color=cores[e], label=f"{e} (T-scaling)")
    ax0.set_title("DINOv2 — ECE por ronda (antes vs T-scaling)")
    ax0.set_xlabel("Rótulos usados (% do pool)")
    ax0.set_ylabel("ECE marginal (10 bins)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=6.8, ncol=2)

    ax1 = axs[1]
    labels_ft = [f"{r['backbone'].upper()}\n{r['condicao'].replace('_L_r06','')}" for r in ft_conf]
    x = np.arange(len(labels_ft))
    w = 0.36
    ax1.bar(x - w / 2, [r["ece_antes"] for r in ft_conf], width=w, color="#94a3b8", label="Antes (T=1)")
    ax1.bar(x + w / 2, [r["ece_depois"] for r in ft_conf], width=w, color="#2563eb", label="Depois (T* val)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_ft, fontsize=7.5)
    ax1.set_ylabel("ECE marginal no teste")
    ax1.set_title("Confirmação CNN/ViT — Temperature Scaling (seed 0)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig_path = C.PAPEL / "figuras" / "fig_calibracao.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"escrito {md_path} e {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
