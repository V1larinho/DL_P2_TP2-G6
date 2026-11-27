"""Analise de enviesamento, composicao de L, top-10 adquiridos e regra de paragem (A4).

Produz:
  - runs/enviesamento.json (composicao por ronda e estrategia, enriquecimento vs pool,
    multi-rotulo, redundancia intra-imagem, top-10 por estrategia)
  - runs/regra_paragem.json (avaliacao da regra Delta-F1_val < 0.005 em 2 rondas nas 54 corridas)
  - paper/tabelas/tabela2_composicao_raras.md e .csv
  - paper/tabelas/top10_adquiridos.md e .csv

Uso: python src/enviesamento.py
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
from dados import excluir_sem_rotulo  # noqa: E402

ESTRATEGIAS = ["aleatoria", "entropia", "margem", "bald", "coreset", "badge"]


def analisar_composicao(df: pd.DataFrame, Y: np.ndarray, pool: np.ndarray) -> dict:
    """Composicao de L por ronda e estrategia em runs/al_porclasse (3 seeds)."""
    Y_pool = Y[pool]
    prev_pool = {c: float(Y_pool[:, j].mean()) for j, c in enumerate(C.CLASSES)}
    prev_pool_multi = float((Y_pool.sum(1) >= 2).mean())
    grupos_all = df.grupo.values

    por_estrategia = {}
    top10_linhas = []

    for est in ESTRATEGIAS:
        rondas_acc = defaultdict(list)
        dup_rates = []
        # registo de aquisicao por indice: (ronda_em_que_entrou) nas 3 seeds
        adq_por_idx = defaultdict(list)

        for seed in (0, 1, 2):
            pasta = C.RUNS / "al_porclasse" / est / f"seed{seed}"
            rondas_df = pd.read_csv(pasta / "rondas.csv")
            lab_prev = None
            dups_seed = 0
            novos_seed = 0
            for r in range(len(rondas_df)):
                lab = np.load(pasta / f"lab_r{r:02d}.npy")
                Yl = Y[lab]
                frac_cls = {c: float(Yl[:, j].mean()) for j, c in enumerate(C.CLASSES)}
                rondas_acc[r].append({
                    "fracao": float(rondas_df.loc[r, "fracao"]),
                    "n": int(len(lab)),
                    "multi_frac": float((Yl.sum(1) >= 2).mean()),
                    "labels_por_recorte": float(Yl.sum(1).mean()),
                    **{f"frac_{c}": frac_cls[c] for c in C.CLASSES},
                })
                if lab_prev is not None:
                    novos = np.setdiff1d(lab, lab_prev)
                    grupos_ja = set(grupos_all[lab_prev].tolist())
                    for idx_n in novos:
                        adq_por_idx[int(idx_n)].append(r)
                        novos_seed += 1
                        if grupos_all[idx_n] in grupos_ja:
                            dups_seed += 1
                lab_prev = lab
            dup_rates.append(dups_seed / max(1, novos_seed))

        curva_comp = []
        for r in sorted(rondas_acc):
            itens = rondas_acc[r]
            linha = {
                "ronda": r,
                "fracao": round(float(np.mean([x["fracao"] for x in itens])), 4),
                "n": int(round(np.mean([x["n"] for x in itens]))),
                "multi_frac": round(float(np.mean([x["multi_frac"] for x in itens])), 4),
                "labels_por_recorte": round(float(np.mean([x["labels_por_recorte"] for x in itens])), 3),
            }
            for c in C.CLASSES:
                linha[f"frac_{c}"] = round(float(np.mean([x[f"frac_{c}"] for x in itens])), 4)
                linha[f"enriq_{c}"] = round(linha[f"frac_{c}"] / max(1e-9, prev_pool[c]), 3)
            curva_comp.append(linha)

        por_estrategia[est] = {
            "curva": curva_comp,
            "redundancia_mesma_imagem": round(float(np.mean(dup_rates)), 4),
            "redundancia_dp": round(float(np.std(dup_rates)), 4),
        }

        if est != "aleatoria":
            candidatos = []
            for idx_n, rs in adq_por_idx.items():
                lbl = str(df.label.iloc[idx_n])
                n_def = int(Y[idx_n].sum())
                candidatos.append({
                    "estrategia": est,
                    "idx": int(idx_n),
                    "path": str(df.path.iloc[idx_n]),
                    "grupo": str(df.grupo.iloc[idx_n]),
                    "label": lbl,
                    "n_defeitos": n_def,
                    "seeds_presente": len(rs),
                    "ronda_media": round(float(np.mean(rs)), 2),
                })
            candidatos.sort(key=lambda x: (-x["seeds_presente"], x["ronda_media"], x["idx"]))
            for rank, item in enumerate(candidatos[:10], start=1):
                tags = []
                if item["n_defeitos"] >= 2:
                    tags.append("multi-rótulo")
                if "Efflorescence" in item["label"]:
                    tags.append("rara:Eflorescência")
                if "CorrosionStain" in item["label"] or "ExposedBars" in item["label"]:
                    tags.append("crítica")
                if item["label"] == "Background":
                    tags.append("fundo")
                item["rank"] = rank
                item["diagnostico"] = ", ".join(tags) if tags else "defeito simples"
                top10_linhas.append(item)

    return {
        "prevalencia_pool": {c: round(v, 4) for c, v in prev_pool.items()},
        "multi_rotulo_pool": round(prev_pool_multi, 4),
        "por_estrategia": por_estrategia,
        "top10": top10_linhas,
    }


def avaliar_regra_paragem() -> dict:
    """Avalia regra operacional na validacao: parar se Delta-F1_val < 0.005 em 2 rondas seguidas."""
    raizes = [
        ("cnn", C.RUNS / "al_ft" / "cnn"),
        ("vit", C.RUNS / "al_ft" / "vit"),
        ("dino", C.RUNS / "al_porclasse"),
    ]
    resumo = {}
    for bb, pasta in raizes:
        resumo[bb] = {}
        for est in ESTRATEGIAS:
            paragens = []
            f1s_paragem = []
            f1s_final = []
            for seed in (0, 1, 2):
                d = pd.read_csv(pasta / est / f"seed{seed}" / "rondas.csv")
                fv = d["f1_val"].values
                consec = 0
                r_stop = len(d) - 1
                for r in range(1, len(d)):
                    if (fv[r] - fv[r - 1]) < 0.005:
                        consec += 1
                        if consec >= 2:
                            r_stop = r
                            break
                    else:
                        consec = 0
                paragens.append(float(d.loc[r_stop, "fracao"]))
                f1s_paragem.append(float(d.loc[r_stop, "f1_teste"]))
                f1s_final.append(float(d["f1_teste"].iloc[-1]))
            resumo[bb][est] = {
                "fracao_paragem_media": round(float(np.mean(paragens)), 4),
                "f1_teste_na_paragem": round(float(np.mean(f1s_paragem)), 4),
                "f1_teste_a_40pct": round(float(np.mean(f1s_final)), 4),
            }
    return resumo


def main() -> int:
    df = C.carregar("data/splits.csv")
    df, _ = excluir_sem_rotulo(df)
    df = df.reset_index(drop=True)
    Y = C.matriz_rotulos(df)
    pool = np.flatnonzero(df.split.values == "train")

    comp = analisar_composicao(df, Y, pool)
    C.escrever_json(comp, C.RUNS / "enviesamento.json")

    paragem = avaliar_regra_paragem()
    C.escrever_json(paragem, C.RUNS / "regra_paragem.json")

    # Top-10 CSV e MD
    top10_df = pd.DataFrame(comp["top10"])
    top10_csv = C.PAPEL / "tabelas" / "top10_adquiridos.csv"
    top10_df.to_csv(top10_csv, index=False, encoding="utf-8")

    top10_md = C.PAPEL / "tabelas" / "top10_adquiridos.md"
    with open(top10_md, "w", encoding="utf-8") as fh:
        fh.write("# Top-10 recortes mais adquiridos por estrategia ativa (DINOv2, 3 seeds)\n\n")
        for est in ("entropia", "margem", "bald", "coreset", "badge"):
            fh.write(f"## {est}\n\n")
            fh.write("| Rank | Recorte | Grupo | Rotulo(s) | Seeds (n/3) | Ronda media | Diagnostico |\n")
            fh.write("| --- | --- | --- | --- | --- | --- | --- |\n")
            sub = top10_df[top10_df.estrategia == est]
            for _, r in sub.iterrows():
                nome = Path(r["path"]).name
                fh.write(
                    f"| {r['rank']} | `{nome}` | {r['grupo']} | `{r['label']}` | "
                    f"{r['seeds_presente']}/3 | {r['ronda_media']:.2f} | {r['diagnostico']} |\n"
                )
            fh.write("\n")

    # Tabela 2 completa: F1 classes raras/criticas a 20% (3 backbones) + composicao de L a 20%
    pc_cnn = pd.read_csv(C.PAPEL / "tabelas" / "cnn" / "tabela2_por_classe.csv").set_index("estrategia")
    pc_vit = pd.read_csv(C.PAPEL / "tabelas" / "vit" / "tabela2_por_classe.csv").set_index("estrategia")
    pc_dino = pd.read_csv(C.PAPEL / "tabelas" / "dino" / "tabela2_por_classe.csv").set_index("estrategia")

    linhas_t2 = []
    for est in ESTRATEGIAS:
        c20 = comp["por_estrategia"][est]["curva"][6]  # ronda 6 ~ 20%
        linhas_t2.append({
            "estrategia": est,
            "cnn_Effl_20": round(float(pc_cnn.loc[est, "Efflorescence"]), 3),
            "cnn_Corr_20": round(float(pc_cnn.loc[est, "CorrosionStain"]), 3),
            "cnn_ExpB_20": round(float(pc_cnn.loc[est, "ExposedBars"]), 3),
            "vit_Effl_20": round(float(pc_vit.loc[est, "Efflorescence"]), 3),
            "vit_Corr_20": round(float(pc_vit.loc[est, "CorrosionStain"]), 3),
            "vit_ExpB_20": round(float(pc_vit.loc[est, "ExposedBars"]), 3),
            "dino_Effl_20": round(float(pc_dino.loc[est, "Efflorescence"]), 3),
            "dino_Corr_20": round(float(pc_dino.loc[est, "CorrosionStain"]), 3),
            "dino_ExpB_20": round(float(pc_dino.loc[est, "ExposedBars"]), 3),
            "L_pct_Effl_20": round(100 * c20["frac_Efflorescence"], 1),
            "L_pct_Corr_20": round(100 * c20["frac_CorrosionStain"], 1),
            "L_pct_ExpB_20": round(100 * c20["frac_ExposedBars"], 1),
            "L_pct_Bg_20": round(100 * c20["frac_Background"], 1),
            "L_pct_Multi_20": round(100 * c20["multi_frac"], 1),
            "Dup_mesma_img_pct": round(100 * comp["por_estrategia"][est]["redundancia_mesma_imagem"], 1),
        })
    t2_df = pd.DataFrame(linhas_t2)
    t2_csv = C.PAPEL / "tabelas" / "tabela2_composicao_raras.csv"
    t2_df.to_csv(t2_csv, index=False, encoding="utf-8")

    t2_md = C.PAPEL / "tabelas" / "tabela2_composicao_raras.md"
    with open(t2_md, "w", encoding="utf-8") as fh:
        fh.write("# Tabela 2 — Classes raras/criticas a 20% dos rotulos e composicao do conjunto rotulado L\n\n")
        fh.write(
            f"Prevalencia natural no pool (n={len(pool)}): Eflorescencia {100*comp['prevalencia_pool']['Efflorescence']:.1f}%, "
            f"Corrosao {100*comp['prevalencia_pool']['CorrosionStain']:.1f}%, "
            f"Armadura exposta {100*comp['prevalencia_pool']['ExposedBars']:.1f}%, "
            f"Fundo {100*comp['prevalencia_pool']['Background']:.1f}%, "
            f"Multi-rotulo {100*comp['multi_rotulo_pool']:.1f}%.\n\n"
        )
        fh.write("| Estrategia | CNN Effl / Corr / ExpB | ViT Effl / Corr / ExpB | DINO Effl / Corr / ExpB | % Effl em L | % Corr em L | % ExpB em L | % Fundo em L | % Multi em L | % Mesmo grupo |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for _, r in t2_df.iterrows():
            fh.write(
                f"| {r['estrategia']} | "
                f"{r['cnn_Effl_20']:.3f} / {r['cnn_Corr_20']:.3f} / {r['cnn_ExpB_20']:.3f} | "
                f"{r['vit_Effl_20']:.3f} / {r['vit_Corr_20']:.3f} / {r['vit_ExpB_20']:.3f} | "
                f"{r['dino_Effl_20']:.3f} / {r['dino_Corr_20']:.3f} / {r['dino_ExpB_20']:.3f} | "
                f"{r['L_pct_Effl_20']:.1f}% | {r['L_pct_Corr_20']:.1f}% | {r['L_pct_ExpB_20']:.1f}% | "
                f"{r['L_pct_Bg_20']:.1f}% | {r['L_pct_Multi_20']:.1f}% | {r['Dup_mesma_img_pct']:.1f}% |\n"
            )

    print(f"escrito {t2_md}, {top10_md}, runs/enviesamento.json e runs/regra_paragem.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
