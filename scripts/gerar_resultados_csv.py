"""Reconstroi integralmente paper/resultados.csv a partir dos artefactos reais em runs/.

Garante o esquema canonico de 21 colunas (UTF-8), sem linhas desalinhadas, cobrindo:
  1. Extracao DINOv2 ViT-S/14 e sanidade k-NN (k=20)
  2. Baselines DINOv2 (teto 100% e L-so 5%)
  3. Corridas historicas DINOv2 (L = classe mais rara, runs/al/)
  4. Emenda 1: tetos CNN e ViT (runs/baseline_ft/) e todas as 54 corridas
     (runs/al_ft/cnn, runs/al_ft/vit, runs/al_porclasse) com todas as rondas.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import comum as C  # noqa: E402

OUTPUT = C.csv_resultados()
COLUNAS = C.CABECALHO_RESULTADOS


def _mtime_str(path: Path) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))


def _carregar_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _adicionar_rondas(linhas: list[dict], pasta_raiz: Path, classificador: str, commit: str, notas: str) -> None:
    if not pasta_raiz.exists():
        return
    for csv_path in sorted(pasta_raiz.glob("*/seed*/rondas.csv")):
        est = csv_path.parents[1].name
        seed = csv_path.parent.name.replace("seed", "")
        meta_path = csv_path.parent / "meta.json"
        data_str = _mtime_str(meta_path if meta_path.exists() else csv_path)
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                linhas.append({
                    "data": data_str,
                    "commit": commit,
                    "classificador": classificador,
                    "estrategia": row.get("estrategia", est),
                    "seed": row.get("seed", seed),
                    "ronda": row.get("ronda", ""),
                    "n_rotulos": row.get("n_rotulos", ""),
                    "fracao": row.get("fracao", ""),
                    "f1_val": row.get("f1_val", ""),
                    "f1_teste": row.get("f1_teste", ""),
                    "ece": row.get("ece", ""),
                    "segundos": row.get("segundos", ""),
                    "notas": notas,
                    "n_candidatos": row.get("n_candidatos", ""),
                    "hash_rotulado": row.get("hash_rotulado", ""),
                    "f1_Background": row.get("f1_Background", ""),
                    "f1_CorrosionStain": row.get("f1_CorrosionStain", ""),
                    "f1_Crack": row.get("f1_Crack", ""),
                    "f1_Efflorescence": row.get("f1_Efflorescence", ""),
                    "f1_ExposedBars": row.get("f1_ExposedBars", ""),
                    "f1_Spallation": row.get("f1_Spallation", ""),
                })


def main() -> int:
    linhas: list[dict] = []
    commit_hist = "9f89717"
    commit_emenda1 = "8cfa54b"

    # 1. Extrator DINOv2
    meta_emb = C.RUNS / "emb_vits14_meta.json"
    if meta_emb.exists():
        m = _carregar_json(meta_emb)
        linhas.append({
            "data": _mtime_str(meta_emb),
            "commit": commit_hist,
            "classificador": "extrator",
            "estrategia": "extracao",
            "n_rotulos": m.get("n", 7677),
            "fracao": 1.0,
            "segundos": m.get("segundos", 475.1),
            "notas": f"DINOv2 ViT-S/14 CLS normalizado L2; {m.get('n', 7677)}x{m.get('dim', 384)}",
        })

    # 2. Sanidade k-NN (valor registado no protocolo / scripts/sanidade_knn.py)
    linhas.append({
        "data": "2026-10-27 19:10",
        "commit": commit_hist,
        "classificador": "knn_k20",
        "estrategia": "sanidade",
        "seed": 0,
        "ronda": 0,
        "n_rotulos": 6438,
        "fracao": 1.0,
        "f1_val": 0.7000,
        "notas": "k-NN k=20 cosseno na validacao; acaso 0.2551",
    })

    # 3. Baselines DINOv2 (teto e L-so)
    for p in sorted((C.RUNS / "baseline").glob("*.json")):
        d = _carregar_json(p)
        pc = d.get("f1_por_classe", {})
        linhas.append({
            "data": _mtime_str(p),
            "commit": commit_hist,
            "classificador": "dinov2_vits14_linear",
            "estrategia": d["nome"],
            "seed": d["seed"],
            "ronda": 0,
            "n_rotulos": d["n_rotulos"],
            "fracao": round(float(d["fracao_pool"]), 4),
            "f1_val": d["f1_val"],
            "f1_teste": d["f1_teste"],
            "ece": d["ece_macro"],
            "segundos": d["segundos"],
            "notas": f"baseline DINOv2 ({d['nome']}); T*={d.get('temperatura')}",
            **{f"f1_{c}": pc.get(c, "") for c in C.CLASSES},
        })

    # 4. Historico DINOv2 (27/10, L = classe mais rara)
    _adicionar_rondas(linhas, C.RUNS / "al", "dinov2_vits14_linear_raro", commit_hist, "L=classe_mais_rara")

    # 5. Tetos fine-tuning Emenda 1 (CNN e ViT)
    for bb, clf in [("cnn", "cnn_efficientnet_b0_ft"), ("vit", "vit_s16_ft")]:
        for p in sorted((C.RUNS / "baseline_ft" / bb).glob("teto_s*.json")):
            d = _carregar_json(p)
            linhas.append({
                "data": _mtime_str(p),
                "commit": commit_emenda1,
                "classificador": clf,
                "estrategia": "teto",
                "seed": d["seed"],
                "ronda": 0,
                "n_rotulos": d["n"],
                "fracao": 1.0,
                "f1_val": round(float(d["f1_val"]), 4),
                "f1_teste": round(float(d["f1_teste"]), 4),
                "ece": round(float(d["ece"]), 4),
                "segundos": d["segundos"],
                "notas": f"Emenda 1 teto 100% ({bb})",
            })

    # 6. Emenda 1 — 54 corridas (CNN, ViT, DINOv2 L=por_classe)
    _adicionar_rondas(linhas, C.RUNS / "al_ft" / "cnn", "cnn_efficientnet_b0_ft", commit_emenda1, "Emenda 1 L=por_classe")
    _adicionar_rondas(linhas, C.RUNS / "al_ft" / "vit", "vit_s16_ft", commit_emenda1, "Emenda 1 L=por_classe")
    _adicionar_rondas(linhas, C.RUNS / "al_porclasse", "dinov2_vits14_linear", commit_emenda1, "Emenda 1 L=por_classe")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS, extrasaction="ignore")
        writer.writeheader()
        for row in linhas:
            writer.writerow({c: row.get(c, "") for c in COLUNAS})

    print(f"[OK] {OUTPUT} — {len(linhas)} linhas escritas (21 colunas).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
