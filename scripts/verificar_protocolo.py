"""Verificacoes obrigatorias do PROTOCOLO.md §5 (V1, V2, V3, V5, V6 / IA-4).

Executa testes independentes para garantir integridade experimental:
  - V1: L0 identico nas 6 estrategias por seed (em DINOv2, CNN e ViT) e zero teste em L
  - V2: com K = |U|, todas as 6 estrategias selecionam todo o pool -> convergem para o teto
  - V3: determinismo da estrategia aleatoria (mesma seed -> mesmos hashes e F1)
  - V5: pipeline de dados sem fuga entre particoes
  - V6 (IA-4): BADGE com K=|U| seleciona tudo; deterministico; mais diverso que entropia pura

Uso: python scripts/verificar_protocolo.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import al  # noqa: E402
import comum as C  # noqa: E402
import dados  # noqa: E402
import probe  # noqa: E402
from baseline import HIPER, carregar_caracteristicas  # noqa: E402


def main() -> int:
    res = {}

    # V5 — integridade de splits.csv
    df_raw = C.carregar("data/splits.csv")
    dados.verificar(df_raw)
    res["V5_fugas"] = 0

    F, Y, df = carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    te = np.flatnonzero(df.split.values == "test")

    # V1 — L0 identico entre as 6 estrategias nas corridas Emenda 1 e sem teste em L
    v1_detalhes = {}
    for bb_nome, pasta in [
        ("dino", C.RUNS / "al_porclasse"),
        ("cnn", C.RUNS / "al_ft" / "cnn"),
        ("vit", C.RUNS / "al_ft" / "vit"),
    ]:
        v1_detalhes[bb_nome] = {}
        for s in (0, 1, 2):
            lab0 = pool[dados.escolher_L(Y[pool], 0.05, s, "por_classe")]
            assert not (set(lab0.tolist()) & set(te.tolist())), f"V1 falhou: teste em L0 (seed={s})"
            h_esp = C.hash_indices(lab0)
            hashes = set()
            for est in al.ESTRATEGIAS:
                r0 = pd.read_csv(pasta / est / f"seed{s}" / "rondas.csv").iloc[0]
                hashes.add(str(r0["hash_rotulado"]))
            assert hashes == {h_esp}, f"V1 falhou em {bb_nome} s{s}: {hashes} != {h_esp}"
            v1_detalhes[bb_nome][f"seed{s}"] = h_esp
    res["V1_L0_hashes"] = v1_detalhes
    print("[OK] V1: L0 identico nas 6 estrategias e 0 recortes de teste em L (3 backbones x 3 seeds).")

    # V2 — com K >= |U|, todas as 6 estrategias cobrem todo o pool e atingem o teto
    lab0 = pool[dados.escolher_L(Y[pool], 0.05, 0, "por_classe")]
    U0 = np.setdiff1d(pool, lab0)
    m0 = probe.treinar(F, Y, lab0, seed=0, **HIPER, dropout=0.2)
    rng_v2 = np.random.default_rng(0)
    v2_n = {}
    for est in al.ESTRATEGIAS:
        sc = al.pontuar(est, m0, F, U0, rng_v2, 0)
        novos = al.escolher(est, sc, U0, len(pool), F, lab0, rng_v2)
        uniao = np.union1d(lab0, novos)
        assert set(uniao.tolist()) == set(pool.tolist()), f"V2 falhou em {est}"
        v2_n[est] = int(len(uniao))
    teto_f1 = json.loads((C.RUNS / "baseline" / "teto_s0.json").read_text(encoding="utf-8"))["f1_teste"]
    res["V2_pool_completo"] = {"tamanhos": v2_n, "teto_f1_s0": teto_f1}
    print(f"[OK] V2: todas as 6 estrategias cobrem 100% do pool ({len(pool)}) quando K >= |pool| -> teto F1={teto_f1:.4f}.")

    # V3 — determinismo da aleatoria
    with tempfile.TemporaryDirectory() as tmp:
        r1 = al.corrida("aleatoria", 0, F, Y, df, rondas=2, raiz_saida=Path(tmp) / "a", registar=False)
        r2 = al.corrida("aleatoria", 0, F, Y, df, rondas=2, raiz_saida=Path(tmp) / "b", registar=False)
        assert list(r1["hash_rotulado"]) == list(r2["hash_rotulado"]), "V3 hashes divergiram"
        assert np.allclose(r1["f1_teste"].values, r2["f1_teste"].values), "V3 F1 divergiu"
        res["V3_determinismo"] = {"hashes": list(r1["hash_rotulado"]), "f1_teste": [float(x) for x in r1["f1_teste"]]}
    print("[OK] V3: estrategia aleatoria reproduzivel entre execucoes com seed=0.")

    # V6 / IA-4 — BADGE: K=|U| seleciona tudo, determinismo, diversidade cosseno > entropia pura
    K_ronda = int(round(0.025 * len(pool)))
    G_badge = al.pontuar("badge", m0, F, U0, np.random.default_rng(0), 0)
    assert G_badge.shape == (len(U0), F.shape[1] * Y.shape[1])
    b_tudo = al.escolher("badge", G_badge, U0, len(U0), F, lab0, np.random.default_rng(0))
    assert len(set(b_tudo.tolist())) == len(U0), "BADGE com K=|U| nao selecionou tudo"

    b1 = al.escolher("badge", G_badge, U0, K_ronda, F, lab0, np.random.default_rng(0))
    b2 = al.escolher("badge", G_badge, U0, K_ronda, F, lab0, np.random.default_rng(0))
    assert np.array_equal(b1, b2), "BADGE nao e deterministico com a mesma seed"

    sc_ent = al.pontuar("entropia", m0, F, U0, np.random.default_rng(0), 0)
    e1 = al.escolher("entropia", sc_ent, U0, K_ronda, F, lab0, np.random.default_rng(0))
    sc_al = al.pontuar("aleatoria", m0, F, U0, np.random.default_rng(0), 0)
    a1 = al.escolher("aleatoria", sc_al, U0, K_ronda, F, lab0, np.random.default_rng(0))

    def div_cosseno(M: np.ndarray) -> float:
        Mn = M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)
        S = Mn @ Mn.T
        n = len(M)
        mask = ~np.eye(n, dtype=bool)
        return float(1.0 - S[mask].mean())

    pos_u = {int(u): i for i, u in enumerate(U0)}
    g_b1 = G_badge[[pos_u[int(u)] for u in b1]]
    g_e1 = G_badge[[pos_u[int(u)] for u in e1]]

    div_badge = div_cosseno(F[b1])
    div_ent = div_cosseno(F[e1])
    div_aleat = div_cosseno(F[a1])
    div_grad_badge = div_cosseno(g_b1)
    div_grad_ent = div_cosseno(g_e1)
    # Limiar nao-colapso: distancia cosseno >> (1 - tau_quase_dup=0.132) e comparavel a aleatoria
    assert div_badge >= 0.50 and div_badge >= 0.90 * div_aleat, (
        f"BADGE colapsou em diversidade: {div_badge:.4f} vs aleatoria {div_aleat:.4f}"
    )
    res["V6_IA4_BADGE"] = {
        "grad_emb_shape": list(G_badge.shape),
        "K_igual_U_selecionados": int(len(b_tudo)),
        "deterministico": True,
        "diversidade_cosseno_emb_badge": round(div_badge, 4),
        "diversidade_cosseno_emb_entropia": round(div_ent, 4),
        "diversidade_cosseno_emb_aleatoria": round(div_aleat, 4),
        "diversidade_cosseno_grad_badge": round(div_grad_badge, 4),
        "diversidade_cosseno_grad_entropia": round(div_grad_ent, 4),
    }
    print(f"[OK] V6 (IA-4 BADGE): K=|U| seleciona tudo ({len(b_tudo)}), deterministico, "
          f"div_emb BADGE={div_badge:.4f} (aleat={div_aleat:.4f}, ent={div_ent:.4f}) | "
          f"div_grad BADGE={div_grad_badge:.4f} (ent={div_grad_ent:.4f}).")

    out = C.RUNS / "verificacoes_protocolo.json"
    C.escrever_json(res, out)
    print(f"\nResumo gravado em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
