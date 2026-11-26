"""Exporta o modelo final para `modelos/cabeca_vits14.pt` (consumido por src/inferencia.py).

Treina a cabeca linear com 100% do treino (o "teto" do protocolo), com os hiperparametros
congelados (`baseline.HIPER`), escolhe limiares por classe e a temperatura na VALIDACAO.
O teste nao e tocado aqui.

Uso: python scripts/exportar_modelo.py [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import comum as C  # noqa: E402
import probe  # noqa: E402
from baseline import HIPER, carregar_caracteristicas  # noqa: E402


def main(seed: int) -> Path:
    import torch

    F, Y, df = carregar_caracteristicas()
    tr = np.flatnonzero(df.split.values == "train")
    va = np.flatnonzero(df.split.values == "val")
    m = probe.treinar(F, Y, tr, seed=seed, **HIPER, dropout=0.0)
    Pv = probe.probabilidades(m, F[va])
    lim = probe.limiares_por_classe(Y[va], Pv)
    T = probe.temperatura(probe.logits_de(m, F[va]), Y[va])
    f1_val = C.macro_f1(Y[va], Pv, lim)

    destino = C.RAIZ / "modelos" / "cabeca_vits14.pt"
    destino.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "cabeca": m.state_dict(),
            "dim": int(F.shape[1]),
            "classes": C.CLASSES,
            "limiares": lim,
            "temperatura": T,
            "extrator": "dinov2_vits14",
            "tamanho": 224,
            "seed": seed,
            "n_treino": int(len(tr)),
            "f1_val": round(f1_val, 4),
            "hiper": HIPER,
            "commit": C.commit_atual(),
        },
        destino,
    )
    print(f"escrito {destino}  n_treino={len(tr)}  F1 val={f1_val:.4f}  T={T:.2f}")
    print("limiares:", {c: round(float(t), 2) for c, t in zip(C.CLASSES, lim)})
    return destino


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
