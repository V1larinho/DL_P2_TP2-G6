"""Verificacao do PL10: probabilidades da aplicacao == probabilidades do pipeline de treino.

Para N imagens de VALIDACAO compara:
  (a) caminho da app:   imagem -> inferencia.Classificador.prever()  (le o ficheiro, transforma, extrai)
  (b) caminho do treino: embedding guardado em runs/emb_vits14.npy -> cabeca (o que baseline.py/al.py usam)
Criterio do PL10: diferenca maxima < 1e-5. Tambem mede o tempo por pedido (o modelo nao
e recarregado: o 1.o pedido paga o aquecimento, os seguintes sao estaveis).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import comum as C  # noqa: E402
from baseline import carregar_caracteristicas  # noqa: E402
import inferencia  # noqa: E402


def main(n: int = 5, seed: int = 0) -> int:
    F, Y, df = carregar_caracteristicas()
    va = np.flatnonzero(df.split.values == "val")
    escolha = np.random.default_rng(seed).choice(va, n, replace=False)

    t0 = time.time()
    modelo = inferencia.carregar_modelo()
    print(f"modelo carregado uma vez em {time.time() - t0:.1f}s  (f1_val do artefacto = {modelo.meta.get('f1_val')})")

    piores, tempos = [], []
    for i in escolha:
        caminho = C.caminho_imagem(df.path.iloc[i])
        t = time.time()
        p_app = inferencia.prever(modelo, caminho)
        tempos.append(time.time() - t)
        p_treino = modelo.prever_de_embedding(F[i])
        d = float(np.abs(p_app - p_treino).max())
        dz = float(np.abs(modelo.embedding(caminho) - F[i]).max())
        piores.append(d)
        print(f"  {Path(df.path.iloc[i]).name:<40} max|dp|={d:.2e}  max|dz|={dz:.2e}  {tempos[-1]*1000:.0f} ms  "
              f"prev={modelo.decidir(p_app)}  real={[c for c, y in zip(C.CLASSES, Y[i]) if y]}")

    # Mesmo ficheiro por array numpy (o que o gr.Image(type='numpy') entrega)
    from PIL import Image

    arr = np.asarray(Image.open(C.caminho_imagem(df.path.iloc[escolha[0]])).convert("RGB"))
    d_np = float(np.abs(inferencia.prever(modelo, arr) - modelo.prever_de_embedding(F[escolha[0]])).max())
    print(f"entrada como ndarray (gr.Image numpy): max|dp|={d_np:.2e}")

    print(f"\npior diferenca: {max(piores):.2e}  (criterio < 1e-5)  ->  {'OK' if max(piores) < 1e-5 and d_np < 1e-5 else 'FALHA'}")
    print(f"tempo por pedido: 1.o {tempos[0]*1000:.0f} ms, restantes mediana {np.median(tempos[1:])*1000:.0f} ms")
    return 0 if max(piores) < 1e-5 and d_np < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
