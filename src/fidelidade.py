"""Fidelidade das explicacoes (PL13 §2.3): SHAP vs Grad-CAM vs mapa aleatorio.

Modelo: CNN EfficientNet-B0 (teto, seed 0, `modelos/cnn_effb0_s0.pt`).
Imagens: 10 recortes do TESTE, 2 por classe de defeito, escolhidos com probabilidade
mais proxima de 0,8 na classe verdadeira (positivos nao saturados; com p~1,0 a curva
de delecao quase nao reage) — a explicacao refere-se
sempre a essa classe.

Para cada imagem calcula-se a curva de delecao (10 passos; os pixeis mais importantes
segundo o mapa sao substituidos pela cor media da imagem) e a area sob a curva
(AUC normalizada em [0, 1]; menor = mais fiel). O mapa aleatorio e a referencia:
um metodo so e util se apagar primeiro o que importa baixar a probabilidade mais
depressa do que apagar pixeis ao acaso.

Saidas:
  runs/fidelidade.json
  paper/tabelas/tabela_fidelidade.md
  paper/figuras/fig_delecao.png

Uso: python src/fidelidade.py [--max-evals 500] [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import al_ft  # noqa: E402
import comum as C  # noqa: E402
from xai import _carregar_ou_treinar_cnn, grad_cam_cnn  # noqa: E402

DEFEITOS = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "CorrosionStain"]


@torch.no_grad()
def prever_hwc(rede, imgs_hwc: np.ndarray, batch: int = 50) -> np.ndarray:
    """imgs (N, H, W, 3) em [0, 255] (float ou uint8) -> probabilidades sigmoid (N, C)."""
    disp = next(rede.parameters()).device
    saida = []
    for i in range(0, len(imgs_hwc), batch):
        xb = np.clip(np.asarray(imgs_hwc[i : i + batch]), 0, 255).astype(np.uint8).transpose(0, 3, 1, 2)
        saida.append(torch.sigmoid(rede(torch.from_numpy(np.ascontiguousarray(xb)).to(disp))).cpu().numpy())
    return np.concatenate(saida)


def escolher_imagens(rede, X, Y, df, por_classe: int = 2) -> list[tuple[int, int]]:
    te = np.flatnonzero(df.split.values == "test")
    P = prever_hwc(rede, np.asarray(X[te]).transpose(0, 2, 3, 1))
    escolha, usados = [], set()
    for nome in DEFEITOS:
        c = C.CLASSES.index(nome)
        cand = [(P[k, c], int(te[k])) for k in range(len(te)) if Y[te[k], c] == 1 and int(te[k]) not in usados]
        for _, idx in sorted(cand, key=lambda t: abs(t[0] - 0.8))[:por_classe]:  # evita sigmoide saturada
            escolha.append((idx, c))
            usados.add(idx)
    return escolha


def curva_delecao(rede, img_hwc: np.ndarray, mapa: np.ndarray, classe: int, passos: int = 10) -> np.ndarray:
    ordem = np.argsort(mapa.ravel())[::-1]  # mais importante primeiro
    x, base = img_hwc.astype(np.float32).copy(), img_hwc.reshape(-1, 3).mean(0)
    n = len(ordem) // passos
    lote = []
    for k in range(passos + 1):
        lote.append(x.copy())
        if k < passos:
            x[np.unravel_index(ordem[k * n : (k + 1) * n], mapa.shape)] = base
    return prever_hwc(rede, np.stack(lote))[:, classe]


def auc(curva: np.ndarray) -> float:
    """Area sob a curva normalizada pelo eixo x (fracao apagada em [0, 1])."""
    return float(np.trapezoid(curva, dx=1.0 / (len(curva) - 1)))


def mapa_shap(rede, img_hwc: np.ndarray, classe: int, max_evals: int) -> np.ndarray:
    import shap

    f = lambda Z: prever_hwc(rede, Z)[:, classe : classe + 1]  # noqa: E731
    masker = shap.maskers.Image("blur(32,32)", img_hwc.shape)
    explainer = shap.Explainer(f, masker, output_names=[C.CLASSES[classe]])
    sv = explainer(img_hwc[None].astype(np.float32), max_evals=max_evals, batch_size=50, silent=True)
    return np.abs(sv.values[0, ..., 0].sum(axis=-1))  # soma dos canais, valor absoluto -> (H, W)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-evals", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    X, Y, df = al_ft.carregar_imagens(224)
    rede = _carregar_ou_treinar_cnn(X, Y, df)
    escolha = escolher_imagens(rede, X, Y, df)

    linhas, curvas, mapas = [], {"gradcam": [], "shap": [], "aleatorio": []}, []
    t0 = time.time()
    for idx, c in escolha:
        img = np.asarray(X[idx]).transpose(1, 2, 0)  # HWC uint8
        m_cam, _ = grad_cam_cnn(rede, np.asarray(X[idx]), c)
        m_shap = mapa_shap(rede, img, c, a.max_evals)
        m_rand = rng.random(m_cam.shape).astype(np.float32)
        linha = {"idx": idx, "path": str(df.path.iloc[idx]), "classe": C.CLASSES[c]}
        for nome, m in (("gradcam", m_cam), ("shap", m_shap), ("aleatorio", m_rand)):
            cv = curva_delecao(rede, img, m, c)
            curvas[nome].append(cv.tolist())
            linha[f"auc_{nome}"] = round(auc(cv), 4)
        linha["p_original"] = round(float(curvas["gradcam"][-1][0]), 4)
        linhas.append(linha)
        mapas.append((img, m_cam, m_shap))
        print(f"  {Path(linha['path']).name:28s} {linha['classe']:15s} p={linha['p_original']:.3f}  "
              f"AUC cam={linha['auc_gradcam']:.3f} shap={linha['auc_shap']:.3f} rand={linha['auc_aleatorio']:.3f}",
              flush=True)

    resumo = {}
    for nome in curvas:
        v = np.array([l[f"auc_{nome}"] for l in linhas])
        resumo[nome] = {"media": round(float(v.mean()), 4), "dp": round(float(v.std(ddof=1)), 4)}
    for nome in ("gradcam", "shap"):
        d = np.array([l["auc_aleatorio"] - l[f"auc_{nome}"] for l in linhas])
        resumo[nome]["vence_aleatorio_em"] = int((d > 0).sum())
        # IC 95% bootstrap da diferenca media emparelhada (aleatorio - metodo), por imagem
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        resumo[nome]["dif_vs_aleatorio"] = round(float(d.mean()), 4)
        resumo[nome]["ic95_dif"] = [round(float(q), 4) for q in np.percentile(bs, [2.5, 97.5])]

    C.escrever_json({"modelo": "cnn_effb0_s0 (teto)", "max_evals": a.max_evals, "seed": a.seed,
                     "segundos": round(time.time() - t0, 1), "resumo": resumo, "imagens": linhas,
                     "curvas": curvas}, C.RUNS / "fidelidade.json")

    md = C.PAPEL / "tabelas" / "tabela_fidelidade.md"
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("# Tabela — Fidelidade das explicacoes (curva de delecao, CNN EfficientNet-B0 teto, seed 0)\n\n")
        fh.write(f"10 recortes de teste (2 por classe de defeito, positivos com p mais proxima de 0,8); 10 passos; "
                 f"pixeis substituidos pela cor media; SHAP Partition com mascara blur(32,32), max_evals={a.max_evals}. "
                 "AUC normalizada: menor = mais fiel. Diferenca = AUC(aleatorio) - AUC(mapa), IC 95% bootstrap por imagem.\n\n")
        fh.write("| Mapa | AUC media (dp) | Melhor do que o aleatorio? | Dif. vs aleatorio [IC 95%] | Imagens em que vence |\n")
        fh.write("| --- | --- | --- | --- | --- |\n")
        for nome, rot in (("gradcam", "Grad-CAM"), ("shap", "SHAP"), ("aleatorio", "Aleatorio")):
            r = resumo[nome]
            if nome == "aleatorio":
                fh.write(f"| {rot} | {r['media']:.3f} ({r['dp']:.3f}) | — | — | — |\n")
                continue
            sig = "Sim" if r["ic95_dif"][0] > 0 else ("Nao" if r["ic95_dif"][1] < 0 else "Inconclusivo (IC inclui 0)")
            fh.write(f"| {rot} | {r['media']:.3f} ({r['dp']:.3f}) | {sig} | {r['dif_vs_aleatorio']:+.3f} "
                     f"[{r['ic95_dif'][0]:+.3f}; {r['ic95_dif'][1]:+.3f}] | {r['vence_aleatorio_em']}/10 |\n")
        fh.write("\n## Por imagem\n\n| Recorte | Classe | p original | AUC Grad-CAM | AUC SHAP | AUC aleatorio |\n| --- | --- | --- | --- | --- | --- |\n")
        for l in linhas:
            fh.write(f"| {Path(l['path']).name} | {l['classe']} | {l['p_original']:.3f} | {l['auc_gradcam']:.3f} | "
                     f"{l['auc_shap']:.3f} | {l['auc_aleatorio']:.3f} |\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 4.2), dpi=200)
    ax = fig.add_subplot(1, 4, 1)
    xs = np.linspace(0, 100, 11)
    for nome, rot, cor in (("gradcam", "Grad-CAM", "#b45309"), ("shap", "SHAP", "#0f766e"), ("aleatorio", "Aleatório", "#6b7280")):
        cv = np.array(curvas[nome])
        ax.plot(xs, cv.mean(0), color=cor, lw=2, label=f"{rot} (AUC {resumo[nome]['media']:.2f})")
        ax.fill_between(xs, cv.mean(0) - cv.std(0), cv.mean(0) + cv.std(0), color=cor, alpha=0.12)
    ax.set_xlabel("Píxeis apagados (%)")
    ax.set_ylabel("Probabilidade da classe")
    ax.set_title("Curva de deleção (média, 10 imagens)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    img, m_cam, m_shap = mapas[0]
    for k, (titulo, m) in enumerate((("Recorte", None), ("Grad-CAM", m_cam), ("|SHAP|", m_shap))):
        axk = fig.add_subplot(1, 4, k + 2)
        axk.imshow(img)
        if m is not None:
            axk.imshow(m, cmap="inferno", alpha=0.55)
        axk.set_title(f"{titulo} — {linhas[0]['classe']}" if m is None else titulo, fontsize=9)
        axk.axis("off")
    fig.tight_layout()
    fig.savefig(C.PAPEL / "figuras" / "fig_delecao.png")
    plt.close(fig)
    print(f"escrito {md}, runs/fidelidade.json e paper/figuras/fig_delecao.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
