"""Tabela de incerteza e calibracao no formato da PL13 §2.2 (DINOv2 congelado, modelo da app).

Baseline = AL aleatorio a 20% dos rotulos; metodo avancado = BALD a 20% (ronda r06),
seeds 0, 1, 2, usando os conjuntos rotulados guardados em runs/al_porclasse/<est>/seed<s>/lab_r06.npy.

Para cada (estrategia, seed):
  - cabeca linear re-treinada com os hiperparametros do AL (verifica-se que reproduz P_r06 guardado);
  - T* por minimizacao da BCE na VALIDACAO, aplicado ao TESTE;
  - limiares por classe escolhidos na validacao; depois do T-scaling o limiar e transformado
    (sigmoid(logit(lim)/T)), pelo que as decisoes — e a acuracia — nao mudam;
  - acuracia por rotulo (Hamming) e macro-F1 no teste; ECE marginal (10 bins) antes/depois;
  - acuracia com cobertura de 80%: mantem-se os 80% de recortes com maior confianca media
    por rotulo, mean_c max(p_c, 1 - p_c), com probabilidades calibradas.

Incerteza: MC Dropout (T=30) na cabeca BALD (treinada com dropout 0,2) e ensemble das 3 seeds;
reporta-se a correlacao entre desvio-padrao preditivo e erro por recorte.

Saidas: paper/tabelas/tabela_calibracao_pl13.md, runs/calibracao_pl13.json
Uso: python src/calibracao_pl13.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import probe  # noqa: E402
from baseline import HIPER, carregar_caracteristicas, ece_macro  # noqa: E402

RONDA, SEEDS = 6, (0, 1, 2)
ESTRATEGIAS = {"aleatoria": "Baseline (AL aleatorio, 20%)", "bald": "Metodo avancado (BALD, 20%)"}


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def metricas(Yt, P, lim):
    pred = (P >= lim).astype(int)
    acc = float((pred == Yt).mean())
    f1 = float(C.macro_f1(Yt, P, lim))
    return acc, f1, pred


def cobertura(Yt, P, pred, frac=0.8):
    conf = np.maximum(P, 1 - P).mean(1)
    k = int(round(frac * len(conf)))
    manter = np.argsort(-conf)[:k]
    return float((pred[manter] == Yt[manter]).mean())


def main() -> int:
    F, Y, df = carregar_caracteristicas()
    va = np.flatnonzero(df.split.values == "val")
    te = np.flatnonzero(df.split.values == "test")
    res, ens = {}, {}
    for est in ESTRATEGIAS:
        res[est], ens[est] = [], []
        for s in SEEDS:
            pasta = C.RUNS / "al_porclasse" / est / f"seed{s}"
            lab = np.load(pasta / f"lab_r{RONDA:02d}.npy")
            drop = 0.2 if est == "bald" else 0.0
            cab = probe.treinar(F, Y, np.sort(lab), seed=s * 100 + RONDA, **HIPER, dropout=drop)
            lv, lt = probe.logits_de(cab, F[va]), probe.logits_de(cab, F[te])
            # verificacao: reproduz as probabilidades guardadas pelo AL (quando existem para o teste)
            guard = pasta / f"P_r{RONDA:02d}.npy"
            repro = None
            if guard.exists():
                Pg = np.load(guard)
                if Pg.shape == lt.shape:
                    repro = float(np.abs(Pg - sig(lt)).max())
            T = probe.temperatura(lv, Y[va])
            lim = probe.limiares_por_classe(Y[va], sig(lv))
            lim_T = sig(logit(lim) / T)
            P0, P1 = sig(lt), sig(lt / T)
            acc0, f10, pred0 = metricas(Y[te], P0, lim)
            acc1, f11, pred1 = metricas(Y[te], P1, lim_T)
            assert (pred0 == pred1).all(), "T-scaling alterou decisoes"
            linha = {
                "seed": s, "n_rotulos": int(len(lab)), "T": float(T), "acc": acc0, "macro_f1": f10,
                "acc_depois": acc1, "ece_antes": ece_macro(Y[te], P0), "ece_depois": ece_macro(Y[te], P1),
                "acc_cobertura80": cobertura(Y[te], P1, pred1), "repro_max_abs": repro,
            }
            if est == "bald":  # MC Dropout na cabeca com dropout
                Pmc = probe.probabilidades_mc(cab, F[te], T=30)
                dp = Pmc.std(0).mean(1)
                erro = (pred1 != Y[te]).mean(1)
                linha["mc_dp_medio"] = float(dp.mean())
                linha["corr_dp_erro"] = float(np.corrcoef(dp, erro)[0, 1])
            res[est].append(linha)
            ens[est].append(P1)
            print(f"  {est:9s} s{s}: T*={T:.3f} acc={acc0:.4f} F1={f10:.4f} ECE {linha['ece_antes']:.4f}->"
                  f"{linha['ece_depois']:.4f} acc@80%={linha['acc_cobertura80']:.4f} repro={repro}", flush=True)

    # ensemble das 3 seeds: desvio-padrao entre membros como incerteza
    for est in ESTRATEGIAS:
        Pe = np.stack(ens[est])
        dp = Pe.std(0).mean(1)
        lim = np.full(Y.shape[1], 0.5)
        erro = ((Pe.mean(0) >= lim) != Y[te]).mean(1)
        res[est + "_ensemble"] = {"dp_medio": float(dp.mean()), "corr_dp_erro": float(np.corrcoef(dp, erro)[0, 1])}

    C.escrever_json(res, C.RUNS / "calibracao_pl13.json")

    def m(est, k):
        v = np.array([r[k] for r in res[est]])
        return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"

    md = C.PAPEL / "tabelas" / "tabela_calibracao_pl13.md"
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("# Tabela — Incerteza e calibracao (formato PL13; DINOv2 ViT-S/14 congelado, 20% dos rotulos)\n\n")
        fh.write("Media ± dp nas 3 seeds. T* ajustado na validacao e aplicado ao teste; metricas no TESTE. "
                 "Acc = acuracia por rotulo (Hamming) com limiares por classe da validacao. "
                 "ECE marginal por classe, 10 bins. Cobertura 80% = 80% dos recortes com maior confianca media.\n\n")
        fh.write("| Modelo | Acc | Macro-F1 | ECE antes | T otimo | ECE depois | Acc com cobertura de 80% |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for est, rot in ESTRATEGIAS.items():
            fh.write(f"| {rot} | {m(est,'acc')} | {m(est,'macro_f1')} | {m(est,'ece_antes')} | {m(est,'T')} | "
                     f"{m(est,'ece_depois')} | {m(est,'acc_cobertura80')} |\n")
        fh.write("\nVerificacao: a acuracia e identica antes e depois do T-scaling em todas as corridas "
                 "(assert no codigo; o limiar e transformado com o mesmo T).\n\n")
        fh.write("## Incerteza preditiva\n\n| Metodo | Modelo | dp preditivo medio | Correlacao dp vs erro por recorte |\n| --- | --- | --- | --- |\n")
        b = res["bald"]
        fh.write(f"| MC Dropout (T=30, p=0,2) | BALD 20% | {np.mean([r['mc_dp_medio'] for r in b]):.4f} | "
                 f"{np.mean([r['corr_dp_erro'] for r in b]):+.3f} |\n")
        for est, rot in ESTRATEGIAS.items():
            e = res[est + "_ensemble"]
            fh.write(f"| Ensemble 3 seeds | {rot.split(' (')[0]} | {e['dp_medio']:.4f} | {e['corr_dp_erro']:+.3f} |\n")
    print(f"escrito {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
