"""Assistente de anotacao ativa (P2-D3, PL10) — donos: A1 (Fausto) e A4 (Pedro).

O ponto do desenho, que vem da pesquisa do A4: **nao mostrar a previsao ao anotador
por omissao**. Expor a classe prevista ancora a decisao (Rosbach et al., 2026:
7% das decisoes corretas foram revertidas por sugestao errada da IA, em patologia).
A incerteza/diversidade serve para ESCOLHER o que anotar; mostrar a resposta e outra
decisao, que se testa (`--revelar`) em vez de se assumir.

Custo de anotacao: o que se mede aqui e **tempo observado por recorte na app**, nao
"segundos por rotulo" estimados. Sem campanha real ampla, o relatorio declara tratar-se
de um piloto com N anotacoes — nao um estudo ergonomico formal.

Uso:
  python src/app.py --fila 40            # gera runs/fila_anotacao.csv (L por_classe)
  python src/app.py --servir             # abre a app Gradio completa (P2-D3, 3 abas)
  python src/app.py --classificar        # PL10: classificador + vizinhos + OOD
  python src/app.py --resumo             # le runs/anotacoes.csv e resume custo/acordo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import al  # noqa: E402
import comum as C  # noqa: E402
import probe  # noqa: E402
from baseline import HIPER, carregar_caracteristicas  # noqa: E402
from dados import escolher_L  # noqa: E402

FILA = C.RUNS / "fila_anotacao.csv"
ANOT = C.RUNS / "anotacoes.csv"
ESTADO_SESSAO = C.RUNS / "sessao_al_estado.json"

AVISO_PROTOTIPO = (
    "Protótipo experimental; previsões de um classificador de recortes treinado no "
    "CODEBRIM — não substitui a inspeção."
)

NOMES_CLASSES_PT = {
    "Background": "Fundo (sem defeito)",
    "CorrosionStain": "Mancha de Corrosão",
    "Crack": "Fissura",
    "Efflorescence": "Eflorescência",
    "ExposedBars": "Armadura Exposta",
    "Spallation": "Delaminação",
}

ESTRATEGIAS_APP = ["entropia", "margem", "bald", "coreset", "badge", "aleatoria"]


def _descrever_razao(
    estrategia: str,
    probs: np.ndarray,
    limiares: np.ndarray,
    ent: float,
    score_val: float,
) -> str:
    """Gera explicacao legivel da prioridade do recorte (incerteza/diversidade + classe rara/critica)."""
    bases = {
        "entropia": f"Alta entropia multi-rótulo ({ent:.3f})",
        "margem": f"Margem mínima ao limiar (|p−0,5|={max(0.0, -score_val):.3f})",
        "bald": f"Desacordo epistémico BALD ({score_val:.4f})",
        "coreset": f"Máxima distância ao conjunto L (CoreSet d²={score_val:.3f})",
        "badge": f"Incerteza + diversidade de gradiente (BADGE ‖g‖={score_val:.2f})",
        "aleatoria": "Amostragem aleatória (controlo)",
    }
    partes = [bases.get(estrategia, estrategia)]
    p_efl = float(probs[C.CLASSES.index("Efflorescence")])
    p_cor = float(probs[C.CLASSES.index("CorrosionStain")])
    p_exp = float(probs[C.CLASSES.index("ExposedBars")])
    if p_efl >= max(0.20, float(limiares[C.CLASSES.index("Efflorescence")]) * 0.8):
        partes.append(f"classe rara provável: Eflorescência ({p_efl:.0%})")
    elif max(p_cor, p_exp) >= 0.25:
        crit = "Corrosão" if p_cor >= p_exp else "Armadura Exposta"
        partes.append(f"patologia crítica provável: {crit} ({max(p_cor, p_exp):.0%})")
    return " · ".join(partes)


def _selecionar_fila(
    estrategia: str,
    modelo: probe.Cabeca,
    F: np.ndarray,
    Y: np.ndarray,
    df: pd.DataFrame,
    lab: np.ndarray,
    cand: np.ndarray,
    n: int,
    seed: int = 0,
    limiares: np.ndarray | None = None,
    temperatura: float = 1.0,
) -> pd.DataFrame:
    """Calcula a fila ordenada 'anotar a seguir' (com razao) para qualquer uma das 6 estrategias."""
    if estrategia not in al.ESTRATEGIAS:
        raise ValueError(f"estrategia invalida: {estrategia}")
    if len(cand) == 0:
        return pd.DataFrame(
            columns=["ordem", "idx", "path", "grupo", "incerteza", "razao", "previsto_oculto", "anotado"]
        )
    rng = np.random.default_rng(seed)
    n_escolher = min(int(n), len(cand))
    if limiares is None:
        limiares = np.full(C.N_CLASSES, 0.5, dtype=np.float32)

    # BALD precisa de dropout na cabeca para passagens estocasticas
    import torch

    antigo_t = torch.get_num_threads()
    torch.set_num_threads(min(3, max(1, antigo_t)))
    try:
        modelo_aq = modelo
        if estrategia == "bald" and getattr(modelo.drop, "p", 0.0) <= 0.0:
            modelo_aq = probe.treinar(F, Y, np.sort(lab), seed=seed, **HIPER, dropout=0.2)

        if estrategia == "coreset":
            # Preserva a ordem exata da aquisicao k-center greedy e regista a distancia d^2 ao conjunto L
            dmin = np.full(len(cand), np.inf)
            Fcand = F[cand]
            for i in range(0, len(lab), 256):
                bloco = F[lab[i : i + 256]]
                for j in range(0, len(Fcand), 512):
                    d = ((Fcand[j : j + 512, None, :] - bloco[None, :, :]) ** 2).sum(-1)
                    dmin[j : j + 512] = np.minimum(dmin[j : j + 512], d.min(1))
            escolhidos_locais = []
            scores_ord = []
            d_atual = dmin.copy()
            for _ in range(n_escolher):
                j = int(np.argmax(d_atual))
                escolhidos_locais.append(j)
                scores_ord.append(float(d_atual[j]))
                d_atual = np.minimum(d_atual, ((Fcand - Fcand[j]) ** 2).sum(1))
            idxs = cand[np.array(escolhidos_locais, dtype=int)]
            score_vals = np.array(scores_ord, dtype=float)
        elif estrategia == "badge":
            G = al.pontuar("badge", modelo_aq, F, cand, rng, seed)
            idxs = al.escolher("badge", G, cand, n_escolher, F, np.sort(lab), rng)
            pos_map = {int(c): i for i, c in enumerate(cand)}
            score_vals = np.array([float(np.linalg.norm(G[pos_map[int(idx)]])) for idx in idxs], dtype=float)
        else:
            score = al.pontuar(estrategia, modelo_aq, F, cand, rng, seed)
            ordem_local = np.argsort(-score)[:n_escolher]
            idxs = cand[ordem_local]
            score_vals = score[ordem_local]

        # Probabilidades (calibradas por T*) para razao e registo de auditoria oculta
        logits = probe.logits_de(modelo, F[idxs])
        T = max(float(temperatura), 1e-3)
        P_cal = 1.0 / (1.0 + np.exp(-logits / T))
        ents = probe.incerteza_entropia(P_cal)
    finally:
        torch.set_num_threads(antigo_t)

    linhas = []
    for pos, (idx, sc, probs, ent) in enumerate(zip(idxs, score_vals, P_cal, ents), start=1):
        prev = "|".join(c for c, p, t in zip(C.CLASSES, probs, limiares) if p >= t)
        linhas.append(
            {
                "ordem": pos,
                "idx": int(idx),
                "path": df.path.values[idx],
                "grupo": df.grupo.values[idx],
                "incerteza": round(float(sc), 4),
                "razao": _descrever_razao(estrategia, probs, limiares, float(ent), float(sc)),
                "previsto_oculto": prev,
                "anotado": 0,
            }
        )
    return pd.DataFrame(linhas)


def gerar_fila(n: int = 40, seed: int = 0, estrategia: str = "entropia") -> Path:
    """Ordena o pool nao rotulado a partir de L (5% por classe) pela estrategia escolhida."""
    F, Y, df = carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    va = np.flatnonzero(df.split.values == "val")
    lab = pool[escolher_L(Y[pool], 0.05, seed, modo="por_classe")]
    m = probe.treinar(F, Y, lab, seed=seed, **HIPER)
    Pv = probe.probabilidades(m, F[va])
    lim = probe.limiares_por_classe(Y[va], Pv)
    T = probe.temperatura(probe.logits_de(m, F[va]), Y[va])
    U = np.setdiff1d(pool, lab)
    fila = _selecionar_fila(estrategia, m, F, Y, df, lab, U, n=n, seed=seed, limiares=lim, temperatura=T)
    C.garantir_dirs()
    fila.to_csv(FILA, index=False, encoding="utf-8")
    print(f"fila: {FILA}  ({len(fila)} recortes, estrategia={estrategia}, seed={seed}, L={len(lab)} por_classe)")
    print("  previsto_oculto so serve para AUDITORIA — a app nao o mostra ao anotador por omissao.")
    print(f"  grupos distintos na fila: {fila.grupo.nunique()} (se < {len(fila)}, ha quase-duplicados)")
    return FILA


# --------------------------------------------------------------------------------------
# Logica de sessao AL interativa (testavel diretamente sem servidor HTTP)
# --------------------------------------------------------------------------------------
def _avaliar_validacao(
    F: np.ndarray,
    Y_sessao: np.ndarray,
    Y_orig: np.ndarray,
    lab: np.ndarray,
    va: np.ndarray,
    seed: int,
    dropout: float = 0.0,
):
    import torch

    antigo = torch.get_num_threads()
    torch.set_num_threads(min(3, max(1, antigo)))
    try:
        m = probe.treinar(F, Y_sessao, np.sort(lab), seed=seed, **HIPER, dropout=dropout)
        Pv = probe.probabilidades(m, F[va])
        lim = probe.limiares_por_classe(Y_orig[va], Pv)
        T = probe.temperatura(probe.logits_de(m, F[va]), Y_orig[va])
        f1_val = C.macro_f1(Y_orig[va], Pv, lim)
        return m, lim, T, float(f1_val)
    finally:
        torch.set_num_threads(antigo)


def tabela_composicao_L(Y_sessao: np.ndarray, lab: np.ndarray, pool: np.ndarray) -> pd.DataFrame:
    """Composicao atual do conjunto rotulado L vs prevalencia no pool."""
    Yl = Y_sessao[lab]
    Yp = Y_sessao[pool]
    linhas = []
    for j, c in enumerate(C.CLASSES):
        cnt_l = int(Yl[:, j].sum())
        cnt_p = int(Yp[:, j].sum())
        linhas.append(
            {
                "Classe": NOMES_CLASSES_PT.get(c, c),
                "Em L (n)": cnt_l,
                "% em L": round(100.0 * cnt_l / max(1, len(lab)), 1),
                "% no Pool": round(100.0 * cnt_p / max(1, len(pool)), 1),
            }
        )
    return pd.DataFrame(linhas)


def figura_curva_val(historico: list[dict]):
    """Grafico da curva de desempenho (Macro-F1 na validacao) ao longo dos re-treinos."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5.4, 3.2), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fracs = [h["fracao"] * 100 for h in historico]
    f1s = [h["f1_val"] for h in historico]
    ax.plot(fracs, f1s, marker="o", lw=2.0, color="#1d4ed8", label="Macro-F1 (validação)")
    for h in historico:
        ax.annotate(f"R{h['ronda']}", (h["fracao"] * 100, h["f1_val"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Fração do pool rotulada (%)")
    ax.set_ylabel("Macro-F1 na validação")
    ax.set_title("Curva de desempenho na validação (tempo real)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def figura_composicao_L(Y_sessao: np.ndarray, lab: np.ndarray, pool: np.ndarray):
    """Barras comparando a composicao de L atual com a prevalencia natural do pool."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    df_comp = tabela_composicao_L(Y_sessao, lab, pool)
    fig = Figure(figsize=(5.4, 3.2), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    y_pos = np.arange(len(df_comp))
    h = 0.36
    ax.barh(y_pos - h / 2, df_comp["% no Pool"], height=h, color="#94a3b8", label="Pool total")
    ax.barh(y_pos + h / 2, df_comp["% em L"], height=h, color="#2563eb", label=f"Conjunto L (n={len(lab)})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_comp["Classe"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Frequência de positivos (%)")
    ax.set_title("Composição do conjunto rotulado L")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def criar_sessao(estrategia: str = "entropia", k: int = 15, seed: int = 0) -> dict:
    """Inicializa uma sessao de anotacao ativa sobre L0 (5% por classe)."""
    F, Y, df = carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    va = np.flatnonzero(df.split.values == "val")
    lab0 = pool[escolher_L(Y[pool], 0.05, seed, modo="por_classe")]
    Y_sessao = Y.copy()
    m, lim, T, f1_val = _avaliar_validacao(
        F, Y_sessao, Y, lab0, va, seed, dropout=(0.2 if estrategia == "bald" else 0.0)
    )
    U = np.setdiff1d(pool, lab0)
    fila_df = _selecionar_fila(estrategia, m, F, Y_sessao, df, lab0, U, n=k, seed=seed, limiares=lim, temperatura=T)
    historico = [
        {
            "ronda": 0,
            "n_rotulos": int(len(lab0)),
            "fracao": round(len(lab0) / len(pool), 4),
            "f1_val": round(f1_val, 4),
            "novos_anotados": 0,
        }
    ]
    return {
        "F": F,
        "Y_orig": Y,
        "Y_sessao": Y_sessao,
        "df": df,
        "pool": pool,
        "va": va,
        "lab": lab0.copy(),
        "ronda": 0,
        "novos_desde_treino": 0,
        "estrategia": estrategia,
        "k": int(k),
        "seed": int(seed),
        "limiares": lim,
        "temperatura": T,
        "fila": fila_df,
        "cursor": 0,
        "historico": historico,
        "pilha_undo": [],
        "t0": time.time(),
    }


def _clonar_sessao_base(sessao_base: dict) -> dict:
    copia = dict(sessao_base)
    copia["Y_sessao"] = sessao_base["Y_orig"].copy()
    copia["lab"] = sessao_base["lab"].copy()
    copia["limiares"] = sessao_base["limiares"].copy()
    copia["fila"] = sessao_base["fila"].copy()
    copia["historico"] = [dict(h) for h in sessao_base["historico"]]
    copia["pilha_undo"] = [dict(u) for u in sessao_base.get("pilha_undo", [])]
    copia["t0"] = time.time()
    return copia


def registar_anotacao_sessao(
    sessao: dict,
    rotulos_bools: list[bool] | tuple[bool, ...],
    revelar: bool = False,
    anotador: str = "anon",
    caminho_csv: Path = ANOT,
) -> tuple[dict, str]:
    """Grava a anotacao de todas as 6 classes e incorpora o recorte em L."""
    fila = sessao["fila"]
    i = sessao["cursor"]
    if i >= len(fila):
        return sessao, "Fila terminada — clique em 'Re-treinar cabeça agora' ou 'Atualizar fila'."

    r = fila.iloc[i]
    dt = max(0.1, time.time() - sessao["t0"])
    rotulos_bools = list(rotulos_bools)[: len(C.CLASSES)]
    if len(rotulos_bools) < len(C.CLASSES):
        rotulos_bools.extend([False] * (len(C.CLASSES) - len(rotulos_bools)))

    escolhidas = [c for c, v in zip(C.CLASSES, rotulos_bools) if bool(v)]
    idx_global = int(r["idx"])
    estava_em_lab = bool(idx_global in set(sessao["lab"].tolist()))
    y_antes = sessao["Y_sessao"][idx_global].tolist()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cursor_antes = int(i)

    # Atualiza o vetor de rotulos da sessao com a anotacao humana real (todas as 6 classes)
    sessao["Y_sessao"][idx_global] = np.array([1.0 if bool(v) else 0.0 for v in rotulos_bools], dtype=np.float32)
    sessao["lab"] = np.union1d(sessao["lab"], np.array([idx_global], dtype=int))
    sessao["novos_desde_treino"] += 1

    linha = {
        "timestamp": ts,
        "ordem": int(r["ordem"]),
        "path": r["path"],
        "grupo": r["grupo"],
        "rotulos": "|".join(escolhidas),
        "segundos": round(dt, 1),
        "revelado": bool(revelar),
        "anotador": anotador or "anon",
    }
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([linha]).to_csv(caminho_csv, mode="a", header=not caminho_csv.exists(), index=False, encoding="utf-8")

    sessao.setdefault("pilha_undo", []).append(
        {
            "cursor": cursor_antes,
            "ordem": int(r["ordem"]),
            "idx": idx_global,
            "path": str(r["path"]),
            "timestamp": ts,
            "estava_em_lab": estava_em_lab,
            "y_antes": y_antes,
        }
    )

    fila.loc[i, "anotado"] = 1
    sessao["cursor"] = i + 1
    msg = (
        f"✅ Gravado recorte #{int(r['ordem'])} em {dt:.1f}s: "
        f"{', '.join(NOMES_CLASSES_PT[c] for c in escolhidas) or 'Sem classe marcada'} "
        f"(pendentes para re-treino: {sessao['novos_desde_treino']})."
    )
    return sessao, msg


def saltar_anotacao_sessao(sessao: dict) -> tuple[dict, str]:
    """Avanca o cursor sem gravar nem adicionar o recorte ao conjunto L."""
    fila = sessao["fila"]
    i = int(sessao["cursor"])
    if i >= len(fila):
        return sessao, "Fila terminada — clique em 'Re-treinar cabeça agora' ou 'Atualizar fila'."
    ordem = int(fila.iloc[i]["ordem"])
    sessao["cursor"] = i + 1
    return sessao, f"⏭️ Recorte #{ordem} saltado (não adicionado a L)."


def desfazer_ultima_anotacao(sessao: dict, caminho_csv: Path = ANOT) -> tuple[dict, str]:
    """Reverte a ultima anotacao desta ronda em memoria e remove a linha correspondente do CSV."""
    pilha = sessao.get("pilha_undo", [])
    if not pilha:
        return sessao, "Nada a desfazer nesta ronda."
    entry = pilha.pop()
    idx_global = int(entry["idx"])
    sessao["Y_sessao"][idx_global] = np.asarray(entry["y_antes"], dtype=np.float32)
    if not entry["estava_em_lab"]:
        sessao["lab"] = sessao["lab"][sessao["lab"] != idx_global]
    sessao["novos_desde_treino"] = max(0, int(sessao["novos_desde_treino"]) - 1)
    cursor_antes = int(entry["cursor"])
    sessao["cursor"] = cursor_antes
    if 0 <= cursor_antes < len(sessao["fila"]):
        sessao["fila"].loc[cursor_antes, "anotado"] = 0

    if caminho_csv.exists():
        try:
            df_csv = pd.read_csv(caminho_csv)
            if len(df_csv) > 0:
                ultima = df_csv.iloc[-1]
                if (
                    str(ultima.get("path", "")) == str(entry["path"])
                    and str(ultima.get("timestamp", "")) == str(entry["timestamp"])
                ):
                    df_csv.iloc[:-1].to_csv(caminho_csv, index=False, encoding="utf-8")
        except Exception:
            pass

    return sessao, f"↩️ Última anotação desfeita (recorte #{int(entry['ordem'])} reposto)."


def salvar_estado_sessao(sessao: dict, caminho: Path = ESTADO_SESSAO) -> None:
    """Persiste o estado mutavel da sessao AL em JSON para sobreviver a refresh."""
    y_overrides = {}
    Y_orig = sessao["Y_orig"]
    Y_sessao = sessao["Y_sessao"]
    for idx in sessao["lab"]:
        ii = int(idx)
        if not np.array_equal(Y_sessao[ii], Y_orig[ii]):
            y_overrides[str(ii)] = [float(v) for v in Y_sessao[ii].tolist()]

    payload = {
        "ronda": int(sessao["ronda"]),
        "novos_desde_treino": int(sessao["novos_desde_treino"]),
        "estrategia": str(sessao["estrategia"]),
        "k": int(sessao["k"]),
        "seed": int(sessao["seed"]),
        "cursor": int(sessao["cursor"]),
        "lab": [int(x) for x in sessao["lab"].tolist()],
        "limiares": [float(x) for x in np.asarray(sessao["limiares"]).tolist()],
        "temperatura": float(sessao["temperatura"]),
        "historico": sessao["historico"],
        "fila": sessao["fila"].to_dict(orient="records"),
        "pilha_undo": sessao.get("pilha_undo", []),
        "y_overrides": y_overrides,
    }
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    Path(caminho).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def carregar_estado_sessao(sessao_base: dict, caminho: Path = ESTADO_SESSAO) -> dict:
    """Restaura estado persistido se existir e for valido; caso contrario devolve copia limpa."""
    sess = _clonar_sessao_base(sessao_base)
    p = Path(caminho)
    if not p.exists():
        return sess
    try:
        dados = json.loads(p.read_text(encoding="utf-8"))
        sess["ronda"] = int(dados["ronda"])
        sess["novos_desde_treino"] = int(dados["novos_desde_treino"])
        sess["estrategia"] = str(dados["estrategia"])
        sess["k"] = int(dados["k"])
        sess["seed"] = int(dados["seed"])
        sess["cursor"] = int(dados["cursor"])
        sess["lab"] = np.asarray(dados["lab"], dtype=int)
        sess["limiares"] = np.asarray(dados["limiares"], dtype=np.float32)
        sess["temperatura"] = float(dados["temperatura"])
        sess["historico"] = list(dados["historico"])
        cols_fila = ["ordem", "idx", "path", "grupo", "incerteza", "razao", "previsto_oculto", "anotado"]
        fila_df = pd.DataFrame(dados.get("fila", []))
        if fila_df.empty:
            fila_df = pd.DataFrame(columns=cols_fila)
        elif "previsto_oculto" in fila_df.columns:
            fila_df["previsto_oculto"] = fila_df["previsto_oculto"].fillna("")
        sess["fila"] = fila_df
        sess["pilha_undo"] = list(dados.get("pilha_undo", []))
        for k_idx, vec in dados.get("y_overrides", {}).items():
            sess["Y_sessao"][int(k_idx)] = np.asarray(vec, dtype=np.float32)
        return sess
    except Exception:
        return _clonar_sessao_base(sessao_base)


def retreinar_sessao(sessao: dict, estrategia: str | None = None, k: int | None = None) -> tuple[dict, str, float]:
    """Re-treina a cabeca linear em segundos com L atualizado e renova fila, curva e composicao."""
    if estrategia is not None:
        sessao["estrategia"] = estrategia
    if k is not None:
        sessao["k"] = int(k)

    t0 = time.time()
    ronda_nova = sessao["ronda"] + 1
    m, lim, T, f1_val = _avaliar_validacao(
        sessao["F"],
        sessao["Y_sessao"],
        sessao["Y_orig"],
        sessao["lab"],
        sessao["va"],
        sessao["seed"] * 100 + ronda_nova,
        dropout=(0.2 if sessao["estrategia"] == "bald" else 0.0),
    )
    U = np.setdiff1d(sessao["pool"], sessao["lab"])
    fila_nova = _selecionar_fila(
        sessao["estrategia"],
        m,
        sessao["F"],
        sessao["Y_sessao"],
        sessao["df"],
        sessao["lab"],
        U,
        n=sessao["k"],
        seed=sessao["seed"] + ronda_nova,
        limiares=lim,
        temperatura=T,
    )
    dt = time.time() - t0
    sessao["ronda"] = ronda_nova
    sessao["limiares"] = lim
    sessao["temperatura"] = T
    sessao["fila"] = fila_nova
    sessao["cursor"] = 0
    novos = sessao["novos_desde_treino"]
    sessao["novos_desde_treino"] = 0
    sessao["pilha_undo"] = []
    sessao["historico"].append(
        {
            "ronda": ronda_nova,
            "n_rotulos": int(len(sessao["lab"])),
            "fracao": round(len(sessao["lab"]) / len(sessao["pool"]), 4),
            "f1_val": round(f1_val, 4),
            "novos_anotados": int(novos),
        }
    )
    msg = (
        f"🔁 Cabeça re-treinada em **{dt:.2f}s** (Ronda {ronda_nova} · |L|={len(sessao['lab'])} · "
        f"Macro-F1 val={f1_val:.4f} · T*={T:.2f}). Nova fila de {len(fila_nova)} recortes gerada."
    )
    return sessao, msg, dt


def _caminho_arquivo(a) -> str:
    if isinstance(a, (str, Path)):
        return str(a)
    return str(getattr(a, "path", getattr(a, "name", a)))


def priorizar_lote_imagens(
    arquivos,
    estrategia: str = "entropia",
    k: int = 10,
    seed: int = 0,
    lab_atual: np.ndarray | None = None,
    Y_atual: np.ndarray | None = None,
):
    """Recebe um lote de imagens externas sem rotulos e devolve fila ordenada com razao e alerta OOD."""
    import inferencia
    import torch

    if not arquivos:
        return pd.DataFrame(), []
    modelo = inferencia.carregar_modelo()
    F, Y, df = carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    Fp = F[pool]
    Y_ref = Y_atual if Y_atual is not None else Y
    lab_ref = (
        np.sort(np.asarray(lab_atual, dtype=int))
        if (lab_atual is not None and len(lab_atual) > 0)
        else pool[escolher_L(Y_ref[pool], 0.05, seed, modo="por_classe")]
    )

    m_base = None
    if estrategia in ("bald", "badge"):
        antigo_t = torch.get_num_threads()
        torch.set_num_threads(min(3, max(1, antigo_t)))
        try:
            m_base = probe.treinar(F, Y_ref, lab_ref, seed=seed, **HIPER, dropout=(0.2 if estrategia == "bald" else 0.0))
        finally:
            torch.set_num_threads(antigo_t)

    caminhos = [_caminho_arquivo(a) for a in arquivos]
    embs = []
    oods = []
    probs_cal = []
    for p in caminhos:
        z = modelo.embedding(p)
        embs.append(z)
        oods.append(modelo.avaliar_ood(p, z, Fp))
        probs_cal.append(modelo.prever_calibrado_de_embedding(z))
    Fc = np.stack(embs).astype(np.float32)
    P_cal = np.stack(probs_cal)
    cand = np.arange(len(caminhos))
    rng = np.random.default_rng(seed)
    n_k = min(int(k), len(caminhos))

    if estrategia == "coreset":
        # k-center greedy contra L atual (ou L0)
        dmin = ((Fc[:, None, :] - F[lab_ref][None, :, :]) ** 2).sum(-1).min(1)
        ordem_loc = []
        scores_ord = []
        d_atual = dmin.copy()
        for _ in range(n_k):
            j = int(np.argmax(d_atual))
            ordem_loc.append(j)
            scores_ord.append(float(d_atual[j]))
            d_atual = np.minimum(d_atual, ((Fc - Fc[j]) ** 2).sum(1))
        idxs = np.array(ordem_loc, dtype=int)
        scores = np.array(scores_ord, dtype=float)
    elif estrategia == "badge":
        P = probe.probabilidades(m_base, Fc)
        Yhat = (P >= 0.5).astype(np.float32)
        G = ((P - Yhat)[:, :, None] * Fc[:, None, :]).reshape(len(Fc), -1)
        idxs = al._kmeans_pp(G, n_k, rng)
        scores = np.array([float(np.linalg.norm(G[i])) for i in idxs], dtype=float)
    else:
        if estrategia == "aleatoria":
            sc = rng.random(len(Fc))
        elif estrategia == "entropia":
            sc = probe.incerteza_entropia(P_cal)
        elif estrategia == "margem":
            sc = -probe.incerteza_margem(P_cal)
        elif estrategia == "bald":
            sc = probe.incerteza_bald(probe.probabilidades_mc(m_base, Fc, T=10))
        else:
            raise ValueError(estrategia)
        idxs = np.argsort(-sc)[:n_k]
        scores = sc[idxs]

    ents = probe.incerteza_entropia(P_cal)
    linhas = []
    galeria = []
    for pos, (i, sc) in enumerate(zip(idxs, scores), start=1):
        dec = [NOMES_CLASSES_PT[c] for c in modelo.decidir(P_cal[i])]
        ood = oods[i]
        razao = _descrever_razao(estrategia, P_cal[i], modelo.limiares, float(ents[i]), float(sc))
        if ood["ood"]:
            razao = "⚠️ FORA DA DISTRIBUIÇÃO — " + razao
        nome_arq = Path(str(caminhos[i])).name
        linhas.append(
            {
                "Ordem": pos,
                "Ficheiro": nome_arq,
                "Defeitos previstos": ", ".join(dec) or "Nenhum acima do limiar",
                "Prioridade": round(float(sc), 4),
                "OOD": "Sim (" + "; ".join(ood["razoes"]) + ")" if ood["ood"] else f"Não (cos={ood['max_cos']:.3f})",
                "Razão": razao,
            }
        )
        galeria.append((str(caminhos[i]), f"#{pos} {nome_arq}"))
    return pd.DataFrame(linhas), galeria


# --------------------------------------------------------------------------------------
# Interfaces Gradio (P2-D3 completa + PL10)
# --------------------------------------------------------------------------------------
def _renderizar_passo_anotacao(sessao: dict, revelar: bool) -> tuple:
    fila = sessao["fila"]
    i = sessao["cursor"]
    cols_visiveis = ["ordem", "path", "incerteza", "razao", "anotado"]
    tabela_fila = fila[[c for c in cols_visiveis if c in fila.columns]].copy()

    if i >= len(fila):
        nota = (
            "### 🎉 Fila atual terminada!\n"
            f"Clique em **Re-treinar cabeça agora** (pendentes: {sessao['novos_desde_treino']}) "
            "para atualizar o modelo, a curva em validação e gerar a próxima ronda."
        )
        return (None,) + tuple(False for _ in C.CLASSES) + (nota, "", tabela_fila)

    r = fila.iloc[i]
    sessao["t0"] = time.time()
    nota = (
        f"**Recorte {int(r['ordem'])} de {len(fila)}** (Ronda {sessao['ronda']} · "
        f"|L|={len(sessao['lab'])} · estratégia `{sessao['estrategia']}`)"
    )
    razao_md = f"**Razão da seleção:** {r['razao']}"
    if revelar:
        sugs = [
            NOMES_CLASSES_PT.get(c, c)
            for c in (str(r["previsto_oculto"]).split("|") if pd.notna(r["previsto_oculto"]) and r["previsto_oculto"] else [])
        ]
        nota += f"\n\n🤖 **Sugestão do modelo (condição de teste de ancoragem):** {', '.join(sugs) if sugs else 'Nenhuma'}"
    return (str(C.caminho_imagem(r["path"])),) + tuple(False for _ in C.CLASSES) + (nota, razao_md, tabela_fila)


def servir(revelar: bool = False, anotador: str = "anon", share: bool = False, porta: int | None = None):
    """Interface Gradio completa do P2-D3: loop AL (re-treino + curva + composicao), classificador+OOD e lote."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio não está instalado. Execute `pip install gradio`.")
        return 1

    import inferencia

    modelo_inf = inferencia.carregar_modelo()
    sessao_base = criar_sessao(estrategia="entropia", k=15, seed=0)
    # Arrays grandes/imutaveis ficam em closure fora do gr.State para evitar deepcopy pesado por evento.
    dados_fixos = {k: sessao_base[k] for k in ("F", "Y_orig", "df", "pool", "va")}
    sessao_leve_inicial = {k: v for k, v in sessao_base.items() if k not in dados_fixos}
    Fp_treino = dados_fixos["F"][dados_fixos["pool"]]
    MARGEM_REV = 0.15

    def _hidratar(sess_leve: dict | None) -> dict:
        if sess_leve is None:
            return dict(sessao_base)
        return {**dados_fixos, **sess_leve}

    def _desidratar(sess: dict) -> dict:
        return {k: v for k, v in sess.items() if k not in dados_fixos}

    with gr.Blocks(title="CODEBRIM — Assistente de Anotação Ativa (P2-D3)") as app:
        gr.Markdown("## 🔍 Assistente de Anotação Ativa — CODEBRIM (Tema C / TP2-G6)")
        gr.Markdown(f"> ⚠️ **{AVISO_PROTOTIPO}**")

        sessao_state = gr.State(sessao_leve_inicial)

        with gr.Tabs():
            # ---------------- Aba 1: Loop AL ----------------
            with gr.Tab("1. Anotação Ativa (Loop AL)"):
                gr.Markdown(
                    "Por omissão, a previsão fica **oculta** para evitar ancoragem (*Rosbach et al., 2026*). "
                    "Anotar os recortes prioritários e clicar em **Re-treinar cabeça** atualiza a curva em validação e a composição de `L` em segundos."
                )
                with gr.Row():
                    est_dd = gr.Dropdown(choices=ESTRATEGIAS_APP, value="entropia", label="Estratégia de aquisição", scale=2)
                    k_sl = gr.Slider(5, 40, value=15, step=1, label="Orçamento da ronda (K)", scale=2)
                    rev_cb = gr.Checkbox(value=revelar, label="Revelar sugestão (teste ancoragem)", scale=2)
                    anot_tb = gr.Textbox(value=anotador, label="Anotador", scale=1)
                    btn_fila = gr.Button("🔄 Atualizar fila", variant="secondary", scale=1)
                    btn_reset = gr.Button("🗑️ Reiniciar sessão", variant="stop", scale=1)

                with gr.Row():
                    with gr.Column(scale=5):
                        img_anot = gr.Image(type="filepath", label="Recorte prioritário a anotar", height=340)
                        nota_md = gr.Markdown("")
                        razao_md = gr.Markdown("")
                    with gr.Column(scale=5):
                        gr.Markdown("### Patologias presentes neste recorte:")
                        caixas: list = [None] * len(C.CLASSES)
                        with gr.Row():
                            with gr.Column():
                                for idx_c in (0, 2, 4):
                                    caixas[idx_c] = gr.Checkbox(label=NOMES_CLASSES_PT[C.CLASSES[idx_c]])
                            with gr.Column():
                                for idx_c in (1, 3, 5):
                                    caixas[idx_c] = gr.Checkbox(label=NOMES_CLASSES_PT[C.CLASSES[idx_c]])
                        with gr.Row():
                            btn_gravar = gr.Button("💾 Gravar e Próximo", variant="primary", scale=2)
                            btn_saltar = gr.Button("⏭️ Saltar", variant="secondary", scale=1)
                            btn_desfazer = gr.Button("↩️ Desfazer último", variant="secondary", scale=1)
                        btn_retreinar = gr.Button("🔁 Re-treinar cabeça agora (~1 s)", variant="secondary")
                        estado_op_md = gr.Markdown("")

                with gr.Row():
                    plot_curva = gr.Plot(value=figura_curva_val(sessao_base["historico"]), label="Curva na validação")
                    plot_comp = gr.Plot(
                        value=figura_composicao_L(sessao_base["Y_sessao"], sessao_base["lab"], sessao_base["pool"]),
                        label="Composição de L vs Pool",
                    )

                with gr.Accordion("📋 Fila 'anotar a seguir' e contagens de L", open=False):
                    with gr.Row():
                        df_fila_ui = gr.Dataframe(
                            value=_renderizar_passo_anotacao(sessao_base, revelar)[-1],
                            label="Fila 'anotar a seguir' (K recortes com razão)",
                            interactive=False,
                        )
                        df_comp_ui = gr.Dataframe(
                            value=tabela_composicao_L(sessao_base["Y_sessao"], sessao_base["lab"], sessao_base["pool"]),
                            label="Contagens no conjunto rotulado L",
                            interactive=False,
                        )

                def on_gerar_fila(sess_leve, est, k_val, rev):
                    sess = _hidratar(sess_leve)
                    sess["estrategia"] = est
                    sess["k"] = int(k_val)
                    U = np.setdiff1d(sess["pool"], sess["lab"])
                    m, lim, T, _ = _avaliar_validacao(
                        sess["F"],
                        sess["Y_sessao"],
                        sess["Y_orig"],
                        sess["lab"],
                        sess["va"],
                        sess["seed"] + sess["ronda"],
                        dropout=(0.2 if est == "bald" else 0.0),
                    )
                    sess["limiares"] = lim
                    sess["temperatura"] = T
                    sess["fila"] = _selecionar_fila(
                        est, m, sess["F"], sess["Y_sessao"], sess["df"], sess["lab"], U, n=int(k_val),
                        seed=sess["seed"] + sess["ronda"], limiares=lim, temperatura=T,
                    )
                    sess["cursor"] = 0
                    salvar_estado_sessao(sess)
                    passo = _renderizar_passo_anotacao(sess, rev)
                    return (_desidratar(sess), f"Fila atualizada ({len(sess['fila'])} recortes, estratégia `{est}`).") + passo

                def on_gravar(sess_leve, rev, anot, *vals):
                    sess = _hidratar(sess_leve)
                    sess, msg = registar_anotacao_sessao(sess, list(vals), revelar=bool(rev), anotador=anot)
                    salvar_estado_sessao(sess)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    fig_c = figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    tab_c = tabela_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    return (_desidratar(sess), msg, fig_c, tab_c) + passo

                def on_saltar(sess_leve, rev):
                    sess = _hidratar(sess_leve)
                    sess, msg = saltar_anotacao_sessao(sess)
                    salvar_estado_sessao(sess)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    return (_desidratar(sess), msg) + passo

                def on_desfazer(sess_leve, rev):
                    sess = _hidratar(sess_leve)
                    sess, msg = desfazer_ultima_anotacao(sess)
                    salvar_estado_sessao(sess)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    fig_c = figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    tab_c = tabela_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    return (_desidratar(sess), msg, fig_c, tab_c) + passo

                def on_retreinar(sess_leve, est, k_val, rev):
                    sess = _hidratar(sess_leve)
                    sess, msg, _ = retreinar_sessao(sess, estrategia=est, k=int(k_val))
                    salvar_estado_sessao(sess)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    fig_curva = figura_curva_val(sess["historico"])
                    fig_c = figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    tab_c = tabela_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    return (_desidratar(sess), msg, fig_curva, fig_c, tab_c) + passo

                def on_reset(rev):
                    ESTADO_SESSAO.unlink(missing_ok=True)
                    sess = _clonar_sessao_base(sessao_base)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    fig_curva = figura_curva_val(sess["historico"])
                    fig_c = figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    tab_c = tabela_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    return (
                        _desidratar(sess),
                        "🗑️ Sessão reiniciada para a Ronda 0 (L0 5% por classe).",
                        sess["estrategia"],
                        sess["k"],
                        fig_curva,
                        fig_c,
                        tab_c,
                    ) + passo

                def on_carregar(rev):
                    sess = carregar_estado_sessao(sessao_base)
                    passo = _renderizar_passo_anotacao(sess, bool(rev))
                    fig_curva = figura_curva_val(sess["historico"])
                    fig_c = figura_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    tab_c = tabela_composicao_L(sess["Y_sessao"], sess["lab"], sess["pool"])
                    return (_desidratar(sess), sess["estrategia"], sess["k"], fig_curva, fig_c, tab_c) + passo

                saidas_passo = [img_anot] + caixas + [nota_md, razao_md, df_fila_ui]
                btn_fila.click(on_gerar_fila, [sessao_state, est_dd, k_sl, rev_cb], [sessao_state, estado_op_md] + saidas_passo)
                btn_gravar.click(
                    on_gravar,
                    [sessao_state, rev_cb, anot_tb] + caixas,
                    [sessao_state, estado_op_md, plot_comp, df_comp_ui] + saidas_passo,
                )
                btn_saltar.click(on_saltar, [sessao_state, rev_cb], [sessao_state, estado_op_md] + saidas_passo)
                btn_desfazer.click(
                    on_desfazer,
                    [sessao_state, rev_cb],
                    [sessao_state, estado_op_md, plot_comp, df_comp_ui] + saidas_passo,
                )
                btn_retreinar.click(
                    on_retreinar,
                    [sessao_state, est_dd, k_sl, rev_cb],
                    [sessao_state, estado_op_md, plot_curva, plot_comp, df_comp_ui] + saidas_passo,
                )
                btn_reset.click(
                    on_reset,
                    [rev_cb],
                    [sessao_state, estado_op_md, est_dd, k_sl, plot_curva, plot_comp, df_comp_ui] + saidas_passo,
                )
                app.load(
                    on_carregar,
                    [rev_cb],
                    [sessao_state, est_dd, k_sl, plot_curva, plot_comp, df_comp_ui] + saidas_passo,
                )

            # ---------------- Aba 2: Classificador + Fatiamento + OOD ----------------
            with gr.Tab("2. Classificador & Inspeção (OOD + Fatiamento)"):
                gr.Markdown("Carregue um recorte único (`1×1`) ou uma imagem inteira para fatiar em grelha (`2×2` ou `3×3`).")
                with gr.Row():
                    with gr.Column():
                        entrada_clf = gr.Image(type="numpy", label="Recorte ou imagem de ponte", height=320)
                        grelha_sl = gr.Slider(1, 3, value=1, step=1, label="Fatiamento em grelha (1 = recorte, 2 = 2×2, 3 = 3×3)")
                        btn_analisar = gr.Button("Analisar imagem", variant="primary")
                    with gr.Column():
                        saida_lbl = gr.Label(num_top_classes=6, label="Probabilidades calibradas (multi-rótulo)")
                        img_xai = gr.Image(label="Mapa de atenção DINOv2 ([CLS] → patches)", height=240)
                        resumo_clf_md = gr.Markdown()
                tabela_fatias_ui = gr.Dataframe(label="Previsão por fatia (quando grelha > 1)", interactive=False)
                galeria_clf = gr.Gallery(label="Vizinhos de treino mais semelhantes / fatias", columns=6, height=210)

                def on_analisar(img, grelha):
                    import inferencia as inf

                    if img is None:
                        return {}, None, "Carregue uma imagem.", pd.DataFrame(), []
                    g = int(grelha)
                    if g <= 1:
                        z, mapa = modelo_inf.embedding_e_atencao(img)
                        xai_img = inf.sobrepor_atencao(img, mapa)
                        p = modelo_inf.prever_calibrado_de_embedding(z)
                        ood = modelo_inf.avaliar_ood(img, z, Fp_treino)
                        decididas = modelo_inf.decidir(p)
                        incerta = [c for c, pc, t in zip(C.CLASSES, p, modelo_inf.limiares) if abs(pc - t) < MARGEM_REV]
                        ent = float(probe.incerteza_entropia(p[None])[0])
                        ood_txt = (
                            f"⚠️ **Sinal fora da distribuição (OOD):** {'; '.join(ood['razoes'])}"
                            if ood["ood"]
                            else f"✅ **Dentro da distribuição:** resolução {ood['resolucao'][0]}×{ood['resolucao'][1]} px · cos max `{ood['max_cos']:.3f}` ≥ `{ood['limiar_cos']:.3f}`"
                        )
                        txt = (
                            f"**Classes decididas (limiar próprio por classe):** "
                            f"{', '.join(NOMES_CLASSES_PT[c] for c in decididas) or 'nenhuma'}\n\n"
                            f"**Entropia média:** {ent:.3f} (máx. 0,693) · "
                            + (f"⚠️ **Rever por humano** — perto do limiar em: {', '.join(NOMES_CLASSES_PT[c] for c in incerta)}." if incerta else "Sem classes perto do limiar.")
                            + f"\n\n{ood_txt}\n\n"
                            + f"*Modelo: {modelo_inf.meta.get('extrator')} congelado + cabeça linear (T*={modelo_inf.temperatura:.2f}, Macro-F1 val={modelo_inf.meta.get('f1_val')}).*"
                        )
                        viz = np.argsort(-(Fp_treino @ z))[:6]
                        galeria = [
                            (str(C.caminho_imagem(dados_fixos["df"].path.values[dados_fixos["pool"][j]])),
                             "|".join(NOMES_CLASSES_PT[c] for c in dados_fixos["df"].label.values[dados_fixos["pool"][j]].split("|")))
                            for j in viz
                        ]
                        return {NOMES_CLASSES_PT[c]: float(v) for c, v in zip(C.CLASSES, p)}, xai_img, txt, pd.DataFrame(), galeria

                    fatias = inf.fatiar_imagem(img, grelha=g)
                    linhas_f = []
                    galeria_f = []
                    p_max = np.zeros(C.N_CLASSES, dtype=np.float32)
                    ent_top = -1.0
                    crop_top = fatias[0][1]
                    for nome_f, crop in fatias:
                        zf = modelo_inf.embedding(crop)
                        pf = modelo_inf.prever_calibrado_de_embedding(zf)
                        oodf = modelo_inf.avaliar_ood(crop, zf, Fp_treino)
                        entf = float(probe.incerteza_entropia(pf[None])[0])
                        p_max = np.maximum(p_max, pf)
                        if entf > ent_top:
                            ent_top = entf
                            crop_top = crop
                        decf = [NOMES_CLASSES_PT[c] for c in modelo_inf.decidir(pf)]
                        linhas_f.append(
                            {
                                "Fatia": nome_f,
                                "Defeitos previstos": ", ".join(decf) or "Nenhum",
                                "Entropia": round(entf, 3),
                                "OOD": "Sim" if oodf["ood"] else f"Não ({oodf['max_cos']:.3f})",
                            }
                        )
                        galeria_f.append((crop, f"{nome_f} · ent={entf:.3f}"))
                    df_f = pd.DataFrame(linhas_f).sort_values("Entropia", ascending=False)
                    _, mapa_top = modelo_inf.embedding_e_atencao(crop_top)
                    xai_img = inf.sobrepor_atencao(crop_top, mapa_top)
                    txt = (
                        f"**Modo fatiamento {g}×{g}:** {len(fatias)} fatias analisadas; "
                        f"maior entropia em **{df_f.iloc[0]['Fatia']}** (`{df_f.iloc[0]['Entropia']:.3f}`, exibida no mapa XAI)."
                    )
                    return {NOMES_CLASSES_PT[c]: float(v) for c, v in zip(C.CLASSES, p_max)}, xai_img, txt, df_f, galeria_f

                btn_analisar.click(on_analisar, [entrada_clf, grelha_sl], [saida_lbl, img_xai, resumo_clf_md, tabela_fatias_ui, galeria_clf])

            # ---------------- Aba 3: Lote Sem Rótulos ----------------
            with gr.Tab("3. Priorizar Lote Sem Rótulos"):
                gr.Markdown("Carregue um lote de recortes sem rótulos; a app ordena o que anotar a seguir usando o conjunto `L` ativo da Aba 1.")
                with gr.Row():
                    lote_files = gr.File(file_count="multiple", file_types=["image"], label="Lote de recortes sem rótulos")
                    with gr.Column():
                        lote_est = gr.Dropdown(choices=ESTRATEGIAS_APP, value="entropia", label="Estratégia")
                        lote_k = gr.Slider(1, 30, value=10, step=1, label="Orçamento K")
                        btn_lote = gr.Button("Ordenar lote", variant="primary")
                        lote_info_md = gr.Markdown("Usa o conjunto rotulado `L` vivo da Aba 1.")
                lote_df = gr.Dataframe(label="Fila ordenada 'anotar a seguir'", interactive=False)
                lote_gal = gr.Gallery(label="Recortes prioritários", columns=5, height=200)

                def on_lote(sess_leve, arqs, est, kv):
                    sess = _hidratar(sess_leve)
                    df_lote, gal = priorizar_lote_imagens(
                        arqs, est, int(kv), lab_atual=sess["lab"], Y_atual=sess["Y_sessao"]
                    )
                    info = f"Priorização ligada ao conjunto ativo `L` (**|L|={len(sess['lab'])}** recortes · Ronda {sess['ronda']} · estratégia `{est}`)."
                    return df_lote, gal, info

                btn_lote.click(
                    on_lote,
                    [sessao_state, lote_files, lote_est, lote_k],
                    [lote_df, lote_gal, lote_info_md],
                )

    app.launch(share=share, server_port=porta)
    return 0


def servir_classificador(share: bool = False, n_vizinhos: int = 6, porta: int | None = None):
    """PL10: interface dedicada de classificacao (src/inferencia.py + OOD + vizinhos)."""
    import gradio as gr
    import inferencia

    modelo = inferencia.carregar_modelo()
    F, Y, df = carregar_caracteristicas()
    pool = np.flatnonzero(df.split.values == "train")
    Fp = F[pool]
    MARGEM = 0.15

    def analisar(img):
        if img is None:
            return {}, "Carregue uma imagem.", None
        z = modelo.embedding(img)
        p = modelo.prever_calibrado_de_embedding(z)
        ood = modelo.avaliar_ood(img, z, Fp)
        decididas = modelo.decidir(p)
        incerta = [c for c, pc, t in zip(C.CLASSES, p, modelo.limiares) if abs(pc - t) < MARGEM]
        ent = float(probe.incerteza_entropia(p[None])[0])
        ood_txt = (
            f"⚠️ **Fora da distribuição (OOD):** {'; '.join(ood['razoes'])}"
            if ood["ood"]
            else f"✅ **Dentro da distribuição:** cos max `{ood['max_cos']:.3f}` ≥ `{ood['limiar_cos']:.3f}`"
        )
        txt = (
            f"**Classes decididas (limiar próprio de cada uma):** "
            f"{', '.join(NOMES_CLASSES_PT[c] for c in decididas) or 'nenhuma'}\n\n"
            f"**Entropia média:** {ent:.3f} (máx. 0,693) · "
            + (f"⚠️ **Rever por humano** — probabilidade perto do limiar em: "
               f"{', '.join(NOMES_CLASSES_PT[c] for c in incerta)}." if incerta else "Sem classes perto do limiar.")
            + f"\n\n{ood_txt}"
            + f"\n\n*Modelo: {modelo.meta.get('extrator')} congelado + cabeça linear (T*={modelo.temperatura:.2f}), treinado com "
              f"{modelo.meta.get('n_treino')} recortes; Macro-F1 de validação {modelo.meta.get('f1_val')}.*"
        )
        viz = np.argsort(-(Fp @ z))[:n_vizinhos]
        galeria = [
            (str(C.caminho_imagem(df.path.values[pool[j]])),
             "|".join(NOMES_CLASSES_PT[c] for c in df.label.values[pool[j]].split("|")))
            for j in viz
        ]
        return {NOMES_CLASSES_PT[c]: float(v) for c, v in zip(C.CLASSES, p)}, txt, galeria

    with gr.Blocks(title="CODEBRIM — Classificação de defeitos (protótipo)") as app:
        gr.Markdown("## Classificação de defeitos em betão — CODEBRIM (Tema C)")
        gr.Markdown(f"**{AVISO_PROTOTIPO}**")
        with gr.Row():
            entrada = gr.Image(type="numpy", label="Recorte de inspeção", height=320)
            with gr.Column():
                saida = gr.Label(num_top_classes=6, label="Probabilidade calibrada por classe (multi-rótulo)")
                resumo_md = gr.Markdown()
        galeria = gr.Gallery(label="Recortes de treino mais semelhantes (DINOv2, cosseno)", columns=n_vizinhos, height=200)
        gr.Button("Analisar", variant="primary").click(analisar, entrada, [saida, resumo_md, galeria])
    app.launch(share=share, server_port=porta)
    return 0


def resumo() -> int:
    if not ANOT.exists():
        print(f"sem {ANOT} — ainda nao ha anotacoes registadas")
        return 1
    df = pd.read_csv(ANOT)
    print(f"anotacoes: {len(df)}  recortes distintos: {df.path.nunique()}  anotador(es): {df.anotador.unique().tolist()}")
    print(f"tempo por recorte: mediana {df.segundos.median():.1f}s  media {df.segundos.mean():.1f}s  "
          f"p90 {df.segundos.quantile(0.9):.1f}s")
    n_rot_por_recorte = df.rotulos.fillna("").apply(lambda s: len([x for x in str(s).split("|") if x]))
    print(f"rotulos marcados por recorte: {n_rot_por_recorte.mean():.2f}")
    if df.path.duplicated().any():
        a = df.drop_duplicates("path", keep="first").set_index("path").rotulos
        b = df.drop_duplicates("path", keep="last").set_index("path").rotulos
        comuns = a.index.intersection(b.index)
        if len(comuns):
            iguais = sum(a[c] == b[c] for c in comuns)
            print(f"acordo bruto em {len(comuns)} recortes repetidos: {iguais / len(comuns):.1%} "
                  f"(kappa so com 2 anotadores independentes)")
        else:
            print("sem recortes anotados duas vezes: nao ha acordo a medir (nao se inventa kappa)")
    print(f"\nnota para o relatorio: isto e um piloto com {len(df)} anotacoes, nao um estudo de tempo.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fila", type=int, default=0, help="gera a fila com N recortes mais incertos")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estrategia", default="entropia", choices=ESTRATEGIAS_APP)
    ap.add_argument("--servir", action="store_true")
    ap.add_argument("--classificar", action="store_true", help="PL10: interface de classificacao ligada a src/inferencia.py")
    ap.add_argument("--share", action="store_true", help="cria link público partilhável do Gradio")
    ap.add_argument("--porta", type=int, default=None, help="porta HTTP para o servidor Gradio")
    ap.add_argument("--revelar", action="store_true", help="mostra a sugestao do modelo (condicao de teste de ancoragem)")
    ap.add_argument("--anotador", default="anon")
    ap.add_argument("--resumo", action="store_true")
    a = ap.parse_args()
    if a.fila:
        gerar_fila(a.fila, a.seed, a.estrategia)
    elif a.classificar:
        servir_classificador(a.share, porta=a.porta)
    elif a.servir:
        servir(a.revelar, a.anotador, a.share, porta=a.porta)
    elif a.resumo:
        resumo()
    else:
        servir(a.revelar, a.anotador, a.share, porta=a.porta)
