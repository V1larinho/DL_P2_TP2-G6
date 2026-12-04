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
  python src/app.py --servir             # abre a app Gradio completa (P2-D3)
  python src/app.py --classificar        # PL10: classificador + vizinhos + OOD
  python src/app.py --resumo             # le runs/anotacoes.csv e resume custo/acordo
"""
from __future__ import annotations

import argparse
import json
import os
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
RELATORIO_LOTE = C.RUNS / "relatorio_lote_ultimo.csv"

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

# --------------------------------------------------------------------------------------
# Informação para o utilizador (assistente por caso de uso, tooltips hover e botão "i")
# --------------------------------------------------------------------------------------
MODELO_NOME = "DINOv2 ViT-S/14"
ESTRATEGIA_RECOMENDADA = "bald"

INFO_ESTRATEGIAS = {
    "aleatoria": {
        "nome": "Aleatória",
        "o_que": "Escolhe os recortes ao acaso, sem usar previsões do modelo.",
        "quando": "Usar apenas como comparação para confirmar que o Active Learning escolhe melhor que o acaso.",
    },
    "entropia": {
        "nome": "Entropia",
        "o_que": "Escolhe os recortes em que o modelo está mais indeciso entre as 6 classes.",
        "quando": "Ideal para detetar defeitos raros como Eflorescência (enriquece 2,11× os rótulos positivos).",
    },
    "margem": {
        "nome": "Margem",
        "o_que": "Escolhe os recortes em que a classe mais duvidosa está quase a mudar de opinião (perto do limiar).",
        "quando": "Bom para afinar fronteiras de decisão em defeitos específicos.",
    },
    "bald": {
        "nome": "BALD",
        "o_que": "Faz várias previsões estocásticas (MC-Dropout) para o mesmo recorte e escolhe onde mais discordam.",
        "quando": "Escolha recomendada neste DINOv2 congelado (melhor desempenho global, +0,0178 ΔALC).",
    },
    "coreset": {
        "nome": "CoreSet",
        "o_que": "Escolhe recortes geometricamente mais distantes dos que já foram anotados.",
        "quando": "Não recomendada neste DINOv2 congelado (atrai outliers de fundo); lidera só quando se treina CNN/ViT inteira em GPU.",
    },
    "badge": {
        "nome": "BADGE",
        "o_que": "Combina incerteza (tamanho do gradiente) com diversidade (k-means++), evitando fotos repetidas.",
        "quando": "Ideal para lotes grandes com muitas imagens parecidas entre si.",
    },
}

CASOS_USO = [
    ("Melhor desempenho geral (recomendado)", "geral"),
    ("Detetar defeitos raros (Eflorescência)", "raras"),
    ("Lote grande com fotos repetidas", "lote_repetido"),
    ("Focar fronteiras de decisão", "decisao_limite"),
    ("Amostragem aleatória (controlo)", "controlo"),
]

CASO_PARA_ESTRATEGIA = {
    "geral": "bald",
    "raras": "entropia",
    "lote_repetido": "badge",
    "decisao_limite": "margem",
    "controlo": "aleatoria",
}

ESTRATEGIAS_DD = [
    (INFO_ESTRATEGIAS[e]["nome"] + (" (recomendada)" if e == ESTRATEGIA_RECOMENDADA else ""), e)
    for e in ESTRATEGIAS_APP
]

INFO_K_CURTA = "Número de recortes ou destaques apresentados de cada vez."

CSS_APP = """
:root, .gradio-container {
  --cb-accent: #0f766e;
  --cb-accent-strong: #115e59;
  --cb-accent-soft: rgba(15, 118, 110, 0.12);
  --cb-warn: #c2410c;
  --cb-warn-soft: rgba(194, 65, 12, 0.12);
  --cb-stone-900: #1c1917;
  --cb-stone-700: #44403c;
  --cb-stone-200: #e7e5e4;
}
body, .gradio-container {
  background:
    radial-gradient(900px 380px at 100% -10%, rgba(15, 118, 110, 0.10), transparent 60%),
    radial-gradient(700px 320px at -10% 0%, rgba(194, 65, 12, 0.07), transparent 55%),
    var(--body-background-fill, #fafaf9) !important;
}
.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
}
#codebrim-header {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 20px 26px;
  border-radius: 16px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  background: linear-gradient(120deg, #1c1917 0%, #292524 45%, #134e4a 100%);
  box-shadow: 0 10px 30px rgba(28, 25, 23, 0.25);
  margin-bottom: 14px;
  overflow: hidden;
}
#codebrim-header::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image: repeating-linear-gradient(135deg, rgba(255,255,255,0.035) 0 2px, transparent 2px 14px);
  pointer-events: none;
}
#codebrim-header .cb-brand {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 16px;
}
#codebrim-header .cb-title {
  margin: 0;
  font-size: 26px;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #fafaf9;
}
#codebrim-header .cb-sub {
  margin: 3px 0 0 0;
  font-size: 13.5px;
  color: #d6d3d1;
}
#codebrim-header .cb-right {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 8px;
}
#codebrim-header .cb-badge {
  font-size: 12px;
  padding: 4px 11px;
  border-radius: 999px;
  border: 1px solid rgba(251, 146, 60, 0.45);
  color: #fdba74;
  background: rgba(194, 65, 12, 0.18);
}
#codebrim-header details summary::-webkit-details-marker { display: none; }
.cb-section-title {
  margin: 18px 0 6px 0;
  padding-left: 12px;
  border-left: 4px solid var(--cb-accent);
  font-size: 17px;
  font-weight: 700;
}
.gradio-container button[role="tab"] {
  font-weight: 600;
  font-size: 14.5px;
  padding: 10px 18px;
}
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--cb-accent) !important;
  border-bottom: 3px solid var(--cb-accent) !important;
}
.gradio-container button.primary {
  background: linear-gradient(135deg, var(--cb-accent), var(--cb-accent-strong)) !important;
  border: none !important;
  color: #ffffff !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  box-shadow: 0 4px 14px rgba(15, 118, 110, 0.30);
}
.gradio-container button.primary:hover {
  filter: brightness(1.08);
}
.gradio-container button.secondary {
  border-radius: 10px !important;
  border: 1px solid var(--cb-accent) !important;
  background: transparent !important;
  color: var(--cb-accent) !important;
  font-weight: 600 !important;
}
.gradio-container button.secondary:hover {
  background: var(--cb-accent-soft) !important;
}
.gradio-container button.stop {
  border-radius: 10px !important;
  background: var(--cb-warn-soft) !important;
  border: 1px solid var(--cb-warn) !important;
  color: var(--cb-warn) !important;
  font-weight: 600 !important;
}
.gradio-container .block {
  border-radius: 12px !important;
}
#cb-patologias {
  border-radius: 12px;
  padding: 6px 10px;
}
.cb-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin: 8px 0 6px 0;
}
@media (max-width: 760px) {
  .cb-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.cb-kpi {
  padding: 14px 16px;
  border-radius: 14px;
  border: 1px solid var(--border-color-primary, #e7e5e4);
  border-left: 5px solid var(--cb-accent);
  background: var(--block-background-fill, #ffffff);
  box-shadow: 0 4px 14px rgba(28, 25, 23, 0.07);
}
.cb-kpi.cb-kpi-warn { border-left-color: var(--cb-warn); }
.cb-kpi-label {
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--body-text-color-subdued, #78716c);
  margin-bottom: 4px;
}
.cb-kpi-val {
  font-size: 28px;
  line-height: 1.1;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--body-text-color, #1c1917);
}
.cb-kpi-note {
  font-size: 12px;
  color: var(--body-text-color-subdued, #78716c);
  margin-top: 4px;
}
.cb-meta-bar {
  font-size: 12.5px;
  color: var(--body-text-color-subdued, #78716c);
  margin: 6px 0 8px 0;
}
#codebrim-tooltip {
  position: fixed;
  inset: auto;
  margin: 0;
  display: none;
  z-index: 2147483647;
  max-width: 340px;
  padding: 9px 12px;
  border-radius: 8px;
  background: rgba(28, 25, 23, 0.97);
  color: #fafaf9;
  border: 1px solid rgba(15, 118, 110, 0.55);
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
  font-size: 12.5px;
  line-height: 1.45;
  pointer-events: none;
}
#codebrim-tooltip:popover-open {
  display: block;
}
"""

JS_TOOLTIPS = """() => {
  if (window.__codebrimTipInit) return;
  window.__codebrimTipInit = true;
  const tip = document.createElement('div');
  tip.id = 'codebrim-tooltip';
  try { tip.setAttribute('popover', 'manual'); } catch (e) {}
  document.body.appendChild(tip);

  const TIPS_ID = {
    'tip-auto-files': 'Carregue 1 fotografia ou um lote inteiro sem rótulos. O sistema analisa tudo e ordena o que requer atenção.',
    'tip-auto-demo': 'Carrega 6 fotografias reais de pontes da validação para experimentar de imediato.',
    'tip-auto-run': 'Executa deteção de defeitos, verificação OOD, mapa de atenção DINOv2 e priorização do lote.',
    'tip-auto-caso': 'Indique o objetivo pretendido; o sistema seleciona automaticamente a estratégia mais adequada.',
    'tip-auto-est': 'Critério que ordena as imagens por prioridade. Passe o rato nas opções para ver quando usar cada uma.',
    'tip-auto-k': 'Número de destaques apresentados no topo da tabela (o ficheiro CSV inclui todas as imagens).',
    'tip-auto-grelha': '1×1 analisa a imagem inteira; 2×2 ou 3×3 divide fotografias grandes em zonas para captar fissuras finas.',
    'tip-auto-sel': 'Selecione qualquer imagem do lote para consultar mapa de atenção, probabilidades e vizinhos parecidos.',
    'tip-auto-xai': 'Mapa de atenção DINOv2 ([CLS] -> patches): regiões mais claras indicam onde o modelo concentrou a decisão.',
    'tip-auto-lbl': 'Probabilidades calibradas (T*=1.33) para as 6 classes. Uma imagem pode apresentar múltiplos defeitos.',
    'tip-auto-viz': 'Os 6 recortes já conhecidos do treino mais semelhantes a esta fotografia.',
    'tip-auto-df': 'Tabela ordenada da imagem mais prioritária para a menos urgente, com indicação de revisão e OOD.',
    'tip-auto-gal': 'Pré-visualização rápida das imagens prioritárias.',
    'tip-auto-csv': 'Descarregue o relatório completo em CSV com todas as imagens, probabilidades, OOD e prioridade.',
    'tip-al-caso': 'Escolha o objetivo do treino manual para aplicar automaticamente a estratégia recomendada.',
    'tip-al-est': 'Critério de Active Learning que seleciona o próximo recorte para anotação.',
    'tip-al-k': 'Número de recortes por ronda antes de re-treinar a cabeça linear.',
    'tip-al-rev': 'Desligado por omissão para evitar viés de ancoragem (Rosbach et al., 2026). Ligue apenas para teste.',
    'tip-al-anot': 'Identificador de quem anota (registado em runs/anotacoes.csv).',
    'tip-al-fila': 'Recalcula a fila de anotação com a estratégia e K escolhidos.',
    'tip-al-reset': 'Reinicia esta sessão para a Ronda 0 (319 recortes). Não apaga o ficheiro runs/anotacoes.csv.',
    'tip-al-gravar': 'Guarda os rótulos em runs/anotacoes.csv, adiciona o recorte a L e avança para o seguinte.',
    'tip-al-saltar': 'Avança sem gravar nem adicionar ruído a L (útil em imagens desfocadas ou ambíguas).',
    'tip-al-desfazer': 'Reverte a última gravação desta ronda e remove a última linha do CSV.',
    'tip-al-retreinar': 'Re-treina a cabeça linear com os novos rótulos em ~1-2 s, atualiza os gráficos e gera nova ronda.',
    'tip-al-curva': 'Macro-F1 na validação ao longo das rondas: acompanha a melhoria do modelo.',
    'tip-al-comp': 'Compara a frequência das classes em L face ao conjunto total (evidencia ganho em classes raras).'
  };

  const TIPS_TEXTO = [
    ['Inspeção Automática', 'Modo automático: carregue fotos ou um lote e receba diagnóstico, mapa de calor, prioridades e CSV.'],
    ['Treino Manual', 'Modo Active Learning: melhore o modelo em ~1 s anotando apenas os recortes escolhidos ronda a ronda.'],
    ['BALD', 'BALD (recomendada): melhor escolha global neste DINOv2 congelado (+0,0178 ΔALC); mede desacordo entre previsões.'],
    ['Entropia', 'Entropia: ideal para detetar defeitos raros como Eflorescência (enriquece 2,11× o conjunto rotulado).'],
    ['Margem', 'Margem: foca recortes perto da fronteira de decisão entre ter ou não ter defeito.'],
    ['CoreSet', 'CoreSet: diversidade geométrica pura. Ótima em CNN/ViT com fine-tuning, mas NÃO recomendada neste DINOv2 congelado.'],
    ['BADGE', 'BADGE: ideal para lotes grandes com fotos parecidas — junta incerteza e diversidade sem repetidos.'],
    ['Aleatória', 'Aleatória: seleção ao acaso usada apenas como linha de base de comparação.'],
    ['Melhor desempenho geral', 'Seleciona BALD (recomendada) — melhor equilíbrio global neste modelo.'],
    ['Detetar defeitos raros', 'Seleciona Entropia — maximiza descoberta de Eflorescência e classes pouco frequentes.'],
    ['Lote grande com fotos repetidas', 'Seleciona BADGE — escolhe imagens incertas evitando duplicados visuais.'],
    ['Focar fronteiras de decisão', 'Seleciona Margem — apanha casos mesmo em cima do limiar.'],
    ['Amostragem aleatória', 'Seleciona Aleatória — referência neutra sem critério ativo.']
  ];

  function acharTip(el) {
    let cur = el;
    while (cur && cur !== document.body) {
      if (cur.id && TIPS_ID[cur.id]) return TIPS_ID[cur.id];
      const txt = (cur.textContent || '').trim();
      if (txt.length > 0 && txt.length < 95 && cur.matches('button[role="tab"], li, [role="option"]')) {
        for (const [chave, msg] of TIPS_TEXTO) {
          if (txt.includes(chave)) return msg;
        }
      }
      cur = cur.parentElement;
    }
    return null;
  }

  function posicionar(e, el) {
    const opt = el && el.closest ? el.closest('[role="option"], ul.options li, .options li') : null;
    const w = tip.offsetWidth || 330;
    const h = tip.offsetHeight || 80;
    let left, top;
    if (opt) {
      const r = opt.getBoundingClientRect();
      left = r.right + 12;
      if (left + w > window.innerWidth - 10) left = r.left - w - 12;
      left = Math.max(8, Math.min(left, window.innerWidth - w - 8));
      top = Math.max(8, Math.min(r.top, window.innerHeight - h - 8));
    } else {
      left = Math.max(8, Math.min(e.clientX + 14, window.innerWidth - w - 8));
      top = Math.max(8, Math.min(e.clientY + 16, window.innerHeight - h - 8));
    }
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }

  function esconder() {
    try { if (tip.matches(':popover-open')) tip.hidePopover(); } catch (err) {}
    tip.style.display = 'none';
  }

  function mostrar(msg, e, el) {
    tip.textContent = msg;
    const isOpt = !!(el && el.closest && el.closest('[role="option"], ul.options li, .options li'));
    try {
      if (isOpt && tip.matches(':popover-open')) tip.hidePopover();
      if (!tip.matches(':popover-open')) tip.showPopover();
    } catch (err) {
      tip.style.display = 'block';
    }
    posicionar(e, el);
  }

  document.addEventListener('mouseover', (e) => {
    const msg = acharTip(e.target);
    if (!msg) { esconder(); return; }
    mostrar(msg, e, e.target);
  });

  document.addEventListener('mousemove', (e) => {
    const vis = tip.style.display === 'block' || tip.matches(':popover-open');
    if (vis) posicionar(e, e.target);
  });

  document.addEventListener('mouseout', (e) => {
    if (!e.relatedTarget || !acharTip(e.relatedTarget)) esconder();
  });

  document.addEventListener('scroll', esconder, true);
  document.addEventListener('mousedown', esconder, true);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') esconder(); });
}"""


def texto_estrategia(est: str) -> str:
    """Frase curta sobre o que a estrategia faz, quando usar e recomendacao."""
    i = INFO_ESTRATEGIAS.get(est)
    if i is None:
        return ""
    rec = INFO_ESTRATEGIAS[ESTRATEGIA_RECOMENDADA]["nome"]
    if est == "coreset":
        return (
            f"Aviso — **CoreSet:** {i['o_que']} **{i['quando']}** "
            f"Para este modelo ({MODELO_NOME} congelado), prefira **{rec}** ou **Entropia**."
        )
    if est == ESTRATEGIA_RECOMENDADA:
        return f"**{rec} (recomendada para {MODELO_NOME}):** {i['o_que']} {i['quando']}"
    return f"**{i['nome']}:** {i['o_que']} *{i['quando']}* (Padrão recomendado: **{rec}**)"


def html_header() -> str:
    """Cabeçalho editorial limpo com guia recolhível integrado."""
    linhas_tbl = []
    for e in ESTRATEGIAS_APP:
        i = INFO_ESTRATEGIAS[e]
        tag = " (recomendada)" if e == ESTRATEGIA_RECOMENDADA else ""
        linhas_tbl.append(
            f"<tr><td style='padding:5px 8px;border-bottom:1px solid var(--border-color-primary,#e2e8f0)'><b>{i['nome']}{tag}</b></td>"
            f"<td style='padding:5px 8px;border-bottom:1px solid var(--border-color-primary,#e2e8f0)'>{i['o_que']}</td>"
            f"<td style='padding:5px 8px;border-bottom:1px solid var(--border-color-primary,#e2e8f0)'>{i['quando']}</td></tr>"
        )
    tabela = "".join(linhas_tbl)
    return f"""
<div id="codebrim-header">
  <div class="cb-brand">
    <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">
      <rect width="36" height="36" rx="9" fill="#0f766e"/>
      <path d="M6 25h24M8 25v-6a10 10 0 0 1 20 0v6M13 25v-4a5 5 0 0 1 10 0v4" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round"/>
    </svg>
    <div>
      <div class="cb-title">CODEBRIM Inspector</div>
      <div class="cb-sub">Assistente de Anotação Ativa e Inspeção de Betão · {MODELO_NOME}</div>
    </div>
  </div>
  <div class="cb-right">
    <span class="cb-badge">Protótipo experimental · Não substitui inspeção regulamentar</span>
    <details style="text-align:left;">
      <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:#5eead4;user-select:none;text-align:right;">
        Guia rápido do sistema
      </summary>
      <div style="margin-top:8px;padding:12px 14px;border:1px solid var(--border-color-primary,#cbd5e1);
          border-radius:8px;background:var(--background-fill-secondary,#f8fafc);
          color:var(--body-text-color,#0f172a);line-height:1.45;font-size:13px;max-width:780px;">
        <p style="margin:0 0 6px 0;"><b>Fluxo de utilização:</b></p>
        <ul style="margin:0 0 10px 18px;padding:0">
          <li><b>Inspeção Automática:</b> carregue 1 imagem ou um lote sem rótulos para obter defeitos, mapa de atenção, OOD e CSV prioritário.</li>
          <li><b>Treino Manual (Active Learning):</b> anote os recortes escolhidos e atualize a cabeça linear em ~1 s; as melhorias alimentam logo a Aba 1.</li>
        </ul>
        <p style="margin:0 0 6px 0;"><b>Qual estratégia escolher?</b> (passe o rato nos botões para ajuda contextual)</p>
        <table style="width:100%;border-collapse:collapse;font-size:12.5px;">
          <thead><tr style="text-align:left;border-bottom:2px solid var(--border-color-primary,#cbd5e1)">
            <th style="padding:4px 8px">Estratégia</th><th style="padding:4px 8px">O que faz</th><th style="padding:4px 8px">Quando escolher</th>
          </tr></thead>
          <tbody>{tabela}</tbody>
        </table>
      </div>
    </details>
  </div>
</div>
"""


def html_resumo_inicial(tem_exemplos: bool = True) -> str:
    dica = (
        "Pronto para análise. Carregue imagens à esquerda ou clique em <b>Carregar 6 exemplos</b>."
        if tem_exemplos
        else "Modo Cloud ativo (dataset CODEBRIM não redistribuído por licença). Carregue 1 ou mais fotografias à esquerda e clique em <b>Analisar imagens</b>."
    )
    return (
        "<div class='cb-meta-bar' style='padding:10px 14px;border-radius:8px;"
        "border:1px dashed var(--border-color-primary,#cbd5e1);'>"
        f"{dica}</div>"
    )


def html_resumo_kpis(
    n_total: int, n_def: int, n_crit: int, n_rev: int, n_ood: int, nome_est: str, n_lab: int, grelha: int, n_k: int
) -> str:
    return f"""
<div class="cb-kpi-grid">
  <div class="cb-kpi">
    <div class="cb-kpi-label">Imagens analisadas</div>
    <div class="cb-kpi-val">{n_total}</div>
    <div class="cb-kpi-note">Grelha {grelha}×{grelha} · topo {n_k} no relatório</div>
  </div>
  <div class="cb-kpi cb-kpi-warn">
    <div class="cb-kpi-label">Com defeito / Críticas</div>
    <div class="cb-kpi-val">{n_def} / {n_total}</div>
    <div class="cb-kpi-note">{n_crit} com Corrosão ou Armadura Exposta</div>
  </div>
  <div class="cb-kpi">
    <div class="cb-kpi-label">Revisão humana</div>
    <div class="cb-kpi-val">{n_rev}</div>
    <div class="cb-kpi-note">Probabilidade perto do limiar (±0,15)</div>
  </div>
  <div class="cb-kpi cb-kpi-warn">
    <div class="cb-kpi-label">Fora do padrão (OOD)</div>
    <div class="cb-kpi-val">{n_ood}</div>
    <div class="cb-kpi-note">Resolução, rácio ou cosseno &lt; limiar p1</div>
  </div>
</div>
<div class="cb-meta-bar">
  Estratégia aplicada: <b>{nome_est}</b> · Conjunto rotulado ativo <b>|L|={n_lab}</b> · CSV completo disponível abaixo.
</div>
"""



def _descrever_razao(
    estrategia: str,
    probs: np.ndarray,
    limiares: np.ndarray,
    ent: float,
    score_val: float,
) -> str:
    """Frase simples sobre porque este recorte foi escolhido (nao revela o que o modelo preve)."""
    frases = {
        "entropia": "O modelo está muito indeciso sobre este recorte.",
        "margem": "O modelo está quase a mudar de opinião sobre este recorte.",
        "bald": "As várias previsões do modelo discordam muito entre si neste recorte.",
        "coreset": "Este recorte é muito diferente dos que já foram anotados.",
        "badge": "Este recorte é incerto e diferente dos já anotados.",
        "aleatoria": "Escolhido ao acaso.",
    }
    return frases.get(estrategia, estrategia)


def _dica_modelo(probs: np.ndarray, limiares: np.ndarray) -> str:
    """Frase sobre a patologia de que o modelo suspeita (so mostrada quando a sugestao esta revelada)."""
    p_efl = float(probs[C.CLASSES.index("Efflorescence")])
    p_cor = float(probs[C.CLASSES.index("CorrosionStain")])
    p_exp = float(probs[C.CLASSES.index("ExposedBars")])
    if p_efl >= max(0.20, float(limiares[C.CLASSES.index("Efflorescence")]) * 0.8):
        return "O modelo suspeita de Eflorescência, uma patologia pouco frequente nos dados."
    if max(p_cor, p_exp) >= 0.25:
        crit = "Corrosão" if p_cor >= p_exp else "Armadura Exposta"
        return f"O modelo suspeita de {crit}, uma patologia crítica."
    return ""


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
            columns=["ordem", "idx", "path", "grupo", "incerteza", "razao", "dica_modelo", "previsto_oculto", "anotado"]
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
                "dica_modelo": _dica_modelo(probs, limiares),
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
                "Já anotados (n)": cnt_l,
                "% nos já anotados": round(100.0 * cnt_l / max(1, len(lab)), 1),
                "% em todos os recortes": round(100.0 * cnt_p / max(1, len(pool)), 1),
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
    ax.plot(fracs, f1s, marker="o", lw=2.0, color="#0f766e", label="Macro-F1 (validação)")
    for h in historico:
        ax.annotate(f"R{h['ronda']}", (h["fracao"] * 100, h["f1_val"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Fração do pool rotulada (%)")
    ax.set_ylabel("Macro-F1 na validação")
    ax.set_title("Evolução do modelo", loc="right", fontsize=10)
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
    ax.barh(y_pos - h / 2, df_comp["% em todos os recortes"], height=h, color="#a8a29e", label="Todos os recortes")
    ax.barh(y_pos + h / 2, df_comp["% nos já anotados"], height=h, color="#0f766e", label=f"Já anotados (n={len(lab)})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_comp["Classe"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Frequência de positivos (%)")
    ax.set_title("Recortes já anotados vs. todos os recortes", loc="right", fontsize=10)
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
        return sessao, "Fila terminada — clique em 'Atualizar o modelo (~1 s)' ou 'Atualizar fila'."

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
        return sessao, "Fila terminada — clique em 'Atualizar o modelo (~1 s)' ou 'Atualizar fila'."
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
        cols_fila = ["ordem", "idx", "path", "grupo", "incerteza", "razao", "dica_modelo", "previsto_oculto", "anotado"]
        fila_df = pd.DataFrame(dados.get("fila", []))
        if fila_df.empty:
            fila_df = pd.DataFrame(columns=cols_fila)
        else:
            for col_txt in ("previsto_oculto", "dica_modelo"):
                if col_txt in fila_df.columns:
                    fila_df[col_txt] = fila_df[col_txt].fillna("")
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
        f"🔁 Modelo atualizado em **{dt:.2f}s** (Ronda {ronda_nova} · |L|={len(sessao['lab'])} · "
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
        dica = _dica_modelo(P_cal[i], modelo.limiares)
        if dica:
            razao += " " + dica
        if ood["ood"]:
            razao = "⚠️ IMAGEM DIFERENTE DAS DE TREINO — " + razao
        nome_arq = Path(str(caminhos[i])).name
        linhas.append(
            {
                "Ordem": pos,
                "Ficheiro": nome_arq,
                "Defeitos previstos": ", ".join(dec) or "Nenhum acima do limiar",
                "Prioridade": round(float(sc), 4),
                "Diferente das de treino": "Sim (" + "; ".join(ood["razoes"]) + ")" if ood["ood"] else f"Não (cos={ood['max_cos']:.3f})",
                "Razão": razao,
            }
        )
        galeria.append((str(caminhos[i]), f"#{pos} {nome_arq}"))
    return pd.DataFrame(linhas), galeria


# --------------------------------------------------------------------------------------
# Analise automatica de fotos / dataset (Modo Empresarial — Aba 1)
# --------------------------------------------------------------------------------------
def exemplos_demonstracao(df: pd.DataFrame | None = None, va: np.ndarray | None = None) -> list[str]:
    """Seleciona 6 recortes reais diversos da validacao para demonstracao em 1 clique."""
    if df is None or va is None:
        _, _, df = carregar_caracteristicas()
        va = np.flatnonzero(df.split.values == "val")
    alvos = ["Efflorescence", "ExposedBars", "CorrosionStain", "Crack", "Spallation", "Background"]
    usados: set[int] = set()
    caminhos: list[str] = []
    for alvo in alvos:
        for idx in va:
            ii = int(idx)
            if ii in usados:
                continue
            rotulos = str(df.label.iloc[ii]).split("|")
            if alvo in rotulos:
                p_img = C.caminho_imagem(df.path.iloc[ii])
                if p_img.exists():
                    usados.add(ii)
                    caminhos.append(str(p_img))
                    break
    return caminhos


def analisar_dataset_automatico(
    arquivos,
    estrategia: str = "bald",
    k: int = 10,
    grelha: int = 1,
    seed: int = 0,
    lab_atual: np.ndarray | None = None,
    Y_atual: np.ndarray | None = None,
    caminho_csv: Path = RELATORIO_LOTE,
) -> dict:
    """Analisa 1 foto ou um lote inteiro: defeitos, OOD, zonas, prioridade e CSV exportavel."""
    import inferencia
    import torch

    if not arquivos:
        return {
            "resumo_md": "Carregue 1 ou mais imagens (ou clique em **Carregar 6 exemplos**) para iniciar a análise.",
            "resumo_html": html_resumo_inicial(),
            "df": pd.DataFrame(),
            "galeria": [],
            "csv_path": None,
            "itens": [],
            "escolhas": [],
        }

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
    g = max(1, int(grelha))
    embs = []
    probs_cal = []
    oods = []
    zonas_por_img = []
    zona_top_por_img = []

    for p in caminhos:
        z_img = modelo.embedding(p)
        embs.append(z_img)
        if g <= 1:
            p_cal = modelo.prever_calibrado_de_embedding(z_img)
            ood = modelo.avaliar_ood(p, z_img, Fp)
            zonas_por_img.append([])
            zona_top_por_img.append("")
        else:
            fatias = inferencia.fatiar_imagem(p, grelha=g)
            linhas_z = []
            p_max = np.zeros(C.N_CLASSES, dtype=np.float32)
            ent_top = -1.0
            nome_top = fatias[0][0]
            razoes_ood_z: list[str] = []
            min_cos = 1.0
            for nome_f, crop in fatias:
                zf = modelo.embedding(crop)
                pf = modelo.prever_calibrado_de_embedding(zf)
                oodf = modelo.avaliar_ood(crop, zf, Fp)
                entf = float(probe.incerteza_entropia(pf[None])[0])
                p_max = np.maximum(p_max, pf)
                min_cos = min(min_cos, float(oodf["max_cos"]))
                if oodf["ood"]:
                    razoes_ood_z.extend(oodf["razoes"])
                if entf > ent_top:
                    ent_top = entf
                    nome_top = nome_f
                decf = [NOMES_CLASSES_PT[c] for c in modelo.decidir(pf)]
                linhas_z.append(
                    {
                        "Zona": nome_f,
                        "Defeitos previstos": ", ".join(decf) or "Nenhum",
                        "Entropia": round(entf, 3),
                        "Diferente das de treino": "Sim" if oodf["ood"] else f"Não ({oodf['max_cos']:.3f})",
                    }
                )
            p_cal = p_max
            ood_img = modelo.avaliar_ood(p, z_img, Fp)
            razoes_unicas = list(dict.fromkeys(list(ood_img["razoes"]) + razoes_ood_z))
            ood = {
                "ood": bool(razoes_unicas),
                "max_cos": round(min(float(ood_img["max_cos"]), min_cos), 4),
                "limiar_cos": ood_img["limiar_cos"],
                "resolucao": ood_img["resolucao"],
                "razoes": razoes_unicas[:3],
            }
            df_z = pd.DataFrame(linhas_z).sort_values("Entropia", ascending=False)
            zonas_por_img.append(df_z.to_dict(orient="records"))
            zona_top_por_img.append(nome_top)
        probs_cal.append(p_cal)
        oods.append(ood)

    Fc = np.stack(embs).astype(np.float32)
    P_cal = np.stack(probs_cal)
    rng = np.random.default_rng(seed)
    n_total = len(caminhos)
    n_k = min(int(k), n_total)

    if estrategia == "coreset":
        dmin = ((Fc[:, None, :] - F[lab_ref][None, :, :]) ** 2).sum(-1).min(1)
        ordem_loc, scores_ord = [], []
        d_atual = dmin.copy()
        for _ in range(n_total):
            j = int(np.argmax(d_atual))
            ordem_loc.append(j)
            scores_ord.append(float(d_atual[j]))
            d_atual = np.minimum(d_atual, ((Fc - Fc[j]) ** 2).sum(1))
        idxs_all = np.array(ordem_loc, dtype=int)
        scores_all = np.array(scores_ord, dtype=float)
    elif estrategia == "badge":
        P = probe.probabilidades(m_base, Fc)
        Yhat = (P >= 0.5).astype(np.float32)
        G = ((P - Yhat)[:, :, None] * Fc[:, None, :]).reshape(len(Fc), -1)
        idxs_all = al._kmeans_pp(G, n_total, rng)
        scores_all = np.array([float(np.linalg.norm(G[i])) for i in idxs_all], dtype=float)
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
        idxs_all = np.argsort(-sc)
        scores_all = sc[idxs_all]

    ents = probe.incerteza_entropia(P_cal)
    MARGEM_REV = 0.15
    linhas_csv = []
    linhas_top = []
    galeria_top = []
    itens = []
    escolhas = []
    n_def, n_crit, n_rev, n_ood = 0, 0, 0, 0

    for pos, (i, sc) in enumerate(zip(idxs_all, scores_all), start=1):
        dec_raw = modelo.decidir(P_cal[i])
        dec_pt = [NOMES_CLASSES_PT[c] for c in dec_raw]
        incerta = [c for c, pc, t in zip(C.CLASSES, P_cal[i], modelo.limiares) if abs(pc - t) < MARGEM_REV]
        criticas = [c for c in dec_raw if c in ("CorrosionStain", "ExposedBars")]
        if any(c != "Background" for c in dec_raw):
            n_def += 1
        if criticas:
            n_crit += 1
        if incerta:
            n_rev += 1
        ood = oods[i]
        if ood["ood"]:
            n_ood += 1

        razao = _descrever_razao(estrategia, P_cal[i], modelo.limiares, float(ents[i]), float(sc))
        dica = _dica_modelo(P_cal[i], modelo.limiares)
        if dica:
            razao += " " + dica
        if ood["ood"]:
            razao = "⚠️ IMAGEM DIFERENTE DAS DE TREINO — " + razao

        nome_arq = Path(str(caminhos[i])).name
        registo_tbl = {
            "Ordem": pos,
            "Ficheiro": nome_arq,
            "Defeitos previstos": ", ".join(dec_pt) or "Nenhum acima do limiar",
            "Revisão humana": ("⚠️ Sim (" + ", ".join(NOMES_CLASSES_PT[c] for c in incerta) + ")") if incerta else "Não",
            "Prioridade": round(float(sc), 4),
            "Diferente das de treino": "Sim (" + "; ".join(ood["razoes"]) + ")" if ood["ood"] else f"Não (cos={ood['max_cos']:.3f})",
            "Razão": razao,
        }
        linhas_csv.append(registo_tbl)
        if pos <= n_k:
            linhas_top.append(registo_tbl)
            galeria_top.append((str(caminhos[i]), f"#{pos} {nome_arq}"))

        rotulo_sel = f"#{pos} · {nome_arq}"
        escolhas.append((rotulo_sel, pos - 1))
        itens.append(
            {
                "ordem": pos,
                "caminho": str(caminhos[i]),
                "ficheiro": nome_arq,
                "probs": [float(v) for v in P_cal[i].tolist()],
                "z": [float(v) for v in Fc[i].tolist()],
                "grelha": g,
                "ood": ood,
                "decididas": dec_raw,
                "incerta": incerta,
                "criticas": criticas,
                "entropia": float(ents[i]),
                "score": float(sc),
                "razao": razao,
                "zonas": zonas_por_img[i],
                "zona_top": zona_top_por_img[i],
            }
        )

    Path(caminho_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas_csv).to_csv(caminho_csv, index=False, encoding="utf-8")

    nome_est = INFO_ESTRATEGIAS.get(estrategia, {}).get("nome", estrategia)
    resumo_md = (
        f"### Resumo — {n_total} imagem(ns) analisada(s)\n"
        f"- **Com defeito detetado:** {n_def}/{n_total} · **Críticas (Corrosão / Armadura Exposta):** {n_crit}\n"
        f"- **Revisão humana (perto do limiar):** {n_rev} · **Fora do padrão do treino (OOD):** {n_ood}\n"
        f"- **Priorização:** `{nome_est}` (`|L|={len(lab_ref)}`, grelha `{g}×{g}`) — topo de **{n_k}** destaques; CSV completo disponível."
    )
    resumo_html = html_resumo_kpis(n_total, n_def, n_crit, n_rev, n_ood, nome_est, len(lab_ref), g, n_k)
    return {
        "resumo_md": resumo_md,
        "resumo_html": resumo_html,
        "df": pd.DataFrame(linhas_top),
        "galeria": galeria_top,
        "csv_path": str(caminho_csv),
        "itens": itens,
        "escolhas": escolhas,
    }


def inspecionar_item_detalhe(item: dict | None, modelo_inf, dados_fixos: dict, Fp_treino: np.ndarray) -> tuple:
    """Devolve (probs_dict, xai_img, detalhe_md, df_zonas, galeria_vizinhos) para 1 item analisado."""
    import inferencia as inf

    if item is None:
        return {}, None, "Carregue e analise imagens para ver o Raio-X.", pd.DataFrame(), []

    p = np.asarray(item["probs"], dtype=np.float32)
    z = np.asarray(item["z"], dtype=np.float32)
    g = int(item.get("grelha", 1))
    ood = item["ood"]
    decididas = item["decididas"]
    incerta = item["incerta"]
    ent = float(item["entropia"])

    if g <= 1 or not item.get("zona_top"):
        _, mapa = modelo_inf.embedding_e_atencao(item["caminho"])
        xai_img = inf.sobrepor_atencao(item["caminho"], mapa)
        nota_zona = "Mapa de atenção na imagem inteira."
    else:
        fatias = dict(inf.fatiar_imagem(item["caminho"], grelha=g))
        crop_alvo = fatias.get(item["zona_top"], item["caminho"])
        _, mapa = modelo_inf.embedding_e_atencao(crop_alvo)
        xai_img = inf.sobrepor_atencao(crop_alvo, mapa)
        nota_zona = f"Fatiamento `{g}×{g}`: mapa focado na zona mais incerta (**{item['zona_top']}**)."

    ood_txt = (
        f"⚠️ **Imagem diferente das de treino (OOD):** {'; '.join(ood['razoes'])}"
        if ood["ood"]
        else f"✅ **Parecida com as imagens de treino:** resolução {ood['resolucao'][0]}×{ood['resolucao'][1]} px · cos max `{ood['max_cos']:.3f}` ≥ `{ood['limiar_cos']:.3f}`"
    )
    txt = (
        f"**Ficheiro:** `{item['ficheiro']}` (Prioridade **#{item['ordem']}**)\n\n"
        f"**Classes decididas (limiar próprio por classe):** "
        f"{', '.join(NOMES_CLASSES_PT[c] for c in decididas) or 'nenhuma'}\n\n"
        f"**Entropia média:** {ent:.3f} (máx. 0,693) · "
        + (f"⚠️ **Rever por humano** — perto do limiar em: {', '.join(NOMES_CLASSES_PT[c] for c in incerta)}." if incerta else "Sem classes perto do limiar.")
        + f"\n\n{ood_txt}\n\n"
        + f"**XAI:** {nota_zona}\n\n"
        + f"*Modelo: {modelo_inf.meta.get('extrator')} congelado + cabeça linear (T*={modelo_inf.temperatura:.2f}, Macro-F1 val={modelo_inf.meta.get('f1_val')}).*"
    )

    sims = Fp_treino @ z
    viz = np.argsort(-sims)[:6]
    galeria_viz = []
    for j in viz:
        p_viz = C.caminho_imagem(dados_fixos["df"].path.values[dados_fixos["pool"][j]])
        if p_viz.exists():
            lbl_pt = "|".join(NOMES_CLASSES_PT[c] for c in dados_fixos["df"].label.values[dados_fixos["pool"][j]].split("|"))
            galeria_viz.append((str(p_viz), lbl_pt))
    if not galeria_viz:
        refs = []
        for j in viz[:3]:
            nome_ref = Path(str(dados_fixos["df"].path.values[dados_fixos["pool"][j]])).name
            lbl_ref = "|".join(NOMES_CLASSES_PT[c] for c in dados_fixos["df"].label.values[dados_fixos["pool"][j]].split("|"))
            refs.append(f"`{nome_ref}` ({lbl_ref}, cos={float(sims[j]):.3f})")
        txt += "\n\n**Referências de treino mais próximas (sem fotos locais neste servidor):** " + " · ".join(refs)
    df_zonas = pd.DataFrame(item.get("zonas", []))
    return {NOMES_CLASSES_PT[c]: float(v) for c, v in zip(C.CLASSES, p)}, xai_img, txt, df_zonas, galeria_viz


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
            f"Clique em **Atualizar o modelo agora** (pendentes: {sessao['novos_desde_treino']}) "
            "para atualizar o modelo, a curva em validação e gerar a próxima ronda."
        )
        return (None,) + tuple(False for _ in C.CLASSES) + (nota, "", tabela_fila)

    r = fila.iloc[i]
    sessao["t0"] = time.time()
    nota = (
        f"**Recorte {int(r['ordem'])} de {len(fila)}** (Ronda {sessao['ronda']} · "
        f"|L|={len(sessao['lab'])} · estratégia `{sessao['estrategia']}`)"
    )
    razao_md = f"Razão da seleção: {r['razao']}"
    if revelar:
        dica = str(r["dica_modelo"]) if "dica_modelo" in r.index and pd.notna(r["dica_modelo"]) else ""
        if dica:
            razao_md += f" {dica}"
        sugs = [
            NOMES_CLASSES_PT.get(c, c)
            for c in (str(r["previsto_oculto"]).split("|") if pd.notna(r["previsto_oculto"]) and r["previsto_oculto"] else [])
        ]
        nota += f"\n\n🤖 **Sugestão do modelo (condição de teste de ancoragem):** {', '.join(sugs) if sugs else 'Nenhuma'}"
    img_p = C.caminho_imagem(r["path"])
    img_val = str(img_p) if img_p.exists() else None
    if img_val is None:
        nota += (
            "\n\n> **Modo Cloud:** o dataset CODEBRIM (15,5 GB) não é redistribuído por licença académica "
            "(`data/raw/` ausente neste servidor); a anotação visual completa com os recortes funciona "
            "localmente e a **Inspeção Automática** (Aba 1) aceita quaisquer fotos."
        )
    return (img_val,) + tuple(False for _ in C.CLASSES) + (nota, razao_md, tabela_fila)


def servir(
    revelar: bool = False,
    anotador: str = "anon",
    share: bool = False,
    porta: int | None = None,
    cloud: bool = False,
    server_name: str | None = None,
):
    """Interface Gradio completa do P2-D3: Aba 1 (Inspecao Automatica) e Aba 2 (Treino Manual AL)."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio não está instalado. Execute `pip install gradio`.")
        return 1

    import inferencia

    em_cloud = bool(
        cloud or os.environ.get("SPACE_ID") or os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_NAME")
    )
    if server_name is None and em_cloud:
        server_name = os.environ.get("GRADIO_SERVER_NAME") or "0.0.0.0"
    if porta is None and (em_cloud or os.environ.get("GRADIO_SERVER_PORT")):
        porta = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)
    if em_cloud:
        share = False

    modelo_inf = inferencia.carregar_modelo()
    sessao_base = criar_sessao(estrategia=ESTRATEGIA_RECOMENDADA, k=15, seed=0)
    # Arrays grandes/imutaveis ficam em closure fora do gr.State para evitar deepcopy pesado por evento.
    dados_fixos = {k: sessao_base[k] for k in ("F", "Y_orig", "df", "pool", "va")}
    sessao_leve_inicial = {k: v for k, v in sessao_base.items() if k not in dados_fixos}
    Fp_treino = dados_fixos["F"][dados_fixos["pool"]]
    exemplos_demo = exemplos_demonstracao(dados_fixos["df"], dados_fixos["va"])

    def _hidratar(sess_leve: dict | None) -> dict:
        if sess_leve is None:
            return dict(sessao_base)
        return {**dados_fixos, **sess_leve}

    def _desidratar(sess: dict) -> dict:
        return {k: v for k, v in sess.items() if k not in dados_fixos}

    def _caso_de_est(est: str) -> str:
        return next((k for k, v in CASO_PARA_ESTRATEGIA.items() if v == est), "geral")

    with gr.Blocks(title="CODEBRIM Inspector — Assistente de Anotação Ativa") as app:
        gr.HTML(html_header())

        sessao_state = gr.State(sessao_leve_inicial)
        auto_itens_state = gr.State([])

        with gr.Tabs():
            # ---------------- Aba 1 (Principal): Inspeção Automática de Fotos / Dataset ----------------
            with gr.Tab("Inspeção Automática"):
                gr.Markdown(
                    "Carregue **1 fotografia** ou um **lote sem rótulos**: deteta patologias, sinaliza imagens fora do padrão, mostra onde o modelo focou e ordena prioridades."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        auto_files = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="Carregar 1 foto ou lote de imagens",
                            elem_id="tip-auto-files",
                        )
                        with gr.Row():
                            btn_auto_demo = gr.Button(
                                "Carregar 6 exemplos",
                                variant="secondary",
                                elem_id="tip-auto-demo",
                                visible=bool(exemplos_demo),
                            )
                            btn_auto_run = gr.Button("Analisar imagens", variant="primary", elem_id="tip-auto-run")
                    with gr.Column(scale=5):
                        auto_caso = gr.Dropdown(
                            choices=CASOS_USO,
                            value="geral",
                            label="Objetivo pretendido (escolhe a estratégia ideal)",
                            elem_id="tip-auto-caso",
                        )
                        auto_est = gr.Dropdown(
                            choices=ESTRATEGIAS_DD,
                            value=ESTRATEGIA_RECOMENDADA,
                            label="Estratégia de priorização",
                            elem_id="tip-auto-est",
                        )
                        auto_est_md = gr.Markdown(texto_estrategia(ESTRATEGIA_RECOMENDADA))
                        with gr.Row():
                            auto_k = gr.Slider(
                                1, 30, value=10, step=1,
                                label="Destaques no topo da tabela",
                                info=INFO_K_CURTA,
                                elem_id="tip-auto-k",
                            )
                            auto_grelha = gr.Slider(
                                1, 3, value=1, step=1,
                                label="Dividir em zonas (1=inteira, 2=2×2, 3=3×3)",
                                elem_id="tip-auto-grelha",
                            )

                auto_resumo_ui = gr.HTML(html_resumo_inicial(bool(exemplos_demo)))

                gr.HTML("<div class='cb-section-title'>Inspeção detalhada da imagem selecionada</div>")
                with gr.Row():
                    auto_sel = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Selecionar imagem do lote",
                        elem_id="tip-auto-sel",
                    )
                with gr.Row():
                    auto_img_xai = gr.Image(
                        label="Mapa de atenção DINOv2 ([CLS] → patches)",
                        height=280,
                        elem_id="tip-auto-xai",
                    )
                    with gr.Column():
                        auto_lbl = gr.Label(
                            num_top_classes=6,
                            label="Probabilidades calibradas (multi-rótulo)",
                            elem_id="tip-auto-lbl",
                        )
                        auto_detalhe_md = gr.Markdown("")
                auto_tabela_zonas = gr.Dataframe(
                    label="Previsão por zona (quando dividida em 2×2 ou 3×3)",
                    interactive=False,
                    visible=False,
                )
                auto_vizinhos = gr.Gallery(
                    label="6 recortes de treino mais semelhantes",
                    columns=6,
                    height=180,
                    elem_id="tip-auto-viz",
                    visible=bool(exemplos_demo),
                )

                gr.HTML("<div class='cb-section-title'>Fila de prioridades e exportação</div>")
                auto_df = gr.Dataframe(
                    label="Imagens ordenadas para revisão",
                    interactive=False,
                    elem_id="tip-auto-df",
                )
                with gr.Row():
                    auto_gal = gr.Gallery(
                        label="Destaques prioritários",
                        columns=6,
                        height=180,
                        elem_id="tip-auto-gal",
                        scale=4,
                    )
                    auto_csv_file = gr.File(
                        label="Relatório completo (CSV)",
                        interactive=False,
                        elem_id="tip-auto-csv",
                        scale=1,
                    )

                def _executar_auto(sess_leve, arqs, est, kv, gv):
                    sess = _hidratar(sess_leve)
                    res = analisar_dataset_automatico(
                        arqs,
                        estrategia=est,
                        k=int(kv),
                        grelha=int(gv),
                        lab_atual=sess["lab"],
                        Y_atual=sess["Y_sessao"],
                    )
                    itens = res["itens"]
                    escolhas = res["escolhas"]
                    primeiro = itens[0] if itens else None
                    probs_d, xai_img, det_md, df_z, viz_gal = inspecionar_item_detalhe(
                        primeiro, modelo_inf, dados_fixos, Fp_treino
                    )
                    dd_upd = gr.Dropdown(choices=escolhas, value=(0 if itens else None))
                    z_upd = gr.Dataframe(value=df_z, visible=(not df_z.empty))
                    viz_upd = gr.Gallery(value=viz_gal, visible=bool(viz_gal))
                    return (
                        itens,
                        res["resumo_html"],
                        dd_upd,
                        probs_d,
                        xai_img,
                        det_md,
                        z_upd,
                        viz_upd,
                        res["df"],
                        res["galeria"],
                        res["csv_path"],
                    )

                def on_auto_demo(sess_leve, est, kv, gv):
                    saidas = _executar_auto(sess_leve, exemplos_demo, est, kv, gv)
                    return (exemplos_demo,) + saidas

                def on_auto_selecionar(itens, idx_sel):
                    if not itens or idx_sel is None:
                        return (
                            {},
                            None,
                            "",
                            gr.Dataframe(value=pd.DataFrame(), visible=False),
                            gr.Gallery(value=[], visible=False),
                        )
                    pos = int(idx_sel)
                    if pos < 0 or pos >= len(itens):
                        return (
                            {},
                            None,
                            "",
                            gr.Dataframe(value=pd.DataFrame(), visible=False),
                            gr.Gallery(value=[], visible=False),
                        )
                    probs_d, xai_img, det_md, df_z, viz_gal = inspecionar_item_detalhe(
                        itens[pos], modelo_inf, dados_fixos, Fp_treino
                    )
                    return (
                        probs_d,
                        xai_img,
                        det_md,
                        gr.Dataframe(value=df_z, visible=(not df_z.empty)),
                        gr.Gallery(value=viz_gal, visible=bool(viz_gal)),
                    )

                def _aplicar_caso(caso_val):
                    est = CASO_PARA_ESTRATEGIA.get(caso_val, ESTRATEGIA_RECOMENDADA)
                    return est, texto_estrategia(est)

                auto_caso.change(_aplicar_caso, auto_caso, [auto_est, auto_est_md])
                auto_est.change(texto_estrategia, auto_est, auto_est_md)

                saidas_auto = [
                    auto_itens_state,
                    auto_resumo_ui,
                    auto_sel,
                    auto_lbl,
                    auto_img_xai,
                    auto_detalhe_md,
                    auto_tabela_zonas,
                    auto_vizinhos,
                    auto_df,
                    auto_gal,
                    auto_csv_file,
                ]
                btn_auto_run.click(_executar_auto, [sessao_state, auto_files, auto_est, auto_k, auto_grelha], saidas_auto)
                btn_auto_demo.click(on_auto_demo, [sessao_state, auto_est, auto_k, auto_grelha], [auto_files] + saidas_auto)
                auto_sel.change(
                    on_auto_selecionar,
                    [auto_itens_state, auto_sel],
                    [auto_lbl, auto_img_xai, auto_detalhe_md, auto_tabela_zonas, auto_vizinhos],
                )

            # ---------------- Aba 2: Treino Manual (Active Learning) ----------------
            with gr.Tab("Treino Manual (Active Learning)"):
                gr.HTML("<div class='cb-section-title'>Anotação ativa ronda a ronda</div>")
                gr.Markdown(
                    "Por omissão, a previsão do modelo fica oculta para não influenciar a decisão (*Rosbach et al., 2026*). "
                    "As anotações adicionadas aqui atualizam também a priorização na aba Automática."
                )
                with gr.Row():
                    al_caso = gr.Dropdown(
                        choices=CASOS_USO,
                        value="geral",
                        label="Objetivo da ronda",
                        elem_id="tip-al-caso",
                        scale=2,
                    )
                    est_dd = gr.Dropdown(
                        choices=ESTRATEGIAS_DD,
                        value=ESTRATEGIA_RECOMENDADA,
                        label="Estratégia",
                        elem_id="tip-al-est",
                        scale=2,
                    )
                with gr.Row():
                    k_sl = gr.Slider(
                        5, 40, value=15, step=1,
                        label="Recortes por ronda",
                        info=INFO_K_CURTA,
                        elem_id="tip-al-k",
                        scale=2,
                    )
                    rev_cb = gr.Checkbox(
                        value=revelar,
                        label="Revelar sugestão (teste ancoragem)",
                        elem_id="tip-al-rev",
                        scale=2,
                    )
                    anot_tb = gr.Textbox(value=anotador, label="Anotador", elem_id="tip-al-anot", scale=1)
                    btn_fila = gr.Button("Atualizar fila", variant="secondary", elem_id="tip-al-fila", scale=1)
                    btn_reset = gr.Button("Reiniciar sessão", variant="stop", elem_id="tip-al-reset", scale=1)
                est_info_md = gr.Markdown(texto_estrategia(ESTRATEGIA_RECOMENDADA))

                with gr.Row():
                    with gr.Column(scale=5):
                        img_anot = gr.Image(type="filepath", label="Recorte prioritário a anotar", height=340)
                        nota_md = gr.Markdown("")
                        razao_md = gr.Markdown("")
                    with gr.Column(scale=5):
                        gr.HTML("<div class='cb-section-title'>Patologias presentes neste recorte</div>")
                        caixas: list = [None] * len(C.CLASSES)
                        with gr.Group(elem_id="cb-patologias"):
                            for idx_c in range(len(C.CLASSES)):
                                caixas[idx_c] = gr.Checkbox(label=NOMES_CLASSES_PT[C.CLASSES[idx_c]])
                        with gr.Row():
                            btn_gravar = gr.Button("Gravar e próximo", variant="primary", elem_id="tip-al-gravar", scale=2)
                            btn_saltar = gr.Button("Saltar", variant="secondary", elem_id="tip-al-saltar", scale=1)
                            btn_desfazer = gr.Button("Desfazer", variant="secondary", elem_id="tip-al-desfazer", scale=1)
                        btn_retreinar = gr.Button("Atualizar modelo (~1 s)", variant="secondary", elem_id="tip-al-retreinar")
                        estado_op_md = gr.Markdown("")

                with gr.Row():
                    plot_curva = gr.Plot(
                        value=figura_curva_val(sessao_base["historico"]),
                        label="Evolução do modelo",
                        elem_id="tip-al-curva",
                    )
                    plot_comp = gr.Plot(
                        value=figura_composicao_L(sessao_base["Y_sessao"], sessao_base["lab"], sessao_base["pool"]),
                        label="Recortes já anotados vs. todos os recortes",
                        elem_id="tip-al-comp",
                    )

                with gr.Accordion("Fila 'anotar a seguir' e defeitos nos recortes já anotados", open=False):
                    with gr.Row():
                        df_fila_ui = gr.Dataframe(
                            value=_renderizar_passo_anotacao(sessao_base, revelar)[-1],
                            label="Fila 'anotar a seguir' (com a razão de cada recorte)",
                            interactive=False,
                        )
                        df_comp_ui = gr.Dataframe(
                            value=tabela_composicao_L(sessao_base["Y_sessao"], sessao_base["lab"], sessao_base["pool"]),
                            label="Defeitos nos recortes já anotados",
                            interactive=False,
                        )

                al_caso.change(_aplicar_caso, al_caso, [est_dd, est_info_md])
                est_dd.change(texto_estrategia, est_dd, est_info_md)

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
                        "Sessão reiniciada para a Ronda 0 (L0 5% por classe).",
                        _caso_de_est(sess["estrategia"]),
                        sess["estrategia"],
                        texto_estrategia(sess["estrategia"]),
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
                    return (
                        _desidratar(sess),
                        _caso_de_est(sess["estrategia"]),
                        sess["estrategia"],
                        texto_estrategia(sess["estrategia"]),
                        sess["k"],
                        fig_curva,
                        fig_c,
                        tab_c,
                    ) + passo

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
                    [sessao_state, estado_op_md, al_caso, est_dd, est_info_md, k_sl, plot_curva, plot_comp, df_comp_ui] + saidas_passo,
                )
                app.load(
                    on_carregar,
                    [rev_cb],
                    [sessao_state, al_caso, est_dd, est_info_md, k_sl, plot_curva, plot_comp, df_comp_ui] + saidas_passo,
                )

    tema = gr.themes.Soft(
        primary_hue="teal",
        neutral_hue="stone",
        radius_size="lg",
        font=[
            gr.themes.GoogleFont("Manrope"),
            gr.themes.Font("Segoe UI"),
            gr.themes.Font("system-ui"),
            gr.themes.Font("sans-serif"),
        ],
    )
    app.launch(share=share, server_name=server_name, server_port=porta, theme=tema, css=CSS_APP, js=JS_TOOLTIPS)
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
            f"⚠️ **Imagem diferente das de treino:** {'; '.join(ood['razoes'])}"
            if ood["ood"]
            else f"✅ **Parecida com as imagens de treino:** cos max `{ood['max_cos']:.3f}` ≥ `{ood['limiar_cos']:.3f}`"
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
        gr.Markdown("## Classificação de defeitos em betão — CODEBRIM")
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
    ap.add_argument("--cloud", action="store_true", help="escuta em 0.0.0.0:7860 para deploy em cloud/Docker")
    ap.add_argument("--revelar", action="store_true", help="mostra a sugestao do modelo (condicao de teste de ancoragem)")
    ap.add_argument("--anotador", default="anon")
    ap.add_argument("--resumo", action="store_true")
    a = ap.parse_args()
    if a.fila:
        gerar_fila(a.fila, a.seed, a.estrategia)
    elif a.classificar:
        servir_classificador(a.share, porta=a.porta)
    elif a.servir:
        servir(a.revelar, a.anotador, a.share, porta=a.porta, cloud=a.cloud)
    elif a.resumo:
        resumo()
    else:
        servir(a.revelar, a.anotador, a.share, porta=a.porta, cloud=a.cloud)
