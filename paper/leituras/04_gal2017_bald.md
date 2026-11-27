# Ficha de Leitura 04 — BALD / Deep Bayesian Active Learning (Gal et al., ICML 2017)

- **Referência:** Gal, Y., Islam, R., & Ghahramani, Z. (2017). *Deep Bayesian Active Learning with Image Data*. Proceedings of the 34th International Conference on Machine Learning (ICML).

## 1. Ideia Central
A incerteza preditiva total (entropia média das previsões) mistura **incerteza aleatória** (ruído inerente aos dados, irredutível) com **incerteza epistémica** (ignorância sobre os parâmetros por falta de dados, redutível ao rotular). O critério **BALD** (*Bayesian Active Learning by Disagreement*) maximiza a informação mútua entre a previsão $y$ e os parâmetros do modelo $\omega$ dado $D_{\text{train}}$:
$$\mathbb{I}(y; \omega \mid x, D_{\text{train}}) = \mathbb{H}\!\left[\mathbb{E}_{p(\omega \mid D)} p(y \mid x, \omega)\right] - \mathbb{E}_{p(\omega \mid D)} \left[\mathbb{H}[p(y \mid x, \omega)]\right].$$

## 2. Aproximação Prática com MC Dropout
Usando *Monte Carlo Dropout* como inferência variacional aproximada, realizam-se $T$ passagens estocásticas (*forward* com dropout ativo em modo treino) para cada candidato em $U$. Amostras com alta entropia média mas elevado acordo entre passagens têm BALD baixo (ruído ambíguo); amostras onde as passagens discordam entre si têm BALD elevado (úteis para restringir os pesos).

## 3. Decisão Crítica de Implementação no Projeto
- No protocolo com cabeça linear (`probe.Cabeca`), **sem dropout na cabeça o BALD degenera exatamente para a entropia determinística** (variância zero entre passagens).
- Por isso, para a estratégia `bald` ligamos explicitamente `nn.Dropout(p=0.2)` antes da camada linear (`T=10` passagens em `probe.probabilidades_mc`) nos três backbones, verificando que os rankings de BALD e entropia diferem (`PROTOCOLO.md` §3).

## 4. Aplicação no Projeto
- `probe.Cabeca(dropout=0.2)`, `probe.probabilidades_mc(..., T=10)` e `probe.incerteza_bald`: [`src/probe.py`](../../src/probe.py).
- Estratégia `bald` nos três backbones: destaque de consistência no DINOv2 congelado ($\Delta\text{ALC} = +0{,}0178$, $P(>0)=1{,}00$) e no ViT-S/16 ($\Delta\text{ALC} = +0{,}0166$).
