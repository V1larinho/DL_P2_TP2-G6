# Ficha de Leitura 06 — BADGE (Ash et al., ICLR 2020)

- **Referência:** Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020). *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds*. International Conference on Learning Representations (ICLR).

## 1. Ideia Central
O **BADGE** unifica incerteza e diversidade sem hiperparâmetros de ponderação manual entre as duas. Cada candidato $x \in U$ é representado pelo **embedding de gradiente hipotético** da última camada linear assumindo como rótulo o pseudo-rótulo previsto $\hat{y}$:
$$g_x = \frac{\partial \ell_{\text{CE}}(f(x; \theta), \hat{y})}{\partial W_{\text{out}}}.$$
A norma $\|g_x\|$ mede a **incerteza** (quanto mudaria o peso se o pseudo-rótulo estivesse próximo da verdade), enquanto a direção de $g_x$ codifica **quais classes e regiões de representação** seriam atualizadas.

## 2. Seleção por $k$-means++
Aplicando a inicialização **$k$-means++** (amostragem proporcional a $D^2$) sobre os vetores $\{g_x\}_{x \in U}$, o BADGE tende a escolher lotes simultaneamente incertos (norma alta) e diversos (direções ortogonais no espaço gradiente×representação).

## 3. Adaptação Multi-Rótulo Declarada neste Projeto
O artigo original assume classificação exclusiva (*softmax* + `argmax` para $\hat{y}$). No CODEBRIM temos $C=6$ decisões binárias independentes (sigmoide + BCE). Adaptámos declaradamente em `src/al.py`:
$$g_i = (p_i - \hat{y}_i) \otimes h(x_i) \in \mathbb{R}^{C \times d}, \qquad \hat{y}_{i,c} = \mathbb{1}[p_{i,c} \ge 0{,}5].$$
A implementação foi validada independentemente em `scripts/verificar_protocolo.py` (V6 / IA-4): seleciona 100% do pool quando $K=|U|$, é determinística para a mesma seed e atinge maior diversidade cosseno média do que a entropia pura.

## 4. Aplicação no Projeto
- `pontuar("badge", ...)` e `_kmeans_pp`: [`src/al.py`](../../src/al.py) (reutilizado nos 3 backbones via `src/al_ft.py`).
- Na CNN com *fine-tuning*, o BADGE atingiu o menor orçamento para 95% do teto (**11,5%** contra **18,3%** da aleatória) e +0,056 de F1 na eflorescência.
