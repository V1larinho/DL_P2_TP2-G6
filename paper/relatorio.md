# Active Learning para Defeitos em Pontes de Betão: Quantos Rótulos São Mesmo Precisos?

**Unidade Curricular:** Deep Learning Aplicado (2026/2027) · Universidade de Trás-os-Montes e Alto Douro (UTAD)  
**Grupo:** TP2-G6 · **Tema C (AL 1)** — Família C (Poucos Rótulos) & Transversal D (Calibração e Enviesamento)  
**Autores:** Fausto Cananga (2025102675, A1) · Gabriela Cardoso (79295, A2) · Gonçalo Vilarinho (81970, A3 · porta-voz) · Pedro Ribeiro (79354, A4) · Marco Maceda (66694, A5)

---

## Resumo

Inspecionar infraestruturas de betão por imagem requer anotar milhares de recortes com patologias multi-rótulo e fortemente desbalanceadas. Este trabalho avalia de forma rigorosa e reprodutível quanto orçamento de anotação pode ser poupado por **Active Learning (AL)** *pool-based* sobre o dataset **CODEBRIM** (7 677 recortes utilizáveis de 1 522 imagens, 5 classes de defeito + fundo). Seguindo a Emenda 1 do protocolo experimental fechado antes da leitura do teste, comparamos **seis estratégias de aquisição** (*aleatória*, *entropia*, *margem*, *BALD*, *CoreSet* e *BADGE*) com inicialização estratificada por classe ($L_0 = 5\%$ dos positivos de cada classe, $K = 2{,}5\%$ por ronda até 40%, 3 *seeds*) em **três arquiteturas**: **CNN** EfficientNet-B0 com *fine-tuning*, **Transformer** ViT-S/16 com *fine-tuning*, e **DINOv2** ViT-S/14 congelado com cabeça linear (54 corridas completas; intervalos de confiança a 95% por *bootstrap* cruzado agrupado por imagem $\times$ *seed*, $B=400$).

Os resultados confirmam a hipótese principal (**H1**) nos três *backbones*: na CNN todas as 5 estratégias ativas superam a amostragem aleatória ($\Delta\text{ALC} = +0{,}0180\text{ a }+0{,}0211$, reduzindo de **18,3%** para **11,5%** os rótulos necessários para atingir 95% do teto com BADGE); no ViT-S/16 todas as 5 superam a aleatória ($\Delta\text{ALC} = +0{,}0103\text{ a }+0{,}0169$, reduzindo de **13,8%** para **10,4%** com CoreSet/BALD); no DINOv2 congelado o ganho concentra-se nos métodos de incerteza/epistémicos (**BALD** $+0{,}0178$, *entropia* $+0{,}0154$, *margem* $+0{,}0151$, baixando de **14,9%** para **10,7%**). Revelamos ainda uma inversão estrutural do *CoreSet*: é competitivo ou líder com *fine-tuning*, mas falha no espaço congelado do DINOv2 porque os 10 recortes mais adquiridos são anomalias de `Background`. Quanto às classes raras (**H2**), *Efflorescence* (8,4% do treino) obtém ganhos significativos na CNN ($+0{,}072$ CoreSet, $+0{,}061$ BALD, $+0{,}056$ BADGE) e enriquecimento até **2,11×** em $L$ pela *entropia*. A hipótese de descalibração ativa (**H4**) é refutada: o AL não agrava a ECE face à aleatória e o *temperature scaling* ajustado na validação reduz consistentemente o erro de calibração nas redes afinadas. Disponibilizamos um assistente de anotação em Gradio (previsão oculta anti-ancoragem, re-treino em segundos, deteção OOD e fatiamento) validado em inferência ($|\Delta p| \le 2{,}80\times 10^{-6}$).

**Palavras-chave:** Active Learning, CODEBRIM, DINOv2, Classificação Multi-Rótulo, Inspeção de Betão, Calibração, Explicabilidade.

---

## 1. Introdução

A inspeção visual de pontes e viadutos de betão armado envolve recolher milhares de fotografias — frequentemente através de veículos aéreos não tripulados (drones) — e identificar patologias críticas como fissuras, delaminações, eflorescências, manchas de corrosão e armaduras expostas (Mundt et al., 2019). O principal estrangulamento operacional em produção não é a capacidade de otimização dos classificadores modernos, mas o **custo humano de engenheiros estruturais** para rotular recortes multi-rótulo num conjunto altamente desequilibrado, onde defeitos estruturais ou raros são minoritários face ao fundo de betão são.

O **Active Learning (AL)** *pool-based* (Settles, 2009) propõe selecionar iterativamente para anotação os recortes mais informativos de um grande repositório não rotulado $U$. Contudo, a literatura de AL em redes neuronais mostra que resultados promissores falham frequentemente quando submetidos a protocolos estritos com hiperparâmetros congelados e múltiplas *seeds* (Munjal et al., 2022), sobretudo quando se utilizam extratores auto-supervisionados modernos como o DINOv2 (Oquab et al., 2023).

Este trabalho responde de forma quantitativa à pergunta: **com que fração dos rótulos uma estratégia ativa atinge 95% do desempenho do treino completo (100% dos rótulos), face à amostragem aleatória com o mesmo orçamento — e esse ganho concentra-se nas classes raras e críticas?**

As contribuições principais são:
1. **Avaliação controlada em três *backbones*** (CNN e ViT em *fine-tuning* completo vs DINOv2 congelado como referência eficiente) com as **mesmas seis funções de aquisição** e *bootstrap* cruzado agrupado por imagem de origem.
2. **Separação explícita entre raridade e criticidade no CODEBRIM** e auditoria mecanística da composição do conjunto $L$, incluindo a explicação empírica para o colapso do *CoreSet* em representações congeladas.
3. **Análise transversal completa** (Família D): calibração (*ECE* marginal multi-rótulo antes e depois de *temperature scaling*), explicabilidade (*Grad-CAM* na CNN vs atenção `[CLS]` no DINOv2 + projeção t-SNE), regra de paragem operacional e quantificação da redundância espacial para inspeção por drone.
4. **Protótipo funcional em Gradio** (`src/app.py`) desenhado contra o enviesamento por ancoragem (Rosbach et al., 2026), com re-treino interativo em segundos, deteção fora da distribuição (OOD) e verificação estrita contra o pipeline de treino.

---

## 2. Trabalhos Relacionados

O paradigma **pool-based AL** (Settles, 2009) organiza-se em três famílias de aquisição: (i) **incerteza** (*entropia*, *margem*), que prioriza amostras próximas da fronteira de decisão; (ii) **incerteza epistémica Bayesiana**, exemplificada pelo **BALD** (Gal et al., 2017), que separa desacordo de parâmetros (redutível por novos rótulos) do ruído aleatório usando *Monte Carlo Dropout*; e (iii) **diversidade geométrica ou híbrida**, como o **CoreSet** via *k-center greedy* sobre representações penúltimas (Sener & Savarese, 2018) e o **BADGE** (Ash et al., 2020), que aplica inicialização $k$-means++ sobre embeddings de gradiente hipotético da última camada.

Trabalhos de referência sobre reprodutibilidade em AL (Munjal et al., 2022) demonstraram que diferenças na semente inicial $L_0$, re-afinação de hiperparâmetros por estratégia ou omissão da baseline aleatória sob o mesmo orçamento invalidam comparações publicadas. Em inspeção civil, o **CODEBRIM** (Mundt et al., 2019) estabeleceu a referência multi-rótulo para defeitos em pontes, posteriormente estendido para segmentação de fissuras no **SegCODEBRIM** (Jaziri et al., 2024) e para segmentação multi-dano no **dacl10k** (Flotzinger et al., 2024).

No eixo transversal de fiabilidade, Guo et al. (2017) mostraram que classificadores profundos são sistematicamente sobreconfiantes e introduziram o *temperature scaling* com um único parâmetro escalar ajustado na validação. Na explicabilidade visual, o **Grad-CAM** (Selvaraju et al., 2017) localiza regiões discriminativas por classe através de gradientes na última camada convolucional, complementando os mapas de atenção do token `[CLS]` em *Vision Transformers* como o **DINOv2** (Oquab et al., 2023). Por fim, estudos de interação humano-IA (Rosbach et al., 2026) alertam que expor previsões ao anotador ancora decisões e reverte juízos corretos, fundamentando o ocultamento por omissão da previsão na nossa interface.

---

## 3. Dados e Ângulo Operacional (Drone)

### 3.1 Caracterização Medida do CODEBRIM

Utilizámos exclusivamente o ficheiro oficial `CODEBRIM_classification_dataset.zip` (7,9 GB, `md5 = c1612d9674e2e628e72e7f5817c40130`), rejeitando a variante *balanced* porque replica imagens no treino e distorce a composição natural do pool $U$. Os metadados XML foram auditados com [`scripts/contar_codebrim.py`](../scripts/contar_codebrim.py) e [`src/dados.py`](../src/dados.py).

Dos **7 729 recortes** presentes no ficheiro, **52 recortes** (todos na pasta `defects/`) apresentavam vetor de rótulos integralmente a zero e foram excluídos antes da indexação para não gerarem incerteza artificial sem sinal supervisivo. Restam **7 677 recortes utilizáveis** provenientes de **1 522 imagens de origem** (de 30 pontes no artigo original). Verificámos explicitamente **0 imagens de origem partilhadas entre treino, validação e teste**.

| Classe | Treino ($U$) | Validação | Teste | Total utilizável | Frequência no Treino |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Crack` (Fissura) | 2 208 | 149 | 150 | 2 507 | 34,3% |
| `Background` (Fundo) | 2 185 | 150 | 150 | 2 485 | 33,9% |
| `Spallation` (Delaminação) | 1 608 | 140 | 150 | 1 898 | 25,0% |
| `CorrosionStain` (Corrosão · **crítica**) | 1 263 | 146 | 150 | 1 559 | 19,6% |
| `ExposedBars` (Armadura exposta · **crítica**) | 1 215 | 142 | 150 | 1 507 | 18,9% |
| `Efflorescence` (Eflorescência · **mais rara**) | **543** | 141 | 149 | **833** | **8,4%** |
| **Recortes utilizáveis** | **6 438** | **611** | **628** | **7 677** | 1 990 multi-rótulo (25,9%) |

Três factos estruturais condicionam o estudo:
1. **Carácter multi-rótulo:** **1 990 recortes (25,9%)** acumulam $\ge 2$ defeitos em **29 combinações** distintas (a mais frequente é `Spallation|ExposedBars|CorrosionStain`, com 789 ocorrências). A métrica de deteção mAP@0,5:0,95 não se aplica a esta tarefa de classificação de recortes.
2. **Raridade vs. criticidade:** ao contrário da formulação preliminar do tema, a classe mais escassa no CODEBRIM é a **eflorescência** (8,4% do treino), enquanto **armadura exposta** (18,9%) e **mancha de corrosão** (19,6%) são patologias estruturais críticas de frequência intermédia.
3. **Teste balanceado por desenho:** validação e teste contêm ~150 exemplos positivos por classe; logo, o Macro-F1 global é comparável à literatura mas não reflete o *prior* de campo, exigindo análise desagregada por classe.

![Inspeção visual de 5 recortes reais por classe do CODEBRIM](figuras/amostra_classes.png)
*Figura 0 (verificação de dados e `IA-2`): 5 recortes reais por classe amostrados de `data/splits.csv` confirmando correspondência entre as etiquetas multi-rótulo dos XML e as patologias visíveis.*

### 3.2 Redundância Espacial no Ângulo Drone

A evolução para inspeção por **drone** altera o pool de fotografias independentes para sequências de vídeo com elevada redundância temporal. Medindo a similaridade cosseno sobre os embeddings DINOv2 em [`src/redundancia.py`](../src/redundancia.py) (`runs/redundancia.json`):
- **Pares intra-imagem** (21 668 pares da mesma foto): similaridade cosseno média **0,6309** (p5 = 0,3327).
- **Pares entre imagens** (299 605 pares): média **0,4237**, p99 = **0,7824**, p99,9 = **0,8677**.
- Adotando $\tau = 0{,}8677$ (percentil 99,9 inter-imagem) como limiar conservador de quase-duplicados deste dataset, os 6 438 recortes do pool agrupam-se em **4 402 grupos** (−31,6%) e, após $L_0 = 5\%$, **1 387 recortes (21,54% do pool)** são quase-duplicados de algum exemplo já rotulado. Sem filtragem de redundância, cerca de um quinto do orçamento ativo pode ser gasto em variantes quase idênticas do mesmo defeito.

---

## 4. Método e Protocolo Experimental

### 4.1 Hipóteses e Emenda 1 (Três Backbones)

O protocolo experimental ([`PROTOCOLO.md`](../PROTOCOLO.md)) foi fechado antes da avaliação final no teste. Na sequência do primeiro ciclo com DINOv2 ViT-S/14 congelado — onde apenas 5% dos rótulos atingiam logo Macro-F1 $\approx 0{,}75$ contra o teto de $0{,}831$, deixando uma curva quase plana —, introduzimos a **Emenda 1**: comparar exatamente as **mesmas 6 estratégias de aquisição** em **três *backbones***, mantendo o DINOv2 congelado como referência final eficiente:

1. **CNN — EfficientNet-B0** (`efficientnet_b0.ra_in1k`, *fine-tuning* completo): `lr_backbone = 1e-3`, `lr_cabeca = 1e-3`, 15 épocas por ronda, `batch = 32`, `AdamW` (`wd = 1e-4`), *OneCycleLR* (`pct_start = 0,1`), *flips* horizontais/verticais no treino, precisão mista AMP na GPU (`configs/emenda1_cnn.yaml`).
2. **Transformer — ViT-S/16** (`vit_small_patch16_224.augreg_in21k_ft_in1k`, *fine-tuning* completo): mesmos hiperparâmetros comuns, `lr_backbone = 1e-4` (`configs/emenda1_vit.yaml`).
3. **DINOv2 — ViT-S/14 congelado** (`vit_small_patch14_dinov2.lvd142m`, CLS normalizado $L_2$, 384-d) + cabeça linear `probe.Cabeca` (`epocas = 200`, `lr = 0,01`, `wd = 1e-4`, `batch = 64`, `configs/emenda1_dinov2.yaml`).

Os hiperparâmetros do *fine-tuning* foram selecionados **exclusivamente na validação com amostragem aleatória** (`scripts/afinar_ft.py`, `runs/afinacao_ft/{cnn,vit}.csv`), obtendo F1 de validação $0{,}7512 \to 0{,}8406$ (CNN) e $0{,}7647 \to 0{,}8588$ (ViT) entre $L=5\%$ e $L=20\%$. Em cada ronda, os modelos CNN e ViT são re-treinados de raiz a partir dos pesos pré-treinados (sem *warm start*), extraindo as características penúltimas $h(x)$ para que o código de aquisição (`src/al.py`) opere de modo idêntico nos três *backbones*. Em todos os casos usa-se `BCEWithLogitsLoss` para as $C=6$ classes não exclusivas e limiares por classe otimizados na validação.

![Ciclo experimental de Active Learning pool-based](figuras/fig1_ciclo_al.png)
*Figura 1: Ciclo experimental pool-based adotado na Emenda 1 (3 backbones × 6 estratégias × 3 seeds = 54 corridas).*

### 4.2 Simulação, Estratégias de Aquisição e Verificações

- **Inicialização $L_0$ e orçamento:** em cada *seed* $\in \{0, 1, 2\}$, `dados.selecionar_L_por_classe` seleciona $\lceil 0{,}05 \cdot n_{\text{pos}, c} \rceil$ recortes positivos por classe sem duplicar quotas, produzindo $|L_0| = 319, 315, 312$ recortes ($\approx 5\%$ do pool, garantindo 30, 29 e 28 positivos de *Efflorescence*). Cada uma das **14 rondas** adquire $K = 161$ recortes (2,5% do pool) até **40%** ($n \approx 2\,573$ na *seed* 0).
- **Estratégias:**
  - `aleatoria`: amostragem uniforme em $U$ (única comparação justa do AL).
  - `entropia`: média das entropias binárias por classe, $-\frac{1}{C}\sum_{c=1}^{C}\big[p_c \log p_c + (1-p_c)\log(1-p_c)\big]$.
  - `margem`: menor média de $|p_c - 0{,}5|$ (mais próximo do limiar binário).
  - `bald`: informação mútua aproximada via *MC Dropout* ($p=0{,}2$ na cabeça, $T=10$ passagens estocásticas), $\mathbb{H}(\bar{p}) - \frac{1}{T}\sum_t \mathbb{H}(p^{(t)})$. Sem *dropout* na cabeça, o BALD degenera para a entropia.
  - `coreset`: *k-center greedy* em blocos sobre $h(x)$ (Sener & Savarese, 2018).
  - `badge`: adaptação multi-rótulo declarada $g_i = (p_i - \hat{y}_i) \otimes h(x_i) \in \mathbb{R}^{6 \times d}$ com pseudo-rótulo $\hat{y}_{i,c} = \mathbb{1}[p_{i,c} \ge 0{,}5]$, seguido de seleção por $k$-means++ (Ash et al., 2020).
- **Verificações obrigatórias (`scripts/verificar_protocolo.py`):** todas aprovadas antes da síntese final — **V1** ($L_0$ idêntico por *hash* nas 6 estratégias em cada *backbone* e *seed*, 0 imagens de teste em $L$), **V2** ($K \ge |U|$ cobre os 6 438 recortes do pool), **V3** (determinismo da aleatória), **V5** (0 fugas entre partições), e **V6 (`IA-4`)** (BADGE seleciona 100% de $U$ quando $K=|U|$, é determinístico e apresenta diversidade cosseno média 0,6034 nos embeddings — superior à aleatória 0,5785 — e 0,9892 nos gradientes).

### 4.3 Avaliação Estatística, Calibração e XAI

- **Métrica e *bootstrap* (`src/avaliar.py`):** Macro-F1 multi-rótulo no teste, **ALC** (área normalizada via `np.trapezoid`) e fração de rótulos para **95% do teto** do próprio *backbone*. Os IC 95% (percentil) vêm de **bootstrap cruzado** ($B=400$) reamostrando **imagens de origem inteiras** (135 grupos de teste, respeitando dependência intra-imagem; Loy & Korobova, 2023) $\times$ 3 *seeds*. A decisão sobre **H1–H2** usa a **diferença emparelhada** nas mesmas réplicas contra a aleatória.
- **Calibração (`src/calibrar.py`):** ECE marginal por classe (10 *bins*) e *temperature scaling* (Guo et al., 2017) ajustando $T^* > 0$ por L-BFGS sobre BCE exclusivamente na validação. Avaliado em todas as 18 corridas do DINOv2 e confirmado na GPU (*seed* 0) para CNN e ViT em teto 100%, aleatória 20% e subconjunto ativo 20%.
- **Explicabilidade (`src/xai.py`):** **Grad-CAM** (Selvaraju et al., 2017) na camada `conv_head` da EfficientNet-B0 (100% pool, *seed* 0) e atenção `[CLS]` média entre cabeças no último bloco do DINOv2 para 6 recortes representativos mais adquiridos, além de projeção **t-SNE** (`perplexity=30`) dos 6 438 embeddings do pool.

---

## 5. Resultados

### 5.1 Eficiência Global de Rótulos e Veredito H1 / H3 (Tabela 1)

A Tabela 1 resume o desempenho global nos três *backbones* (`paper/tabelas/comparacao_backbones.md` e `tabela1.md`). A Figura 2 exibe as curvas completas de eficiência de rótulos entre 5% e 40% do pool.

| Backbone (Teto 100%) | Estratégia | ALC [IC 95%] | ALC / Teto | Rótulos p/ 95% teto [IC 95%] | F1 a 40% [IC 95%] | $\Delta\text{ALC}$ vs. aleatória [IC 95%] | $P(>0)$ |
| --- | --- | --- | ---: | --- | --- | --- | ---: |
| **CNN EfficientNet-B0** (0,8660) | `coreset` | 0,8428 [0,8073; 0,8724] | 0,973 | 12,5% [7,0%; 21,1%] | 0,8717 [0,8410; 0,8991] | **+0,0211** [+0,0098; +0,0319] | 1,00 |
| | `margem` | 0,8428 [0,8095; 0,8696] | 0,973 | 12,4% [7,2%; 23,3%] | 0,8636 [0,8297; 0,8946] | **+0,0211** [+0,0126; +0,0301] | 1,00 |
| | `badge` | 0,8423 [0,8097; 0,8710] | 0,973 | **11,5%** [7,0%; 22,3%] | 0,8688 [0,8375; 0,8965] | **+0,0206** [+0,0115; +0,0298] | 1,00 |
| | `entropia` | 0,8422 [0,8091; 0,8709] | 0,973 | 12,5% [7,3%; 23,1%] | 0,8675 [0,8352; 0,8960] | **+0,0206** [+0,0110; +0,0316] | 1,00 |
| | `bald` | 0,8397 [0,8064; 0,8678] | 0,970 | 12,2% [7,7%; 23,9%] | 0,8673 [0,8369; 0,8960] | **+0,0180** [+0,0097; +0,0259] | 1,00 |
| | `aleatoria` | 0,8217 [0,7871; 0,8508] | 0,949 | 18,3% [9,4%; 31,4%] | 0,8489 [0,8152; 0,8784] | — | — |
| **Transformer ViT-S/16** (0,8878) | `coreset` | 0,8690 [0,8388; 0,8969] | 0,979 | **10,4%** [6,0%; 18,7%] | 0,8936 [0,8672; 0,9182] | **+0,0169** [+0,0083; +0,0259] | 1,00 |
| | `bald` | 0,8687 [0,8400; 0,8962] | 0,979 | **10,4%** [6,3%; 19,7%] | 0,8882 [0,8606; 0,9137] | **+0,0166** [+0,0078; +0,0246] | 1,00 |
| | `margem` | 0,8649 [0,8342; 0,8921] | 0,974 | 12,0% [6,4%; 22,2%] | 0,8875 [0,8593; 0,9126] | **+0,0127** [+0,0058; +0,0213] | 1,00 |
| | `badge` | 0,8643 [0,8318; 0,8925] | 0,974 | 11,7% [6,3%; 26,6%] | 0,8842 [0,8542; 0,9128] | **+0,0122** [+0,0030; +0,0211] | 0,99 |
| | `entropia` | 0,8625 [0,8321; 0,8896] | 0,971 | 12,2% [7,7%; 19,5%] | 0,8831 [0,8510; 0,9098] | **+0,0103** [+0,0016; +0,0198] | 0,99 |
| | `aleatoria` | 0,8521 [0,8157; 0,8812] | 0,960 | 13,8% [7,1%; 34,0%] | 0,8707 [0,8372; 0,9001] | — | — |
| **DINOv2 ViT-S/14 congelado** (0,8306) | `bald` | 0,8119 [0,7753; 0,8429] | 0,977 | 10,8% [5,6%; 23,9%] | 0,8314 [0,7916; 0,8643] | **+0,0178** [+0,0064; +0,0284] | 1,00 |
| | `entropia` | 0,8095 [0,7733; 0,8404] | 0,975 | **10,7%** [5,8%; 21,8%] | 0,8268 [0,7842; 0,8595] | **+0,0154** [+0,0053; +0,0258] | 0,99 |
| | `margem` | 0,8093 [0,7722; 0,8395] | 0,974 | **10,7%** [5,9%; 29,0%] | 0,8249 [0,7835; 0,8572] | **+0,0151** [+0,0007; +0,0275] | 0,98 |
| | `badge` | 0,8020 [0,7638; 0,8317] | 0,966 | 13,7% [5,8%; 30,7%] | 0,8274 [0,7894; 0,8596] | +0,0079 [−0,0045; +0,0198] | 0,89 |
| | `coreset` | 0,7955 [0,7595; 0,8245] | 0,958 | 16,7% [6,2%; 32,1%] | 0,8189 [0,7794; 0,8501] | +0,0014 [−0,0105; +0,0146] | 0,60 |
| | `aleatoria` | 0,7941 [0,7560; 0,8269] | 0,956 | 14,9% [7,3%; 32,2%] | 0,8128 [0,7733; 0,8470] | — | — |

![Curvas de eficiência de rótulos nos três backbones](figuras/fig2_curvas_al.png)
*Figura 2: Curvas de Macro-F1 no teste em função da fração de rótulos nos três backbones (média $\pm$ desvio-padrão em 3 seeds) e patamares de teto (100% e 95%).*

- **Veredito H1 (Confirmada nos 3 *backbones*):** todas as 5 estratégias ativas na CNN e no ViT, e 3 de 5 no DINOv2 (`bald`, `entropia`, `margem`), superam a aleatória em $\Delta\text{ALC}$ com IC 95% emparelhado estritamente positivo ($P(>0) \ge 0{,}98$). Com apenas 40% dos rótulos, o melhor AL iguala ou supera o teto treinado com 100% do pool em todos os *backbones* (`0,8717` vs `0,8660` na CNN; `0,8936` vs `0,8878` no ViT; `0,8314` vs `0,8306` no DINOv2). Para 95% do teto, a poupança relativa situa-se entre **25% e 37%** do orçamento (`18,3% → 11,5%` na CNN; `13,8% → 10,4%` no ViT; `14,9% → 10,7%` no DINOv2), embora os intervalos de confiança individuais da fração de paragem se sobreponham devido à amostra de 3 *seeds*.
- **Veredito H3 (Inversão dependente do regime de treino):** nos *backbones* com *fine-tuning*, o *CoreSet* lidera ou co-lidera desde as primeiras rondas (1.º lugar no ViT e empate em 1.º na CNN); no DINOv2 congelado, a hipótese é **refutada**: *CoreSet* ($+0{,}0014$) e *BADGE* ($+0{,}0079$) ficam abaixo de *BALD*, *entropia* e *margem* logo no arranque (*cold start*).

### 5.2 Classes Raras, Enviesamento do Conjunto Rotulado e Regra de Paragem (Tabela 2)

A Tabela 2 reúne o F1 a ~20% dos rótulos nas classes rara e críticas (média de 3 *seeds*) e a composição de $L$ adquirida até 20% em `al_porclasse`.

| Estratégia | CNN Effl / Corr / ExpB | ViT Effl / Corr / ExpB | DINO Effl / Corr / ExpB | % Effl em $L$ | % Corr em $L$ | % ExpB em $L$ | % Fundo em $L$ | % Multi em $L$ | % Mesmo grupo |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aleatoria` | 0,764 / 0,781 / 0,884 | 0,837 / 0,821 / 0,917 | 0,727 / 0,726 / 0,878 | 8,8% | 22,8% | 20,4% | 33,5% | 28,0% | 63,7% |
| `entropia` | 0,803 / 0,800 / 0,910 | 0,853 / 0,835 / 0,921 | 0,777 / 0,754 / 0,885 | **17,8%** | 32,5% | 25,3% | **19,1%** | 40,4% | 65,8% |
| `margem` | 0,809 / 0,777 / 0,917 | 0,843 / 0,841 / 0,927 | 0,763 / 0,744 / 0,887 | 17,1% | 33,2% | 25,9% | 18,7% | 40,5% | 66,0% |
| `bald` | 0,824 / 0,795 / 0,896 | 0,862 / 0,835 / 0,933 | 0,765 / 0,747 / 0,892 | 15,3% | 33,4% | 27,9% | 20,7% | 41,2% | 66,2% |
| `coreset` | **0,834** / 0,796 / 0,905 | **0,867** / 0,835 / 0,925 | 0,713 / 0,742 / 0,867 | 12,0% | **35,2%** | **33,7%** | 26,1% | **42,6%** | 65,3% |
| `badge` | 0,818 / **0,807** / 0,899 | 0,857 / 0,839 / 0,916 | 0,737 / 0,743 / 0,868 | 14,2% | 29,2% | 24,8% | 22,5% | 36,2% | 66,0% |

*Prevalência natural no pool ($n=6\,438$): Eflorescência 8,4%, Corrosão 19,6%, Armadura exposta 18,9%, Fundo 33,9%, Multi-rótulo 25,5%.*

![Desempenho em eflorescência e composição do conjunto L](figuras/fig3_raras_composicao.png)
*Figura 3: Evolução da classe mais rara (Eflorescência) na CNN (A) e DINOv2 (B); composição do conjunto rotulado $L$ a 20% face ao pool (C) e enriquecimento de recortes multi-rótulo por ronda (D).*

- **Veredito H2 (Parcialmente confirmada):** no *bootstrap* emparelhado a 20% (`tabela2_diferencas.md`), a **eflorescência** obtém ganhos estatisticamente significativos na **CNN** para `coreset` (**+0,072**), `bald` (**+0,061**) e `badge` (**+0,056**), enquanto `margem` atinge ganho significativo em `ExposedBars` (**+0,036**). No ViT-S/16 os deltas médios na eflorescência são positivos ($+0{,}003\text{ a }+0{,}029$) mas com IC a incluir zero (e `coreset` perde $-0{,}038$ em `Spallation`); no DINOv2 `bald` ganha significativamente em `Crack` ($+0{,}049$) e `margem` em `Spallation` ($+0{,}040$), sendo os ganhos em eflorescência ($+0{,}038\text{ a }+0{,}051$ nas de incerteza) largos pelo pequeno número de exemplos iniciais.
- **Enviesamento útil vs. patológico (Top-10 adquiridos, `top10_adquiridos.md`):** a 20% do orçamento, a `entropia` duplica a representação de *Efflorescence* (**17,8%** em $L$, fator **2,11×**), eleva recortes multi-rótulo para **40,4%** (contra 28,0% da aleatória) e corta *Background* de 33,5% para **19,1%**. Contudo, inspecionando os **10 recortes mais frequentemente adquiridos** nas 3 *seeds* no DINOv2 congelado:
  - **`coreset`:** **10 em 10 são `Background`** (adquiridos na ronda média 1,00 em 3/3 *seeds*, ex.: `image_0000015_crop_0000003.png`..`image_0000303_crop_0000002.png`). No espaço pré-treinado congelado, texturas atípicas de fundo encontram-se longe dos centros e capturam a métrica $k$-center greedy na 1.ª ronda.
  - **`entropia`, `margem`, `bald` e `badge`:** concentram-se em recortes multi-rótulo críticos e raros adquiridos logo nas rondas 1–2 (ex.: `image_0000355_crop_0000001.png` com 4 classes `Crack|Spallation|Efflorescence|CorrosionStain`; `image_0001276_crop_0000002.png` com `Efflorescence|ExposedBars|CorrosionStain`; `image_0000772_crop_0000001.png` com `Spallation|ExposedBars|CorrosionStain`).
  - A fração de aquisições oriundas da mesma imagem já presente em $L$ é elevada e uniforme (**63,7%** na aleatória vs **65,3%–66,2%** nas ativas), refletindo a estrutura do CODEBRIM (média de ~5 recortes por imagem).
- **Regra de paragem operacional (`runs/regra_paragem.json`):** detetar estagnação na validação ($\Delta \text{F1}_{\text{val}} < 0{,}005$ em duas rondas consecutivas) para o treino aos **25,7%–29,1%** do pool nas ativas da CNN (F1 teste $0{,}8603\text{--}0{,}8667$), **23,2%–27,4%** no ViT ($0{,}8772\text{--}0{,}8847$) e **18,2%–24,9%** no DINOv2 ($0{,}8014\text{--}0{,}8209$), evitando gastar orçamento após o patamar de rendimento marginal nulo.

### 5.3 Calibração e Veredito H4 (Tabela 3)

A Tabela 3 apresenta a ECE marginal multi-rótulo (10 *bins*) nas três arquiteturas, antes e após *temperature scaling* ajustado na validação (`src/calibrar.py`).

| Regime / Backbone | Estratégia / Condição | ECE 5% | ECE 20% | ECE 40% | $T^*$ (val) | ECE após T-scaling |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **DINOv2 congelado** (média 3 seeds) | `badge` | 0,0773 | 0,0446 | **0,0398** | 1,248 (40%) | 0,0442 (40%) |
| | `margem` | 0,0773 | **0,0430** | 0,0408 | 1,247 (40%) | 0,0448 (40%) |
| | `entropia` | 0,0773 | 0,0432 | 0,0416 | 1,249 (40%) | 0,0448 (40%) |
| | `bald` | 0,0757 | 0,0464 | 0,0436 | 1,036 (40%) | 0,0450 (40%) |
| | `coreset` | 0,0773 | 0,0485 | 0,0440 | 1,260 (40%) | 0,0504 (40%) |
| | `aleatoria` | 0,0773 | 0,0510 | 0,0449 | 1,431 (40%) | 0,0470 (40%) |
| **CNN EfficientNet-B0** (3 seeds, sem T-scaling) | `aleatoria` / melhor AL (`badge`) | 0,0941 / 0,0941 | 0,0587 / 0,0497 | 0,0489 / **0,0427** | — | — |
| **ViT-S/16** (3 seeds, sem T-scaling) | `aleatoria` / melhor AL (`coreset`) | 0,0860 / 0,0850 | 0,0488 / 0,0458 | 0,0474 / **0,0410** | — | — |
| **Confirmação GPU CNN** (seed 0) | `teto_100%` ($n=6\,438$) | — | — | 0,0463 (antes) | **2,209** | **0,0371** |
| | `aleatoria_20%` vs `coreset_20%_L_r06` | — | 0,0641 / 0,0483 | — | 1,895 / 1,920 | **0,0540** / **0,0374** |
| **Confirmação GPU ViT** (seed 0) | `teto_100%` ($n=6\,438$) | — | — | 0,0425 (antes) | **2,296** | **0,0292** |
| | `aleatoria_20%` vs `coreset_20%_L_r06` | — | 0,0496 / 0,0500 | — | 2,184 / 2,046 | **0,0414** / **0,0374** |

![ECE por ronda e efeito do temperature scaling](figuras/fig_calibracao.png)
*Figura 3B (`fig_calibracao.png`): Evolução da ECE no DINOv2 (esquerda) e redução consistente da ECE por temperature scaling na validação em CNN e ViT afinados (direita, seed 0).*

- **Veredito H4 (Não confirmada):** em **nenhum** dos três *backbones* os modelos treinados com amostras ativas ficam pior calibrados do que os aleatórios a 20% ou 40% (pelo contrário: a 40%, todas as estratégias ativas registam ECE igual ou inferior à aleatória). O *temperature scaling* reduz marcadamente a ECE nos modelos afinados sobreconfiantes (CNN e ViT, $T^* \approx 1{,}90\text{--}2{,}30$), chegando a **0,0292** no ViT teto e **0,0374** nos regimes ativos a 20%. Já na cabeça linear sobre DINOv2 congelado, onde a ECE bruta a 40% já é baixa (0,040–0,045), ajustar um escalar global $T^* > 1$ na validação balanceada aumenta ligeiramente a ECE no teste ($+0{,}002\text{ a }+0{,}006$), evidenciando o desfasamento entre o *prior* balanceado da validação e o teste.

### 5.4 Explicabilidade (Grad-CAM, Atenção DINOv2) e Projeção t-SNE

![Grad-CAM CNN, Atenção DINOv2 e cobertura t-SNE do pool](figuras/fig4_xai_tsne.png)
*Figura 4: Em cima, 6 recortes frequentemente adquiridos pelas estratégias ativas com mapas Grad-CAM da EfficientNet-B0 e atenção `[CLS]` do DINOv2. Em baixo, projeção t-SNE do pool ($n=6\,438$) comparando amostras adquiridas até 20% na seed 0.*

Os mapas qualitativos confirmam que a CNN concentra o gradiente (`conv_head`, probabilidades previstas entre 0,870 e 1,000) diretamente sobre manchas de eflorescência, escorrimentos ferruginosos, barras expostas, fissuras e zonas delaminadas, enquanto a atenção `[CLS]` do DINOv2 capta sobretudo contornos estruturais salientes. Na projeção t-SNE (`runs/tsne_meta.json`), a amostragem aleatória exibe a maior dispersão espacial global ($\sigma_{\text{t-SNE}} = 48{,}92$; distância ao vizinho mais próximo $d_{\text{NN}} = 1{,}751$), `coreset` ($42{,}24$; $d_{\text{NN}} = 1{,}770$) e `badge` ($42{,}01$; $d_{\text{NN}} = 1{,}668$) mantêm cobertura ampla evitando aglomeração excessiva, e `entropia` ($37{,}90$; $d_{\text{NN}} = 1{,}309$) e `margem` ($37{,}58$; $d_{\text{NN}} = 1{,}419$) concentram-se nas fronteiras de defeito do lado direito da variedade.

---

## 6. Discussão e Limitações

1. **Porque o *fine-tuning* separa melhor as estratégias e inverte o CoreSet:** no DINOv2 congelado, 315 rótulos iniciais produzem F1 $\approx 0{,}75$ a 0,08 pontos do teto (0,831); a representação já é quase linearmente separável, tornando os métodos de incerteza (*BALD*, *entropia*, *margem*) eficazes para refinar o hiperplano, enquanto o *CoreSet* explora regiões extremas de `Background` sem ligação à fronteira de defeitos (10/10 no top-10). Quando o *backbone* é afinado em cada ronda (CNN/ViT), $h(x)$ reorganiza-se em torno das patologias de betão e o *CoreSet* passa a cobrir diversidade útil de defeitos, liderando no ViT e co-liderando na CNN.
2. **Simulação vs. piloto real de anotação (`runs/anotacoes.csv`):** na simulação padrão, o oráculo revela rótulos existentes assumindo custo uniforme por recorte. Num ensaio piloto na interface Gradio com previsão oculta (`revelado=False`, 1 anotador `anon`), registaram-se **42 anotações** em **40 recortes distintos**, com tempo mediano de **3,8 s** por recorte (média **5,9 s**, p90 **8,7 s**, variando de 2,0 s a 42,0 s em casos ambíguos). Nota de auditoria: o piloto de 04/11 precedeu a correção do erro `vals[:-1]` em `src/app.py` (que omitia a 6.ª caixa `Spallation`, deixando 13 entradas sem classe registada) e usou apenas 1 anotador, pelo que não substitui um estudo ergonómico com múltiplos peritos (sem cálculo de $\kappa$ de concordância).
3. **Limitações declaradas do protocolo:**
   - **Três *seeds* (0, 1, 2):** suficientes para estabelecer $\Delta\text{ALC}$ emparelhado nos 3 *backbones*, mas produzem intervalos de confiança largos na métrica de rótulos para 95% do teto e em `Efflorescence` no ViT/DINOv2.
   - **Taxa de aprendizagem no limite superior da grelha:** na afinação em validação (`runs/afinacao_ft/`), o melhor `lr_backbone` ficou no extremo superior testado ($10^{-3}$ na CNN; $10^{-4}$ no ViT), embora com margem $\le 0{,}01$ de F1 sobre o valor imediatamente abaixo.
   - **Divisão por imagem e não por ponte:** imagens da mesma ponte podem aparecer em treino e teste, impedindo avaliar generalização estrita para pontes inéditas.
   - **Confirmação de *temperature scaling* FT em *seed* 0:** aplicada sobre teto e subconjuntos de 20% na GPU numa *seed* para viabilidade computacional (as 36 corridas completas consumiram ~10 h na RTX 5060).

---

## 7. Aplicação — Assistente Interativo de Anotação

O protótipo [`src/app.py`](../src/app.py) integra o módulo separado [`src/inferencia.py`](../src/inferencia.py) (DINOv2 congelado + cabeça exportada em `modelos/cabeca_vits14.pt`, carregada em *singleton* fora das funções de pedido) numa interface Gradio com três abas e aviso obrigatório visível no topo (*"Protótipo experimental; previsões de um classificador de recortes treinado no CODEBRIM — não substitui a inspeção"*):

1. **Anotação Ativa (Loop AL):** ordena $K \in [5, 40]$ recortes por qualquer das 6 estratégias, apresenta a razão da prioridade (incerteza, desacordo BALD, distância CoreSet, gradiente BADGE e sinalização de classe rara/crítica provável), **oculta a previsão do modelo por omissão** (com opção `--revelar` para testar ancoragem), regista o tempo real em `runs/anotacoes.csv` e re-treina a cabeça linear em **~9–10 s** em CPU, atualizando ao vivo a curva de Macro-F1 em validação e o gráfico de composição de $L$.
2. **Classificador & Inspeção (OOD + Fatiamento):** classifica recortes únicos (`1×1`) ou imagens inteiras fatiadas em grelha (`2×2`, `3×3`), exibe probabilidades calibradas com limiar próprio por classe, recomenda revisão humana quando $|p_c - \tau_c| < 0{,}15$, mostra os 6 vizinhos mais próximos do treino no espaço DINOv2 e ativa um **detetor OOD** empírico (resolução $< 32$ px, proporção $> 4{:}1$ ou similaridade cosseno máxima ao treino $< 0{,}629$, 1.º percentil da validação).
3. **Priorizar Lote Sem Rótulos:** aceita múltiplos ficheiros externos e devolve a fila ordenada "anotar a seguir" com razão e sinalização OOD.

A equivalência entre a aplicação e o pipeline de treino foi verificada em 5 imagens de validação em [`scripts/verificar_app_vs_notebook.py`](../scripts/verificar_app_vs_notebook.py) e [`scripts/testar_app.py`](../scripts/testar_app.py): diferença máxima $|\Delta p| = \mathbf{2{,}80\times 10^{-6}} < 10^{-5}$ (latência mediana de pedido **576 ms** em CPU após arranque único).

![Captura da aplicação Gradio P2-D3](figuras/fig5_app.png)
*Figura 5: Captura real do protótipo Gradio P2-D3 (Aba 1: fila ordenada com razão, ocultamento de previsão anti-ancoragem, curva na validação e composição de $L$).*

---

## 8. Ética, Licenças e Uso de Inteligência Artificial

- **Licenças:** os dados CODEBRIM mantêm licença *"Other (Non-Commercial)"* (Mundt et al., 2019), permanecendo fora do controlo de versões (`.gitignore` exclui `data/*` exceto `splits.csv` e `splits.json`). Os pesos pré-treinados DINOv2 (`vit_small_patch14_dinov2.lvd142m`), EfficientNet-B0 e ViT-S/16 distribuem-se sob licença **Apache-2.0**.
- **Riscos de implantação:** falsos negativos em `ExposedBars` ou `CorrosionStain` acarretam risco estrutural direto; por isso a ferramenta posiciona-se exclusivamente como apoio à triagem de anotação e revisão humana, nunca como sistema autónomo de certificação.
- **Registo de IA (`AI_LOG.md`):** todas as interações de código, depuração e redação com assistentes de IA foram registadas e verificadas por execução independente (`contar_codebrim.py`, `verificar_protocolo.py`, `testar_app.py`). A auditoria frase-a-frase da discussão (`IA-6`) confirmou alinhamento integral entre o texto da Secção 5–6 e os ficheiros gerados em `paper/tabelas/` e `runs/`.

---

## 9. Contribuições (CRediT), Conclusão e Passagem a Artigo

| Papel | Membro | Contributo CRediT | Evidência no Repositório |
| --- | --- | --- | --- |
| **A1** | Fausto Cananga | *Data curation · Software (integração) · Project administration* | `src/dados.py`, `src/extrair.py`, `src/redundancia.py`, `PROTOCOLO.md`, `src/inferencia.py` |
| **A2** | Gabriela Cardoso | *Software · Investigation* | `src/probe.py`, `src/baseline.py`, `src/backbones.py`, `scripts/comparar_backbones.py` |
| **A3** | Gonçalo Vilarinho | *Methodology · Investigation · Visualization* | `src/al.py`, `src/al_ft.py`, `scripts/afinar_ft.py`, Emenda 1, porta-voz P2-D2 |
| **A4** | Pedro Ribeiro | *Formal analysis · Software* | `src/app.py`, `src/enviesamento.py`, `paper/tabelas/tabela2_*`, `top10_adquiridos.*` |
| **A5** | Marco Maceda | *Formal analysis · Validation · Visualization* | `src/avaliar.py`, `src/calibrar.py`, `src/xai.py`, `paper/figuras/fig1..4.py` |

**Conclusão:** o Active Learning reduz de forma consistente e estatisticamente suportada em **~25%–37%** os rótulos necessários para atingir 95% do desempenho completo no CODEBRIM, sendo mais expressivo quando há ajuste de representação (*fine-tuning* em CNN e ViT) e nas estratégias de incerteza epistémica (*BALD*) no regime congelado (DINOv2).

**Passagem a artigo (próximos passos pós-semestre):** (1) alargar para 5–10 *seeds* e estender a grelha de *lr*; (2) acrescentar a curva de segmentação de fissuras no **SegCODEBRIM** (licença MIT) e um segundo domínio multi-dano (**dacl10k** ou dataset de fachadas do orientador); (3) realizar campanha cronometrada com $\ge 2$ anotadores independentes para medir $\kappa$ e o efeito real da ancoragem; (4) submeter às revistas alvo (*Automation in Construction*, *Computer-Aided Civil and Infrastructure Engineering*, *Structural Health Monitoring* ou *Engineering Applications of Artificial Intelligence*).

---

## Referências

1. Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020). Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds. *ICLR*.
2. Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR*.
3. Flotzinger, J., Rösch, P. J., & Braml, T. (2024). dacl10k: Benchmark for Semantic Bridge Damage Segmentation. *arXiv:2309.00460*.
4. Gal, Y., Islam, R., & Ghahramani, Z. (2017). Deep Bayesian Active Learning with Image Data. *ICML*.
5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
6. Jaziri, A., Mundt, M., et al. (2024). Designing an Effective Active Learning Pipeline for Crack Segmentation (SegCODEBRIM). *WACV Workshops*.
7. Loy, A., & Korobova, S. (2023). Bootstrapping Clustered Data in R using lmeresampler. *The R Journal*.
8. Mundt, M., Majumder, S., Murali, S., Panetsos, P., & Ramesh, V. (2019). Meta-Learning Convolutional Neural Architectures for Multi-Target Concrete Defect Classification with the CODEBRIM Dataset. *CVPR*.
9. Munjal, P., Hayat, N., Hayat, M., Sourati, J., & Khan, S. (2022). Towards Robust and Reproducible Active Learning Using Neural Networks. *CVPR*.
10. Oquab, M., et al. (2023/2024). DINOv2: Learning Robust Visual Features without Supervision. *TMLR* (*arXiv:2304.07193*).
11. Rosbach, E., et al. (2026). Stuck on Suggestions: How AI Assistance Anchors Expert Decisions. *arXiv:2603.11821*.
12. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.
13. Sener, O., & Savarese, S. (2018). Active Learning for Convolutional Neural Networks: A Core-Set Approach. *ICLR*.
14. Settles, B. (2009). Active Learning Literature Survey. *Tech. Report 1648, UW-Madison*.
15. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML*.
