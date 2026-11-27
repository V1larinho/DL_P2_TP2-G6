# Apresentação Final P2-D5 (05/01) e Defesa Individual (07/01) — Grupo TP2-G6

> Roteiro para a apresentação final de 15 min + guião de defesa individual (coerente com CRediT e com os resultados verificados em `paper/tabelas/` e `paper/relatorio.md`).

---

## 1. Estrutura da Apresentação (10–12 diapositivos · 15 min)

1. **Título e Pergunta Central (1 min · A3):** Active Learning para defeitos em pontes de betão (CODEBRIM). *Com que fração dos rótulos uma estratégia ativa atinge 95% do teto face à aleatória — e isso vale nas classes raras/críticas?*
2. **Problema Operacional e Ângulo Drone (1,5 min · A1):** Inspeção de infraestruturas, custo de anotação especializada e extensão para vídeo de drone (21,5% do pool redundante a $\tau = 0{,}868$).
3. **Dataset CODEBRIM e Integridade (1,5 min · A1):** 7 677 recortes utilizáveis (52 sem rótulo excluídos), 1 522 imagens, 0 fugas entre partições, 25,9% multi-rótulo. Separação entre raridade (*Efflorescence*, 8,4% do treino) e criticidade (*CorrosionStain*, *ExposedBars*). Mostrar `amostra_classes.png`.
4. **Protocolo Experimental e Emenda 1 (2 min · A3 / A2):** 3 backbones (CNN EfficientNet-B0 *fine-tune*, ViT-S/16 *fine-tune*, DINOv2 ViT-S/14 congelado no fim), 6 estratégias, `L0 = 5%` por classe, `K = 2,5%`, orçamento 40% (14 rondas × 3 seeds = 54 corridas), hiperparâmetros congelados na validação com aleatória. Mostrar `fig1_ciclo_al.png`.
5. **Resultados Globais — Tabela 1 e Curvas (2,5 min · A2 / A5):** Mostrar `fig2_curvas_al.png`.
   - **H1 confirmada nos 3 backbones:** CNN 5/5 (+0,018 a +0,021 ALC; 18,3% → 11,5% BADGE), ViT 5/5 (+0,010 a +0,017; 13,8% → 10,4% CoreSet/BALD), DINOv2 3/5 (BALD +0,0178, entropia +0,0154, margem +0,0151; 14,9% → 10,7%).
   - Inversão do CoreSet: topo com *fine-tuning*, nulo com embeddings congelados.
6. **Classes Raras, Enviesamento e Regra de Paragem (2 min · A4):** Mostrar `fig3_raras_composicao.png` e Tabela 2. H2 parcial: eflorescência ganha significativamente na CNN (CoreSet +0,072, BALD +0,061, BADGE +0,056). Incerteza enriquece multi-rótulo e classes raras; regra de paragem na validação.
7. **Calibração (H4) e Explicabilidade XAI (2 min · A5):** Mostrar `fig_calibracao.png` e `fig4_xai_tsne.png`. H4 não confirmada (AL não degrada ECE face à aleatória; *temperature scaling* na validação reduz ECE). Grad-CAM vs atenção `[CLS]` DINOv2 nos recortes adquiridos + t-SNE.
8. **Protótipo Gradio P2-D3 e Piloto de Anotação (1,5 min · A1 / A4):** Mostrar `fig5_app.png`. Previsão oculta anti-ancoragem (Rosbach et al., 2026), re-treino em segundos, curva de validação e composição ao vivo, detetor OOD (`max_cos < 0,629`), verificação app vs treino (`2,18e-6 < 1e-5`), piloto real de 42 anotações.
9. **Limitações, Ética e Passagem a Artigo (1 min · Todos):** 3 seeds, `lr` no limite da grelha, divisão por imagem vs ponte, teste balanceado; SegCODEBRIM + segundo domínio (fachadas/dacl10k) após semestre.

---

## 2. Banco de Perguntas para a Defesa Individual (07/01)

1. **Porque é que a comparação justa é a aleatória e não o teto a 100%?** Porque a aleatória mede o valor marginal de escolher inteligentemente os mesmos $K$ recortes sob orçamento idêntico, isolando a aquisição da capacidade do classificador.
2. **Porque separaram raridade de criticidade na H2?** Porque no CODEBRIM medido, *Efflorescence* é a classe mais rara (8,4% do treino; 543 positivos), enquanto *ExposedBars* (18,9%) e *CorrosionStain* (19,6%) são estruturalmente críticas mas de frequência intermédia.
3. **Porque o CoreSet funciona em CNN/ViT e falha no DINOv2 congelado?** Com *fine-tuning*, $h(x)$ adapta-se à fronteira dos defeitos em cada ronda; no DINOv2 congelado, a distância euclidiana/cosseno no espaço pré-treinado inclui variação visual irrelevante (ex.: fundo/textura), desperdiçando orçamento.
4. **Porque o bootstrap reamostra imagens de origem e não recortes?** Porque recortes da mesma imagem de ponte são correlacionados (dependência intra-cluster); reamostrar recortes subestimaria a variância e inflamaria falsos positivos estatísticos.
5. **Porque o teste foi avaliado em todas as rondas se o protocolo diz "congelado"?** Nunca foi lido para afinar `lr`, limiares ou temperatura (todos escolhidos na validação com a aleatória); foi apenas avaliado após fecho do protocolo para produzir as curvas de eficiência e probabilidades `P_r*.npy` para o bootstrap.
6. **Como funciona o BADGE multi-rótulo e o BALD numa cabeça linear?** O BALD usa `nn.Dropout(p=0.2)` na cabeça (`T=10` passagens) para não colapsar na entropia determinística; o BADGE usa o produto externo $(p - \hat{y}) \otimes h(x)$ com pseudo-rótulo binário $\hat{y}_c = \mathbb{1}[p_c \ge 0{,}5]$ seguido de $k$-means++.
7. **Como garantiram que a app Gradio reproduz o modelo treinado?** `src/inferencia.py` reutiliza exatamente `extrair.construir()` para transformação bicúbica e normalização ImageNet, com diferença máxima medida de $2{,}18\times 10^{-6} < 10^{-5}$ (`scripts/verificar_app_vs_notebook.py`).
8. **Qual é a responsabilidade CRediT e o contributo concreto de cada membro?** A1 (dados, fugas, embeddings, integração app), A2 (baselines, tetos 100%, comparação backbones), A3 (simulador AL, estratégias, Emenda 1, porta-voz), A4 (app anti-ancoragem, enviesamento, classes raras), A5 (bootstrap cruzado, ECE/T-scaling, XAI/Grad-CAM).
