# Questões de Defesa do Tema C (`C3_DL_P2_TemaC §9`)

> Fonte: Protocolo do Projeto P2 — Tema C (AL 1), §9. Respostas fundamentadas nos resultados experimentais reais registados em `paper/tabelas/` e `PROTOCOLO.md`.

---

### Questão 1 — Hiperparâmetros por estratégia
**Pergunta:** *Um colega afinou a taxa de aprendizagem separadamente para cada estratégia, na validação, e a BADGE ficou melhor. O que está errado?*

**Resposta:**
Viola a regra de comparação justa (`PROTOCOLO.md` §2 e §6; Munjal et al., 2022). Ao re-afinar a taxa de aprendizagem por estratégia, o ganho atribuído ao algoritmo de aquisição (BADGE) fica **confundido com o efeito do otimizador e com sobre-ajustamento à escolha de hiperparâmetros** — em particular quando a validação tem dimensão limitada (no CODEBRIM, 611 recortes).

Para isolar o efeito puro da estratégia de aquisição, os hiperparâmetros (épocas, `lr`, *weight decay*, *batch size*) têm de ser escolhidos **uma única vez na validação com a estratégia de controlo (aleatória)** e congelados para todas as estratégias — como foi feito em `src/baseline.py` (`HIPER`) para o DINOv2 congelado e em `scripts/afinar_ft.py` (`HIPER_FT`) para EfficientNet-B0 e ViT-S/16.

---

### Questão 2 — Aleatória ganha
**Pergunta:** *A estratégia aleatória iguala ou supera a entropia em todas as rondas. O projeto falhou?*

**Resposta:**
**Não.** Um resultado nulo ou negativo bem medido é um resultado científico válido e informativo (`PROTOCOLO.md` §4: *"Se nenhuma estratégia superar a aleatória, o resultado é esse — com análise do porquê"*). Na literatura de Active Learning com representações pré-treinadas fortes e grandes orçamentos por ronda (Munjal et al., 2022), a amostragem aleatória é uma baseline surpreendentemente forte porque mantém a distribuição natural do pool sem colapsar em regiões redundantes.

Quando a aleatória iguala ou bate a entropia, o projeto deve diagnosticar o **porquê** através de evidência quantitativa:
1. **Saturação precoce / representação forte:** no nosso ensaio inicial com DINOv2 ViT-S/14 congelado, 5% dos rótulos já atingem Macro-F1 = 0,74–0,77 contra teto de 0,831, deixando margem estreita (razão da Emenda 1 com CNN e ViT em *fine-tuning*).
2. **Redundância ou quase-duplicados no pool:** se a incerteza pura escolhe vários recortes da mesma região difícil ou da mesma imagem de ponte (`src/redundancia.py` mediu 21,5% do pool redundante a $\tau = 0{,}868$), desperdiça o orçamento de lote `K`.
3. **Enviesamento da seleção ou desajuste dos limiares de decisão** por classe face à distribuição real.

---

### Questão 3 — Calibração enviesada
**Pergunta:** *O modelo treinado com amostras ativas tem Macro-F1 superior mas ECE 0,12 contra 0,05 do aleatório, para o mesmo orçamento. Porquê, e importa para o assistente de anotação?*

**Resposta:**
**Porquê:** A amostragem ativa (sobretudo incerteza/entropia/margem) escolhe deliberadamente amostras **junto à fronteira de decisão**, onde a densidade e a proporção real de classes em $L$ deixam de corresponder à distribuição populacional (*covariate/sampling shift*). Isso distorce o enviesamento (*bias*) das saídas logísticas e torna as probabilidades superconfiantes ou subconfiantes, degradando a calibração (ECE sobe), mesmo quando a ordenação ou fronteira de classificação (Macro-F1) melhora.

**Importa para o assistente de anotação?** **Sim, diretamente.** No assistente (`src/app.py` e `src/inferencia.py`), as probabilidades alimentam:
1. A **decisão por limiar próprio de classe** e o **alerta de revisão humana** (quando $|p_c - \tau_c| < 0{,}15$);
2. O **cálculo de entropia/margem** que ordena a fila *"anotar a seguir"* e a mensagem de confiança mostrada ao inspetor.

Se as probabilidades estiverem descalibradas ($ECE = 0{,}12$), o alerta de revisão dispara demasiado cedo ou tarde e induz confiança errada no operador. Por isso aplicamos **temperature scaling** (`probe.temperatura`) ajustado exclusivamente na validação (`src/calibrar.py`, Tabela 3), verificando também que no nosso dataset o DINOv2 ativo não degradou a ECE face à aleatória (~0,040–0,045 a 40% antes da calibração, e menor após *temperature scaling*).
