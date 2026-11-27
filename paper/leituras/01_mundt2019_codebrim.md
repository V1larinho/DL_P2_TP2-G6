# Ficha de Leitura 01 — CODEBRIM (Mundt et al., CVPR 2019)

- **Referência:** Mundt, M., Majumder, S., Murali, S., Panetsos, P., & Ramesh, V. (2019). *Meta-Learning Convolutional Neural Architectures for Multi-Target Concrete Defect Classification with the CODEBRIM Dataset*. CVPR 2019 (arXiv:1904.08486).
- **Dataset:** Zenodo [`10.5281/zenodo.2620293`](https://doi.org/10.5281/zenodo.2620293) · Licença *"Other (Non-Commercial)"*.

## 1. Problema e Motivação
Inspeções reais de pontes de betão (incluindo capturas por UAV no projeto europeu AEROBI) produzem imagens de alta resolução com **patologias co-ocorrentes e sobrepostas** (ex.: fissura associada a delaminação e armadura exposta com corrosão). Datasets anteriores tratavam a tarefa como classificação binária (fissura vs não-fissura), falhando em representar o carácter multi-rótulo da inspeção estrutural.

## 2. Dados e Desenho Experimental
- **Escala publicada:** 1 590 imagens de **30 pontes**, 5 354 caixas anotadas em 5 classes de defeito + 2 506 caixas de fundo (`Background`).
- **Contagens verificadas neste projeto (`scripts/contar_codebrim.py`):** 7 677 recortes utilizáveis (6 438 treino / 611 validação / 628 teste) de 1 522 imagens de origem; 52 recortes excluídos por vetor de rótulos todo a zero; 1 990 recortes (25,9%) com $\ge 2$ defeitos em 29 combinações.
- **Divisão oficial:** validação e teste balanceados (~150 recortes positivos por classe); treino fortemente desbalanceado (*Efflorescence* é a mais rara com 543 positivos, 8,4% do treino). Agrupamento por **imagem de origem** (0 fugas entre partições).
- **Função de perda e decisão:** sigmoide independente por classe com *Binary Cross-Entropy* (BCE), não softmax, devido à natureza multi-rótulo.

## 3. Limitações Identificadas no Projeto
1. O teste balanceado faz com que o Macro-F1 não reflita o prior natural de campo; é obrigatório reportar F1 por classe com IC.
2. A divisão por imagem (não por ponte) impede medir generalização estrita para pontes nunca vistas (`PROTOCOLO.md` §2).
3. Não usar `CODEBRIM_classification_balanced_dataset.zip`, pois replica amostras no treino e destrói a composição honesta de $L$.

## 4. Aplicação no Projeto
- Pipeline de leitura, verificação de fuga e geração de $L_0$: [`src/dados.py`](../../src/dados.py), [`scripts/contar_codebrim.py`](../../scripts/contar_codebrim.py).
- Cabeça linear com `BCEWithLogitsLoss`: [`src/probe.py`](../../src/probe.py).
