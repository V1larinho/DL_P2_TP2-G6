# Ficha de Leitura 09 — SegCODEBRIM e Extensão de Segmentação (Jaziri et al., WACV 2024)

- **Referência:** Jaziri, A., Mundt, M., et al. (2024). *Designing an Effective Active Learning Pipeline for Crack Segmentation*. WACV 2024 Workshops (Zenodo `10.5281/zenodo.10071534`, licença MIT).

## 1. Relação com o CODEBRIM e Motivação
O **SegCODEBRIM** acrescenta **420 máscaras densas de segmentação de fissuras** sobre um subconjunto das imagens do CODEBRIM original, sob licença permissiva **MIT**. Enquanto o CODEBRIM principal avalia classificação multi-rótulo ao nível de recorte (6 classes), o SegCODEBRIM permite estudar Active Learning ao nível de **píxel** (incerteza por píxel / métrica Dice vs número de imagens anotadas).

## 2. Papel no Desenho do Projeto (Extensão Sancionada)
- **Por que não substituiu o CODEBRIM principal:** tem apenas 1 classe de defeito (fissura), pelo que não testa a entropia multi-rótulo nem a separação entre raridade (eflorescência) e criticidade (corrosão/armadura exposta) exigidas pelo Tema C (`docs/DATASETS.md` §2).
- **Por que é a extensão natural pós-semestre:** partilha o mesmo domínio físico e imagens de origem que o CODEBRIM, viabilizando uma segunda curva experimental (*Dice* vs imagens anotadas) com baixo custo de adaptação na continuação do trabalho para artigo (`C3_DL_P2_TemaC` §5.5 e `docs/DATASETS.md` §5 Nível 2).

## 3. Aplicação e Alinhamento no Projeto
- Documentação comparativa e análise de licenças (CODEBRIM não comercial vs SegCODEBRIM MIT): [`docs/DATASETS.md`](../../docs/DATASETS.md).
- Roteiro de continuação para artigo (reunião de passagem): [`paper/relatorio.md`](../relatorio.md) §9.
