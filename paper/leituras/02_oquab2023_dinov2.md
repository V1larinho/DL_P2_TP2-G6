# Ficha de Leitura 02 — DINOv2 (Oquab et al., 2023/2024)

- **Referência:** Oquab, M., Darcet, T., Moutakanni, T., et al. (2023/2024). *DINOv2: Learning Robust Visual Features without Supervision*. TMLR (arXiv:2304.07193).
- **Modelo usado:** `vit_small_patch14_dinov2.lvd142m` (`timm 1.0.30`, 22M parâmetros, embedding CLS de dimensão 384, licença Apache-2.0).

## 1. Ideia Central
Treino auto-supervisionado discriminativo (*self-distillation* a nível de imagem e de patch sobre 142M de imagens curadas, LVD-142M) que produz representações visuais de uso geral diretamente separáveis por classificadores lineares simples (*linear probing*) ou k-NN sem *fine-tuning* do extrator.

## 2. Aspetos Técnicos Relevantes para o Projeto
- **Pré-processamento e escala:** os pesos publicados no `timm` assumem resolução nativa de 518 px; com `dynamic_img_size=True` adaptam-se a $224 \times 224$ px ($16 \times 16 = 256$ patches de $14 \times 14$).
- **Linear probe oficial vs nosso caso:** o repositório oficial usa softmax multi-classe; no CODEBRIM (multi-rótulo) substituímos pela cabeça com 6 sigmoides independentes (`BCEWithLogitsLoss`) sobre embeddings normalizados $L_2$.
- **Atenção espacial:** os pesos de autoatenção do token `[CLS]` no último bloco transformador (`net.blocks[-1].attn`) localizam regiões salientes sem requerer gradientes.

## 3. Impacto Observado no Active Learning (Emenda 1)
- **Eficiência computacional:** extrair os 7 677 embeddings uma vez demora 475 s em CPU; depois, 18 corridas completas (6 estratégias × 3 seeds × 14 rondas) correm em poucos minutos.
- **Saturação precoce ("muito eficiente"):** com apenas 5% dos rótulos (~315 recortes), o DINOv2 congelado já atinge Macro-F1 $\approx 0{,}75$ (contra teto 0,831), estreitando o ganho visível face a CNN/ViT treinados por ronda. Por isso passou a ser a **referência final** na Emenda 1.

## 4. Aplicação no Projeto
- Extração retomável e verificação de sanidade (k-NN $k=20$ na validação = 0,7000 vs acaso 0,2551): [`src/extrair.py`](../../src/extrair.py), [`scripts/sanidade_knn.py`](../../scripts/sanidade_knn.py).
- Inferência e mapa de atenção `[CLS]`: [`src/inferencia.py`](../../src/inferencia.py), [`src/xai.py`](../../src/xai.py).
