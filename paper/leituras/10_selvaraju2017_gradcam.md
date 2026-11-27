# Ficha de Leitura 10 — Grad-CAM (Selvaraju et al., ICCV 2017)

- **Referência:** Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. Proceedings of the IEEE International Conference on Computer Vision (ICCV).

## 1. Ideia Central
O **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) produz mapas de explicação espacial específicos de cada classe $c$ para qualquer CNN sem alterar a arquitetura. Usando os gradientes da pontuação da classe $y^c$ (antes da sigmoide/softmax) em relação aos mapas de ativação $A^k$ da última camada convolucional, calcula pesos de importância por canal via *global average pooling*:
$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right).$$
O `ReLU` retém apenas as regiões que contribuem positivamente para a classe alvo $c$, propriedade útil em **multi-rótulo** para isolar onde está a corrosão, a armadura exposta ou a eflorescência num mesmo recorte.

## 2. Complemento com Atenção ViT (DINOv2)
Em arquiteturas *Vision Transformer* como o DINOv2 ViT-S/14, a explicação visual obtém-se diretamente da atenção média entre cabeças do token `[CLS]` para os patches espaciais ($16 \times 16$) no último bloco. Comparar Grad-CAM da EfficientNet-B0 com a atenção `[CLS]` do DINOv2 permite verificar se os recortes mais adquiridos pelo AL concentram informação em patologias reais e não em fundo ou artefactos.

## 3. Aplicação no Projeto
- Implementação do Grad-CAM sobre `rede.extrator.conv_head` (EfficientNet-B0) e atenção `[CLS]` do último bloco DINOv2 nos 6 recortes representativos mais adquiridos: [`src/xai.py`](../../src/xai.py), [`paper/figuras/fig4.py`](../figuras/fig4.py).
