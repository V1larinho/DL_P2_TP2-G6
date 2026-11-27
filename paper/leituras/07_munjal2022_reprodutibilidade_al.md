# Ficha de Leitura 07 — Reprodutibilidade em Active Learning (Munjal et al., CVPR 2022)

- **Referência:** Munjal, P., Hayat, N., Hayat, M., Sourati, J., & Khan, S. (2022). *Towards Robust and Reproducible Active Learning Using Neural Networks*. CVPR 2022.

## 1. Ideia Central
Munjal et al. demonstram que muitos ganhos publicados de Active Learning desaparecem ou invertem-se quando as condições experimentais são controladas com rigor: pequenas diferenças no conjunto inicial $L_0$, na inicialização de pesos, nos hiperparâmetros ou no critério de avaliação tornam comparações injustas e não reprodutíveis.

## 2. Regras Metodológicas Extraídas para o Nosso Protocolo
1. **Controlo estrito de $L_0$ e seeds:** todas as estratégias têm de partir exatamente do **mesmo** $L_0$ por seed (verificado aqui por hash SHA-256 em V1) e usar as mesmas seeds.
2. **Hiperparâmetros congelados na baseline aleatória:** nunca re-afinar `lr`, épocas ou limiares por estratégia de AL, pois isso mistura otimização com aquisição (`PROTOCOLO.md` §2 e §6).
3. **Amostragem aleatória como comparação justa:** com pré-treino forte ou *regularization* moderna, a aleatória é uma baseline exigente; qualquer afirmação de ganho exige múltiplas seeds e intervalos de confiança.
4. **Re-treino de raiz vs *warm start*:** re-treinar dos pesos pré-treinados em cada ronda garante que cada ponto da curva depende apenas do conjunto $L$ adquirido e não da trajetória histórica do otimizador.

## 3. Aplicação no Projeto
- Verificações automáticas V1, V2, V3, V5, V6: [`scripts/verificar_protocolo.py`](../../scripts/verificar_protocolo.py).
- Afinação única na validação com a estratégia aleatória: [`scripts/afinar_ft.py`](../../scripts/afinar_ft.py), `src/baseline.py`.
- Bootstrap cruzado agrupado por imagem × seed com diferenças emparelhadas: [`src/avaliar.py`](../../src/avaliar.py).
