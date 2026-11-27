# Ficha de Leitura 05 — CoreSet (Sener & Savarese, ICLR 2018)

- **Referência:** Sener, O., & Savarese, S. (2018). *Active Learning for Convolutional Neural Networks: A Core-Set Approach*. International Conference on Learning Representations (ICLR).

## 1. Ideia Central
Em aprendizagem profunda baseada em lotes (*batch AL*), adquirir amostras apenas por incerteza individual provoca alta correlação entre os exemplos escolhidos no mesmo lote. Sener & Savarese formulam a seleção de um lote como um problema geométrico de cobertura: minimizar a diferença entre a perda média no conjunto rotulado $L$ e no pool total $L \cup U$ equivale a minimizar o raio de cobertura no espaço das representações — resolvido de forma gulosa pelo algoritmo **$k$-center greedy** sobre as características penúltimas $h(x)$.

## 2. Algoritmo ($k$-center greedy)
1. Para cada candidato $x_u \in U$, calcular a distância mínima ao conjunto já rotulado $L$: $d_{\min}(u) = \min_{x_l \in L} \|h(x_u) - h(x_l)\|_2$.
2. Selecionar iterativamente $K$ vezes o candidato $u^* = \arg\max_{u \in U} d_{\min}(u)$, adicioná-lo ao conjunto coberto e atualizar $d_{\min}(u) \leftarrow \min(d_{\min}(u), \|h(x_u) - h(x_{u^*})\|_2)$.
3. Sobre embeddings normalizados $L_2$, a distância euclidiana ao quadrado ordena exatamente o mesmo critério que a distância cosseno.

## 3. Achado Experimental Crítico no CODEBRIM
Os nossos resultados mostram uma **inversão de desempenho dependente do regime de representação**:
- **Com *fine-tuning* (CNN e ViT):** `coreset` é uma das melhores estratégias (1.º lugar no ViT com $\Delta\text{ALC} = +0{,}0169$; empatado em 1.º/2.º na CNN com $+0{,}0211$), pois o espaço $h(x)$ adapta-se em cada ronda à tarefa de defeitos.
- **Com DINOv2 congelado:** `coreset` não supera a aleatória (IC inclui 0), porque a distância puramente geométrica num espaço geral congelado seleciona diversidade visual irrelevante para a fronteira dos defeitos (ex.: fundos texturais atípicos).

## 4. Aplicação no Projeto
- Implementação por blocos para evitar estouro de memória em `al.escolher("coreset", ...)`: [`src/al.py`](../../src/al.py).
