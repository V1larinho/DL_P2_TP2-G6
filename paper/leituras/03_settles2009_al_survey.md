# Ficha de Leitura 03 — Active Learning Literature Survey (Settles, 2009)

- **Referência:** Settles, B. (2009). *Active Learning Literature Survey*. Computer Sciences Technical Report 1648, University of Wisconsin–Madison.

## 1. Ideia Central e Taxonomia
O *Active Learning* parte da hipótese de que um algoritmo de aprendizagem obtém maior desempenho com menos dados rotulados se puder escolher os exemplos a anotar. O cenário adotado no projeto é o **pool-based sampling**: existe um pequeno conjunto rotulado inicial $L_0$ e um grande conjunto não rotulado $U$ disponível em simultâneo; em ciclos iterativos, o modelo treinado em $L$ pontua $U$, adquire um lote de tamanho $K$, recebe rótulos do oráculo e repete até esgotar o orçamento.

## 2. Famílias de Estratégias Revistas
1. **Amostragem por incerteza (*uncertainty sampling*):** seleciona amostras onde o modelo atual está mais indeciso (entropia da distribuição prevista, menor confiança ou menor margem). Em classificação multi-rótulo binária por classe, a entropia estende-se à média das entropias binárias por etiqueta.
2. **Query-by-Committee / Desacordo:** seleciona amostras com maior discordância entre hipóteses consistentes com $L$ (antecessor conceitual do BALD via MC Dropout).
3. **Densidade / Representatividade:** evita selecionar *outliers* ou amostras redundantes ponderando a incerteza pela representatividade no espaço de entrada.

## 3. Armadilhas Documentadas e Relevantes para o CODEBRIM
- **Enviesamento da amostragem (*sampling bias*):** ao escolher perto da fronteira, $L$ deixa de seguir a distribuição populacional, podendo afetar calibração e cobertura de classes.
- **Aquisição em lote (*batch mode*):** selecionar top-$K$ apenas por incerteza tende a escolher exemplos quase idênticos em regiões incertas, desperdiçando orçamento (justifica o estudo de redundância `src/redundancia.py` e métodos como CoreSet/BADGE).
- **Custo de anotação:** contar recortes não equivale automaticamente a tempo humano constante por recorte.

## 4. Aplicação no Projeto
- Desenho do simulador pool-based (`L=5%`, `K=2,5%`, 14 rondas até 40%): [`src/al.py`](../../src/al.py), [`src/al_ft.py`](../../src/al_ft.py).
- Medição real de tempo humano por recorte na interface Gradio: [`src/app.py`](../../src/app.py).
