# Ficha de Leitura 08 — Calibração e Temperature Scaling (Guo et al., ICML 2017)

- **Referência:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. Proceedings of the 34th International Conference on Machine Learning (ICML).

## 1. Problema: Confiança vs Exatidão
Redes neuronais modernas alcançam alta exatidão mas tendem a produzir probabilidades **sobreconfiantes**, desalinhadas das frequências empíricas reais. A métrica padrão de erro de calibração é o **ECE** (*Expected Calibration Error*), obtido particionando $[0,1]$ em $M$ intervalos (*bins*) e medindo a diferença ponderada $| \text{acc}(B_m) - \text{conf}(B_m) |$.

## 2. Temperature Scaling e Adaptação Multi-Rótulo
O *temperature scaling* é um método pós-processamento simples, monotónico e de **1 único parâmetro escalar $T > 0$** ajustado por minimização da perda logarítmica (*NLL / BCE*) no conjunto de **validação** (nunca no teste):
$$p_c^{\text{cal}}(x) = \sigma\!\left(\frac{z_c(x)}{T}\right).$$
Como a divisão por $T > 0$ preserva a ordenação dos logits, o ranking de previsões mantém-se, ajustando apenas a calibração das probabilidades.
- **No CODEBRIM (multi-rótulo):** conforme fixado em `PROTOCOLO.md` §3–§4 e `AI_LOG.md` §3, calculamos a **ECE marginal por classe** (10 *bins*) seguida da média sobre as 6 classes (`baseline.ece_macro`), pois a ECE *top-1* de classificação exclusiva não se aplica a sigmoides independentes.

## 3. Aplicação no Projeto
- `probe.temperatura` (otimização L-BFGS de $\log T$ sobre BCE na validação) e `baseline.ece_macro`: [`src/probe.py`](../../src/probe.py), [`src/baseline.py`](../../src/baseline.py).
- Avaliação completa antes vs depois de *temperature scaling* e teste da hipótese exploratória **H4**: [`src/calibrar.py`](../../src/calibrar.py), Tabela 3.
- Aplicação em inferência interativa para orientar revisão humana: [`src/inferencia.py`](../../src/inferencia.py).
