# Tabela — Incerteza e calibracao (formato PL13; DINOv2 ViT-S/14 congelado, 20% dos rotulos)

Media ± dp nas 3 seeds. T* ajustado na validacao e aplicado ao teste; metricas no TESTE. Acc = acuracia por rotulo (Hamming) com limiares por classe da validacao. ECE marginal por classe, 10 bins. Cobertura 80% = 80% dos recortes com maior confianca media.

| Modelo | Acc | Macro-F1 | ECE antes | T otimo | ECE depois | Acc com cobertura de 80% |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (AL aleatorio, 20%) | 0.898 ± 0.007 | 0.797 ± 0.007 | 0.051 ± 0.003 | 1.378 ± 0.073 | 0.052 ± 0.002 | 0.931 ± 0.003 |
| Metodo avancado (BALD, 20%) | 0.914 ± 0.003 | 0.824 ± 0.006 | 0.046 ± 0.003 | 1.110 ± 0.004 | 0.049 ± 0.004 | 0.941 ± 0.002 |

Verificacao: a acuracia e identica antes e depois do T-scaling em todas as corridas (assert no codigo; o limiar e transformado com o mesmo T).

## Incerteza preditiva

| Metodo | Modelo | dp preditivo medio | Correlacao dp vs erro por recorte |
| --- | --- | --- | --- |
| MC Dropout (T=30, p=0,2) | BALD 20% | 0.0575 | +0.482 |
| Ensemble 3 seeds | Baseline | 0.0450 | +0.477 |
| Ensemble 3 seeds | Metodo avancado | 0.0259 | +0.452 |
