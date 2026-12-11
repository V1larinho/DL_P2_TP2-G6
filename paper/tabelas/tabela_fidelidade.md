# Tabela — Fidelidade das explicacoes (curva de delecao, CNN EfficientNet-B0 teto, seed 0)

10 recortes de teste (2 por classe de defeito, positivos com p mais proxima de 0,8); 10 passos; pixeis substituidos pela cor media; SHAP Partition com mascara blur(32,32), max_evals=500. AUC normalizada: menor = mais fiel. Diferenca = AUC(aleatorio) - AUC(mapa), IC 95% bootstrap por imagem.

| Mapa | AUC media (dp) | Melhor do que o aleatorio? | Dif. vs aleatorio [IC 95%] | Imagens em que vence |
| --- | --- | --- | --- | --- |
| Grad-CAM | 0.323 (0.291) | Inconclusivo (IC inclui 0) | -0.092 [-0.286; +0.056] | 5/10 |
| SHAP | 0.341 (0.287) | Inconclusivo (IC inclui 0) | -0.110 [-0.305; +0.086] | 4/10 |
| Aleatorio | 0.231 (0.178) | — | — | — |

## Por imagem

| Recorte | Classe | p original | AUC Grad-CAM | AUC SHAP | AUC aleatorio |
| --- | --- | --- | --- | --- | --- |
| image_0001072_crop_0000004.png | Crack | 0.821 | 0.057 | 0.048 | 0.204 |
| image_0000761_crop_0000006.png | Crack | 0.881 | 0.076 | 0.086 | 0.308 |
| image_0000799_crop_0000001.png | Spallation | 0.804 | 0.840 | 0.814 | 0.074 |
| image_0001110_crop_0000002.png | Spallation | 0.795 | 0.666 | 0.129 | 0.533 |
| image_0000428_crop_0000002.png | Efflorescence | 0.840 | 0.082 | 0.135 | 0.170 |
| image_0000119_crop_0000001.png | Efflorescence | 0.747 | 0.041 | 0.072 | 0.041 |
| image_0001430_crop_0000003.png | ExposedBars | 0.806 | 0.116 | 0.378 | 0.137 |
| image_0000782_crop_0000001.png | ExposedBars | 0.828 | 0.349 | 0.617 | 0.286 |
| image_0000144_crop_0000001.png | CorrosionStain | 0.792 | 0.474 | 0.438 | 0.046 |
| image_0001251_crop_0000007.png | CorrosionStain | 0.774 | 0.528 | 0.692 | 0.510 |
