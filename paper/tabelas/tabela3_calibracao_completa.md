# Tabela 3 — Calibracao (ECE marginal por classe, 10 bins, antes vs depois de Temperature Scaling)

## 3A. DINOv2 ViT-S/14 congelado (media das 3 seeds, 18 corridas)

| Estrategia | ECE 5% (antes -> depois) | ECE 20% (antes -> depois) | ECE 40% (antes -> depois) | T* (20%) | T* (40%) |
| --- | --- | --- | --- | --- | --- |
| badge | 0.0773 -> 0.0814 | 0.0446 -> 0.0481 | 0.0398 -> 0.0442 | 1.214 | 1.248 |
| entropia | 0.0773 -> 0.0814 | 0.0432 -> 0.0490 | 0.0416 -> 0.0448 | 1.254 | 1.249 |
| margem | 0.0773 -> 0.0814 | 0.0430 -> 0.0470 | 0.0408 -> 0.0448 | 1.250 | 1.247 |
| bald | 0.0757 -> 0.0810 | 0.0464 -> 0.0490 | 0.0436 -> 0.0450 | 1.110 | 1.036 |
| aleatoria | 0.0773 -> 0.0814 | 0.0510 -> 0.0520 | 0.0449 -> 0.0470 | 1.377 | 1.431 |
| coreset | 0.0773 -> 0.0814 | 0.0485 -> 0.0540 | 0.0440 -> 0.0504 | 1.244 | 1.260 |

## 3B. CNN e ViT (ECE nao calibrado nas 3 seeds, 36 corridas)

| Backbone | Estrategia | ECE 5% | ECE 20% | ECE 40% |
| --- | --- | --- | --- | --- |
| CNN (EfficientNet-B0, fine-tune) | aleatoria | 0.0941 | 0.0587 | 0.0489 |
| CNN (EfficientNet-B0, fine-tune) | entropia | 0.0941 | 0.0492 | 0.0438 |
| CNN (EfficientNet-B0, fine-tune) | margem | 0.0941 | 0.0487 | 0.0437 |
| CNN (EfficientNet-B0, fine-tune) | bald | 0.0928 | 0.0458 | 0.0444 |
| CNN (EfficientNet-B0, fine-tune) | coreset | 0.0941 | 0.0480 | 0.0431 |
| CNN (EfficientNet-B0, fine-tune) | badge | 0.0941 | 0.0497 | 0.0427 |
| Transformer (ViT-S/16, fine-tune) | aleatoria | 0.0860 | 0.0488 | 0.0474 |
| Transformer (ViT-S/16, fine-tune) | entropia | 0.0864 | 0.0444 | 0.0429 |
| Transformer (ViT-S/16, fine-tune) | margem | 0.0859 | 0.0450 | 0.0416 |
| Transformer (ViT-S/16, fine-tune) | bald | 0.0881 | 0.0441 | 0.0437 |
| Transformer (ViT-S/16, fine-tune) | coreset | 0.0850 | 0.0458 | 0.0410 |
| Transformer (ViT-S/16, fine-tune) | badge | 0.0868 | 0.0453 | 0.0426 |

## 3C. Confirmacao GPU de Temperature Scaling em CNN e ViT (seed 0; T* ajustado na validacao)

| Backbone | Condicao | n rotulos | T* (val) | ECE antes | ECE depois | F1 teste |
| --- | --- | --- | --- | --- | --- | --- |
| cnn | teto_100% | 6438 | 2.209 | 0.0463 | 0.0371 | 0.8657 |
| cnn | aleatoria_20% | 1285 | 1.895 | 0.0641 | 0.0540 | 0.8189 |
| cnn | coreset_20%_L_r06 | 1285 | 1.920 | 0.0483 | 0.0374 | 0.8525 |
| vit | teto_100% | 6438 | 2.296 | 0.0425 | 0.0292 | 0.8974 |
| vit | aleatoria_20% | 1285 | 2.184 | 0.0496 | 0.0414 | 0.8611 |
| vit | coreset_20%_L_r06 | 1285 | 2.046 | 0.0500 | 0.0374 | 0.8653 |
