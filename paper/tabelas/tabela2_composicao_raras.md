# Tabela 2 — Classes raras/criticas a 20% dos rotulos e composicao do conjunto rotulado L

Prevalencia natural no pool (n=6438): Eflorescencia 8.4%, Corrosao 19.6%, Armadura exposta 18.9%, Fundo 33.9%, Multi-rotulo 25.5%.

| Estrategia | CNN Effl / Corr / ExpB | ViT Effl / Corr / ExpB | DINO Effl / Corr / ExpB | % Effl em L | % Corr em L | % ExpB em L | % Fundo em L | % Multi em L | % Mesmo grupo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aleatoria | 0.764 / 0.781 / 0.884 | 0.837 / 0.821 / 0.917 | 0.727 / 0.726 / 0.878 | 8.8% | 22.8% | 20.4% | 33.5% | 28.0% | 63.7% |
| entropia | 0.803 / 0.800 / 0.910 | 0.853 / 0.835 / 0.921 | 0.777 / 0.754 / 0.885 | 17.8% | 32.5% | 25.3% | 19.1% | 40.4% | 65.8% |
| margem | 0.809 / 0.777 / 0.917 | 0.843 / 0.841 / 0.927 | 0.763 / 0.744 / 0.887 | 17.1% | 33.2% | 25.9% | 18.7% | 40.5% | 66.0% |
| bald | 0.824 / 0.795 / 0.896 | 0.862 / 0.835 / 0.933 | 0.765 / 0.747 / 0.892 | 15.3% | 33.4% | 27.9% | 20.7% | 41.2% | 66.2% |
| coreset | 0.834 / 0.796 / 0.905 | 0.867 / 0.835 / 0.925 | 0.713 / 0.742 / 0.867 | 12.0% | 35.2% | 33.7% | 26.1% | 42.6% | 65.3% |
| badge | 0.818 / 0.807 / 0.899 | 0.857 / 0.839 / 0.916 | 0.737 / 0.743 / 0.868 | 14.2% | 29.2% | 24.8% | 22.5% | 36.2% | 66.0% |
