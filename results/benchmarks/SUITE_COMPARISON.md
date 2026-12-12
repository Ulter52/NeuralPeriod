# NeuralPeriod Benchmark Suite

Results are reported as mean ± standard deviation across five random seeds.

Training MSE is measured at the end of training on the training interval. A model with high training MSE did not fit the data it was trained on, so its extrapolation error says little about periodic extrapolation.

CONSTANT predicts one learned value for every input. Its extrapolation error is the floor a model must beat to show any periodic extrapolation.

| Model | Dataset | Training MSE | Extrapolation MSE | Extrapolation MAE | Extrapolation RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| CONSTANT | sine | 0.498047 ± 0.000000 | 0.499023 ± 0.000000 | 0.635374 ± 0.000000 | 0.706416 ± 0.000000 |
| CONSTANT | cosine | 0.501938 ± 0.000000 | 0.500977 ± 0.000000 | 0.637331 ± 0.000000 | 0.707797 ± 0.000000 |
| CONSTANT | multi_frequency | 0.622559 ± 0.000000 | 0.623779 ± 0.000000 | 0.635368 ± 0.000000 | 0.789797 ± 0.000000 |
| MLP | sine | 0.000051 ± 0.000054 | 4.098638 ± 0.870858 | 1.815512 ± 0.229716 | 2.011635 ± 0.227951 |
| MLP | cosine | 0.005012 ± 0.005581 | 10.995535 ± 4.085468 | 3.097786 ± 0.635936 | 3.252631 ± 0.644925 |
| MLP | multi_frequency | 0.000239 ± 0.000105 | 7.373196 ± 1.438033 | 2.509688 ± 0.280049 | 2.701191 ± 0.277066 |
| SIREN | sine | 0.498598 ± 0.005694 | 0.502372 ± 0.003616 | 0.636399 ± 0.002570 | 0.708777 ± 0.002553 |
| SIREN | cosine | 0.503292 ± 0.005564 | 0.504542 ± 0.004483 | 0.639031 ± 0.002898 | 0.710304 ± 0.003149 |
| SIREN | multi_frequency | 0.622797 ± 0.003190 | 0.627089 ± 0.001661 | 0.642516 ± 0.001667 | 0.791889 ± 0.001049 |
| SNAKE | sine | 0.000176 ± 0.000347 | 0.710469 ± 0.186933 | 0.686598 ± 0.067100 | 0.835710 ± 0.109810 |
| SNAKE | cosine | 0.009680 ± 0.019327 | 0.626669 ± 0.355360 | 0.633765 ± 0.142341 | 0.766978 ± 0.195997 |
| SNAKE | multi_frequency | 0.026317 ± 0.052277 | 1.608614 ± 1.246711 | 1.008599 ± 0.395357 | 1.196552 ± 0.420568 |
