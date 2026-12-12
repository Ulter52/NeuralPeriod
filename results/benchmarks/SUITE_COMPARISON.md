# NeuralPeriod Benchmark Suite

Results are reported as mean ± standard deviation across five random seeds.

Training MSE is measured at the end of training on the training interval. A model with high training MSE did not fit the data it was trained on, so its extrapolation error says little about periodic extrapolation.

CONSTANT predicts one learned value for every input. Its extrapolation error is the floor a model must beat to show any periodic extrapolation.

| Model | Dataset | Training MSE | Extrapolation MSE | Extrapolation MAE | Extrapolation RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| CONSTANT | sine | 0.498047 ± 0.000000 | 0.499023 ± 0.000000 | 0.635374 ± 0.000000 | 0.706416 ± 0.000000 |
| CONSTANT | cosine | 0.501938 ± 0.000000 | 0.500977 ± 0.000000 | 0.637331 ± 0.000000 | 0.707797 ± 0.000000 |
| CONSTANT | multi_frequency | 0.622559 ± 0.000000 | 0.623779 ± 0.000000 | 0.635368 ± 0.000000 | 0.789797 ± 0.000000 |
| MLP | sine | 0.000307 ± 0.000562 | 3.922353 ± 0.772716 | 1.774210 ± 0.204814 | 1.970038 ± 0.203228 |
| MLP | cosine | 0.000462 ± 0.000337 | 10.972555 ± 3.364650 | 3.118524 ± 0.525787 | 3.269049 ± 0.534671 |
| MLP | multi_frequency | 0.000190 ± 0.000104 | 6.953097 ± 1.373274 | 2.431882 ± 0.267219 | 2.623583 ± 0.264405 |
| SIREN | sine | 0.000000 ± 0.000000 | 0.557555 ± 0.086704 | 0.651603 ± 0.052155 | 0.744529 ± 0.056845 |
| SIREN | cosine | 0.000000 ± 0.000000 | 0.589362 ± 0.100335 | 0.667744 ± 0.058513 | 0.765048 ± 0.063753 |
| SIREN | multi_frequency | 0.000000 ± 0.000000 | 0.698977 ± 0.102753 | 0.679415 ± 0.055149 | 0.833875 ± 0.060247 |
| SNAKE | sine | 0.000176 ± 0.000347 | 0.710469 ± 0.186933 | 0.686598 ± 0.067100 | 0.835710 ± 0.109810 |
| SNAKE | cosine | 0.009680 ± 0.019327 | 0.626669 ± 0.355360 | 0.633765 ± 0.142341 | 0.766978 ± 0.195997 |
| SNAKE | multi_frequency | 0.026317 ± 0.052277 | 1.608614 ± 1.246711 | 1.008599 ± 0.395357 | 1.196552 ± 0.420568 |
