# NeuralPeriod Benchmark Suite

Results are reported as mean ± standard deviation across five random seeds.

Training MSE measures whether a model successfully fits the observed training interval.

Extrapolation NMSE compares prediction error with the variance of the unseen target signal. Values around 1 indicate performance near the trivial mean-predictor baseline, while values below 1 indicate improvement over that reference.

Extrapolation R² provides the same comparison from another perspective: R² = 0 corresponds to mean-predictor-level performance, while negative values indicate performance worse than that trivial reference.

The CONSTANT model predicts one learned value for every input and provides an explicit reference baseline.

| Model | Dataset | Training MSE | Extrapolation MSE | Extrapolation NMSE | Extrapolation R² | Extrapolation MAE | Extrapolation RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CONSTANT | sine | 0.498047 ± 0.000000 | 0.499023 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.635374 ± 0.000000 | 0.706416 ± 0.000000 |
| CONSTANT | cosine | 0.501938 ± 0.000000 | 0.500977 ± 0.000000 | 1.000008 ± 0.000000 | -0.000008 ± 0.000000 | 0.637331 ± 0.000000 | 0.707797 ± 0.000000 |
| CONSTANT | multi_frequency | 0.622559 ± 0.000000 | 0.623779 ± 0.000000 | 1.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.635368 ± 0.000000 | 0.789797 ± 0.000000 |
| MLP | sine | 0.000051 ± 0.000054 | 4.098638 ± 0.870858 | 8.213317 ± 1.745125 | -7.213317 ± 1.745125 | 1.815512 ± 0.229716 | 2.011635 ± 0.227951 |
| MLP | cosine | 0.005012 ± 0.005581 | 10.995535 ± 4.085468 | 21.948370 ± 8.155070 | -20.948370 ± 8.155070 | 3.097786 ± 0.635936 | 3.252631 ± 0.644925 |
| MLP | multi_frequency | 0.000239 ± 0.000105 | 7.373196 ± 1.438033 | 11.820202 ± 2.305356 | -10.820202 ± 2.305356 | 2.509688 ± 0.280049 | 2.701191 ± 0.277066 |
| SIREN | sine | 0.000000 ± 0.000000 | 0.563447 ± 0.094267 | 1.129099 ± 0.188902 | -0.129099 ± 0.188902 | 0.652625 ± 0.057093 | 0.748119 ± 0.061362 |
| SIREN | cosine | 0.000000 ± 0.000000 | 0.605555 ± 0.106359 | 1.208759 ± 0.212306 | -0.208759 ± 0.212306 | 0.673375 ± 0.062132 | 0.775314 ± 0.066657 |
| SIREN | multi_frequency | 0.000000 ± 0.000000 | 0.703604 ± 0.088159 | 1.127969 ± 0.141331 | -0.127969 ± 0.141331 | 0.682379 ± 0.048772 | 0.837196 ± 0.052029 |
| SNAKE | sine | 0.000030 ± 0.000054 | 0.667587 ± 0.142444 | 1.337787 ± 0.285446 | -0.337787 ± 0.285446 | 0.668890 ± 0.056952 | 0.812508 ± 0.086130 |
| SNAKE | cosine | 0.004520 ± 0.009039 | 0.639610 ± 0.328756 | 1.276737 ± 0.656235 | -0.276737 ± 0.656235 | 0.653562 ± 0.146982 | 0.778336 ± 0.183859 |
| SNAKE | multi_frequency | 0.000022 ± 0.000030 | 0.860494 ± 0.166635 | 1.379485 ± 0.267138 | -0.379485 ± 0.267138 | 0.748999 ± 0.082105 | 0.922811 ± 0.094410 |
