# NeuralPeriod
Exploring the limits of neural networks in learning and extrapolating periodic patterns through open research and reproducible experiments.
# NeuralPeriod 🧠〰️

**Train on cycles. Predict beyond them.**

NeuralPeriod is an open-source research project exploring how neural networks can learn periodic patterns and extrapolate them beyond the range of their training data.

## 🔍 The Problem

Neural networks are powerful function approximators and can learn complex patterns within their training distribution. However, learning a periodic function does not necessarily mean that a model will continue that pattern correctly outside the region it has seen.

For example, a neural network may be trained on:

```text
y = sin(x)

Training:      0 ≤ x ≤ 4π
Extrapolation: 4π < x ≤ 12π
```

Even if the model achieves very low error within the training interval, its predictions may deteriorate significantly when extrapolating beyond it.

The central question behind NeuralPeriod is:

> **How can neural networks learn periodic structure and reliably extrapolate it beyond their training distribution?**

## 🎯 Project Goal

NeuralPeriod aims to provide an open environment for experimenting with and comparing different approaches to periodic extrapolation.

Possible research directions include:

- Different neural network architectures
- Periodic activation functions
- Fourier feature representations
- SIREN-style networks
- Frequency-aware models
- Spectral loss functions
- Automatic period detection
- Multi-frequency signals
- Noisy periodic data
- Alternative optimization and training strategies

The goal is not to claim that the periodic extrapolation problem has been solved, but to make it easier to **experiment, reproduce results, compare approaches, and collaborate on new ideas**.

## 🧪 Initial Experiment

The first milestone is intentionally simple:

1. Generate a periodic function such as `sin(x)`.
2. Train a basic neural network on a limited interval.
3. Evaluate it far beyond the training interval.
4. Visualize where and how extrapolation fails.
5. Establish this as a baseline for future approaches.

From there, different models and techniques can be compared against the same baseline.

## 📊 Baseline Results

The first NeuralPeriod baseline uses a standard multilayer perceptron (MLP) trained on a sine wave.

The model is trained only on:

```text
0 ≤ x ≤ 4π
```

and evaluated on the unseen extrapolation interval:

```text
4π < x ≤ 12π
```

### Baseline Configuration

| Setting | Value |
| --- | --- |
| Model | Multilayer Perceptron (MLP) |
| Hidden Layers | 3 |
| Hidden Dimension | 128 |
| Activation | Tanh |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Training Epochs | 3000 |
| Random Seed | 42 |
| Training Samples | 256 |
| Extrapolation Samples | 512 |

### Results

| Metric | Training | Extrapolation |
| --- | ---: | ---: |
| MSE | 0.000036 | 4.019502 |
| MAE | 0.004393 | 1.811003 |
| RMSE | — | 2.004870 |

The baseline MLP achieves very low error within the training interval but performs substantially worse on the unseen extrapolation interval.

This demonstrates the central challenge explored by NeuralPeriod:

> **Accurately fitting a periodic function within the training range does not necessarily mean that a neural network has learned to extrapolate the underlying periodic structure.**

### Visualization

![Baseline MLP periodic extrapolation](results/baseline_mlp.png)

The visualization compares the true periodic function with the model's predictions. The training boundary separates the region observed during training from the unseen extrapolation region.

These measurements establish the initial NeuralPeriod baseline. Future architectures and techniques can be evaluated against the same experimental setup to determine whether they improve periodic extrapolation.

## 🔬 Model Comparison

## 🔬 Benchmark Suite Results

NeuralPeriod evaluates whether a model can both fit an observed periodic signal and continue that structure beyond the training interval.

All neural models are evaluated across five random seeds. Results are reported as mean ± standard deviation.

A learned **CONSTANT** predictor is included as a reference baseline. For extrapolation, a model must outperform this trivial reference before lower error can be interpreted as evidence of useful periodic extrapolation.

| Model | Dataset | Training MSE | Extrapolation MSE | Extrapolation NMSE | Extrapolation R² |
| --- | --- | ---: | ---: | ---: | ---: |
| CONSTANT | Sine | 0.498047 ± 0.000000 | **0.499023 ± 0.000000** | **1.000000 ± 0.000000** | **0.000000 ± 0.000000** |
| CONSTANT | Cosine | 0.501938 ± 0.000000 | **0.500977 ± 0.000000** | **1.000008 ± 0.000000** | **-0.000008 ± 0.000000** |
| CONSTANT | Multi-frequency | 0.622559 ± 0.000000 | **0.623779 ± 0.000000** | **1.000000 ± 0.000000** | **0.000000 ± 0.000000** |
| MLP | Sine | 0.000051 ± 0.000054 | 4.098638 ± 0.870858 | 8.213317 ± 1.745125 | -7.213317 ± 1.745125 |
| MLP | Cosine | 0.005012 ± 0.005581 | 10.995535 ± 4.085468 | 21.948370 ± 8.155070 | -20.948370 ± 8.155070 |
| MLP | Multi-frequency | 0.000239 ± 0.000105 | 7.373196 ± 1.438033 | 11.820202 ± 2.305356 | -10.820202 ± 2.305356 |
| SIREN | Sine | ~0 | 0.563447 ± 0.094267 | 1.129099 ± 0.188902 | -0.129099 ± 0.188902 |
| SIREN | Cosine | ~0 | 0.605555 ± 0.106359 | 1.208759 ± 0.212306 | -0.208759 ± 0.212306 |
| SIREN | Multi-frequency | ~0 | 0.703604 ± 0.088159 | 1.127969 ± 0.141331 | -0.127969 ± 0.141331 |
| Snake | Sine | 0.000030 ± 0.000054 | 0.667587 ± 0.142444 | 1.337787 ± 0.285446 | -0.337787 ± 0.285446 |
| Snake | Cosine | 0.004520 ± 0.009039 | 0.639610 ± 0.328756 | 1.276737 ± 0.656235 | -0.276737 ± 0.656235 |
| Snake | Multi-frequency | 0.000022 ± 0.000030 | 0.860494 ± 0.166635 | 1.379485 ± 0.267138 | -0.379485 ± 0.267138 |

### Current finding

The neural models can fit the observed periodic signals extremely accurately, but none of the tested architectures beats the constant reference baseline on average over the extrapolation interval.

SIREN is particularly informative: with a stable learning rate it achieves essentially zero training error, yet its extrapolation NMSE remains above 1 and its R² remains below 0 across all three datasets.

This demonstrates an important distinction between **interpolation and extrapolation**: accurately fitting samples from a periodic function does not necessarily mean that a neural network has learned the periodic rule required to continue that function outside the observed interval.

Snake substantially improves over the standard Tanh MLP in raw extrapolation error, but under the current configuration it also does not outperform the constant reference baseline on average.

These results are limited to the current synthetic datasets, training intervals, architectures, and optimization settings. They should not be interpreted as a general impossibility result for neural-network periodic extrapolation.

Full per-seed and aggregate benchmark results are available in `results/benchmarks/`.


## 🎯 Frequency Recovery Experiments

The benchmark results show that MLP, SIREN, and Snake can fit the observed periodic signals while still failing to beat the constant reference baseline during extrapolation.

This raises a more specific question:

> Can periodic extrapolation succeed when the model explicitly represents the underlying frequency?

### Harmonic Baseline

NeuralPeriod includes an explicit harmonic model of the form:

`y = A sin(ωx + φ) + b`

where:

- `A` is amplitude
- `ω` is frequency
- `φ` is phase
- `b` is bias

Two variants are evaluated:

- **Oracle harmonic:** the true frequency is supplied to the model.
- **Learned harmonic:** frequency is trainable and must be recovered from the observed data.

### Sine Frequency Recovery

For the sine benchmark, the true frequency is `ω = 1`.

Starting the learned harmonic model from `ω = 0.8` produced:

| Metric | Result |
| --- | ---: |
| Initial frequency | 0.800000 |
| Learned frequency | 0.999960 |
| Training MSE | ~1e-8 |
| Extrapolation MSE | ~2.8e-7 |
| Extrapolation NMSE | ~5.6e-7 |
| Extrapolation R² | ~0.999999 |

The oracle harmonic model, which is given the correct frequency directly, achieves effectively perfect extrapolation.

This demonstrates that explicitly representing frequency can enable periodic extrapolation on the sine benchmark.

### Sensitivity to Frequency Initialization

Frequency recovery is not guaranteed from every initialization.

A dense sweep around the true sine frequency produced the following behavior:

| Initial frequency range | Outcome |
| --- | --- |
| `0.50 – 0.65` | Frequency recovery failed |
| `0.70 – 1.35` | Frequency recovered successfully |
| `1.40 – 1.50` | Frequency recovery failed |

For example:

| Initial ω | Learned ω | Extrapolation NMSE | R² | Recovered |
| ---: | ---: | ---: | ---: | :---: |
| 0.65 | 0.139849 | 1.997204 | -0.997204 | ❌ |
| 0.70 | 0.999741 | 0.000023 | 0.999977 | ✅ |
| 0.80 | 0.999960 | 0.000001 | 0.999999 | ✅ |
| 1.00 | 1.000000 | 0.000000 | 1.000000 | ✅ |
| 1.20 | 1.000036 | 0.000000 | 1.000000 | ✅ |
| 1.35 | 1.000062 | 0.000001 | 0.999999 | ✅ |
| 1.40 | 1.687728 | 1.044614 | -0.044614 | ❌ |

Under the current optimization settings, the observed recovery basin is therefore approximately `0.70 ≤ ω₀ ≤ 1.35`.

This boundary is an empirical result of the current experiment, not a general theoretical guarantee.

### Current Interpretation

These experiments suggest an important distinction:

**Representing periodic structure explicitly can make extrapolation possible, but optimization must still identify the correct frequency.**

The generic neural architectures tested so far can fit the observed samples without discovering a representation that continues the periodic signal. The harmonic model can extrapolate almost perfectly when it recovers the underlying frequency, but its success is sensitive to initialization.

Future experiments will investigate whether alternative parameterizations, optimization strategies, multiple-frequency models, and frequency-estimation methods can make frequency recovery more robust.

## 🤝 Contributing

NeuralPeriod is open to contributors interested in machine learning, neural networks, time-series modelling, signal processing, or experimental research.

You can contribute by:

- Implementing new models
- Adding activation functions
- Creating periodic datasets
- Improving evaluation metrics
- Reproducing research approaches
- Running and documenting experiments
- Adding visualizations
- Writing tests
- Improving documentation
- Proposing new research ideas

Both **positive and negative experimental results are valuable**. An approach that fails can still help others understand the problem better.

If you have an idea, open an **Issue** to discuss it or submit a **Pull Request** with your experiment.

## 🗺️ Roadmap

- [ ] Build a simple periodic dataset generator
- [ ] Implement a basic MLP baseline
- [ ] Visualize interpolation vs extrapolation
- [ ] Add standardized evaluation metrics
- [ ] Implement periodic activation baselines
- [ ] Experiment with Fourier features
- [ ] Add SIREN experiments
- [ ] Add multi-frequency datasets
- [ ] Create reproducible benchmark experiments
- [ ] Compare community-submitted approaches

## 🛠️ Technology

The initial implementation will use:

- Python
- PyTorch
- NumPy
- Matplotlib

Additional tools and approaches are welcome as the project evolves.

## 📜 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## ⭐ Get Involved

NeuralPeriod is at an early stage, which means this is a great time to contribute.

If you're interested in the problem:

- ⭐ Star the repository
- 🍴 Fork the project
- 💡 Open an issue with an idea
- 🧪 Run an experiment
- 🔧 Submit a pull request

---

**NeuralPeriod — Train on cycles. Predict beyond them.**
