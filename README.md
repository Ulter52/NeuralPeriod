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
See the [benchmark guide](docs/benchmark-guide.md) to reproduce them or add a model.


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

The dataset generator's `phase` parameter shifts the input to the function.
For a shift `s`, both training and test targets use `f(x + s)` at the original
sample coordinates. For `f(x) = sin(ωx)`, this gives `sin(ωx + ωs)`, so the
angular phase in the model above is `φ = ωs`. For example, with `ω = 2` and
`phase=np.pi / 4`, the angular shift is `π/2` and the target at `x = 0` is 1.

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

### Robustness to Noisy Observations

Frequency recovery was also evaluated after adding Gaussian noise to the
training targets while keeping the extrapolation targets clean.

Five independent noise realizations were evaluated for each initialization.

| Training noise σ | Recovery for ω₀ = 0.70–1.30 |
| ---: | ---: |
| 0.00 | 100% |
| 0.05 | 100% |
| 0.10 | 100% |
| 0.20 | 100% |
| 0.40 | 80% |

Under the current experimental setup, the empirical recovery basin is
remarkably stable under moderate observational noise. Initializations from
`0.70` through `1.30` recover the true frequency in every tested run up to
`σ = 0.20`.

At `σ = 0.40`, recovery becomes stochastic: four of five noise realizations
recover successfully for each tested initialization inside this region.

Initializations outside the basin remain unsuccessful. Low-frequency starts
near `0.50–0.60` converge toward frequencies around `0.13`, while starts near
`1.40–1.50` converge toward frequencies around `1.69`.

These results suggest that observational noise initially increases estimation
error without immediately destroying the attraction basin around the true
frequency. At sufficiently high noise, recovery reliability begins to degrade.

![Frequency recovery trajectories](results/frequency_recovery/frequency_trajectories.png)

![Frequency recovery basin](results/frequency_recovery/frequency_recovery_basin.png)

![Noisy frequency recovery heatmap](results/frequency_recovery/noisy_recovery_heatmap.png)

![Frequency recovery under noise](results/frequency_recovery/frequency_noise_robustness.png)

The full noisy-recovery measurements are available in
`results/frequency_recovery/noisy_frequency_recovery.csv`.

These boundaries and robustness measurements are empirical results for the
current sine dataset, optimizer, training interval, model parameterization,
and recovery tolerance. They should not be interpreted as theoretical
guarantees.

### Global Frequency Search

Gradient descent can only recover the frequency from a good starting point, so
NeuralPeriod also includes a search that does not need one.

For a fixed frequency `ω`, the model `A sin(ωx + φ) + b` is linear in
`sin(ωx)`, `cos(ωx)` and a constant. Amplitude, phase and bias can therefore be
solved exactly by least squares. `search_frequency` scans `ω` over a grid, keeps
the frequency with the smallest residual, and refines it with a golden-section
search. `make_searched_harmonic` then builds a `HarmonicModel` at that optimum.
An FFT-based estimator (`estimate_frequency_fft`) is included as a baseline.

```python
from neuralperiod.models.frequency_search import make_searched_harmonic

model = make_searched_harmonic(dataset.x_train, dataset.y_train)  # no initial guess
predictions = model(dataset.x_test)
```

Recovery means `|learned ω − true ω| < 0.05`, counted over 5 noise seeds. NMSE is
the median extrapolation NMSE.

| True ω | Noise σ | Gradient, ω₀ = 0.8 | Gradient, ω₀ = 0.55 | FFT estimate | Global search |
| ---: | ---: | :---: | :---: | :---: | :---: |
| 1.0 | 0.0 | 5/5 | 0/5 | 5/5 | **5/5** |
| 1.0 | 0.2 | 5/5 | 0/5 | 5/5 | **5/5** |
| 1.0 | 0.4 | 5/5 | 0/5 | 5/5 | **5/5** |
| 2.7 | 0.0 | 0/5 | 0/5 | 5/5 | **5/5** |
| 2.7 | 0.2 | 0/5 | 0/5 | 5/5 | **5/5** |
| 2.7 | 0.4 | 0/5 | 0/5 | 5/5 | **5/5** |

| True ω | Noise σ | Gradient, ω₀ = 0.8 | FFT estimate | Global search |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.0 | 5.6e-07 | 6.2e-03 | **7.0e-16** |
| 1.0 | 0.4 | 3.7e-02 | 1.1e-02 | 3.8e-02 |
| 2.7 | 0.0 | 1.1e+00 | 2.8e-02 | **5.9e-16** |
| 2.7 | 0.4 | 1.0e+00 | 3.0e-02 | 4.7e-03 |

- The search needs no initial frequency. It recovered both tested frequencies in
  every run, including `ω = 2.7`, where the gradient-based model failed from both
  starting points.
- On clean data the search extrapolates almost exactly. The FFT estimate
  recovers the frequency but is limited by the resolution of the training
  window, and that small error grows over the long extrapolation interval.
- Under noise, the search and a successful gradient run reach similar error.
  That is the noise floor, not a limit of the method.

Reproduce with:

```sh
python -m experiments.compare_frequency_initializers
```

These results cover a single sinusoid, true frequencies `1.0` and `2.7` in the
experiment, and the current training window. Multi-frequency signals are not
handled yet.

### Multi-Frequency Search

The global search finds one sinusoid. `search_frequencies` extends it to
`y = b + Σ Aₖ sin(ωₖx + φₖ)` with a greedy procedure:

1. Scan the residual for the best single frequency.
2. Polish every frequency in turn while re-fitting all amplitudes, phases and
   the bias exactly by least squares.
3. Repeat for the next component.

If `min_variance_gain` is set, a new component is kept only when it explains at
least that fraction of the signal variance, so the number of components can be
chosen automatically instead of being given.

```python
from neuralperiod.models.multi_frequency_search import make_searched_multi_harmonic

model = make_searched_multi_harmonic(
    dataset.x_train,
    dataset.y_train,
    num_components=5,
    min_variance_gain=0.01,   # stop when a component explains < 1% of variance
)
```

Median extrapolation NMSE over 5 noise seeds (`1.0` is the constant predictor).
"Auto K correct" counts runs where automatic selection chose the true number of
components.

| Signal | Noise σ | Single sinusoid | True K given | Auto K | Auto K correct |
| --- | ---: | ---: | ---: | ---: | :---: |
| `sin x + 0.5 sin 2x` | 0.0 | 8.19e-01 | **4.81e-07** | **4.81e-07** | 5/5 |
| `sin x + 0.5 sin 2x` | 0.2 | 9.15e-01 | 1.49e-02 | 1.49e-02 | 5/5 |
| `sin x + 0.5 sin 2x` | 0.4 | 1.01e+00 | 5.64e-02 | 5.64e-02 | 4/5 |
| `sin x + 0.7 sin √5 x` | 0.0 | 3.41e-01 | **1.21e-12** | **1.21e-12** | 5/5 |
| `sin x + 0.7 sin √5 x` | 0.2 | 3.36e-01 | 9.67e-03 | 9.67e-03 | 5/5 |
| `sin x + 0.7 sin √5 x` | 0.4 | 3.42e-01 | 3.81e-02 | 4.17e-02 | 4/5 |
| Three sinusoids (0.6, 1.7, 3.1) | 0.0 | 3.85e-01 | **6.79e-07** | **6.79e-07** | 5/5 |
| Three sinusoids (0.6, 1.7, 3.1) | 0.2 | 3.87e-01 | 2.02e-02 | 2.02e-02 | 5/5 |
| Three sinusoids (0.6, 1.7, 3.1) | 0.4 | 3.96e-01 | 8.19e-02 | 8.19e-02 | 4/5 |

- The second signal has frequencies `1` and `√5` that are not integer multiples
  of each other, so it is not periodic with a common period. It is still
  recovered, and the clean extrapolation error is about `1e-12`.
- With noise, the error rises to the noise floor and automatic selection is
  occasionally wrong at `σ = 0.4`.
- For comparison, the benchmark above reports extrapolation NMSE on the
  noiseless multi-frequency dataset of `11.82` for the MLP, `1.13` for SIREN and
  `1.38` for Snake. Those models are not given a sinusoidal form, so this is a
  comparison of what each approach can extrapolate, not of equal assumptions.

Reproduce with:

```sh
python -m experiments.compare_multi_frequency_search
```

These results are for sums of sinusoids on synthetic
signals, with training window `0` to `4π`. Real-world signals, non-sinusoidal
waveforms and frequencies closer than the window resolution are not evaluated.

### Current Interpretation

These experiments suggest an important distinction:

**Representing periodic structure explicitly can make extrapolation possible, but optimization must still identify the correct frequency.**

The generic neural architectures tested so far can fit the observed samples without discovering a representation that continues the periodic signal. The harmonic model can extrapolate almost perfectly when it recovers the underlying frequency, but its success is sensitive to initialization.

The global frequency search removes the dependence on initialization for a single sinusoid, and the greedy multi-frequency search extends this to several sinusoids. Future experiments will investigate real-world signals, non-sinusoidal waveforms, and how the recovery basin depends on the observation window.

## 🤝 Contributing

NeuralPeriod is open to contributors interested in machine learning, neural networks, time-series modelling, signal processing, scientific computing, visualization, testing, and experimental research.

Contributions of all experience levels are welcome.

### Ways to Contribute

You can contribute by:

- Implementing new models and baselines
- Adding periodic activation functions
- Creating new periodic datasets
- Adding evaluation metrics
- Improving benchmark infrastructure
- Running reproducible experiments
- Adding visualizations
- Writing and improving tests
- Improving documentation
- Fixing bugs
- Reproducing research approaches
- Investigating failed approaches
- Proposing new research directions

Both positive and negative experimental results are valuable when they are clearly documented and reproducible.

### Looking for a Place to Start?

Check the repository's open issues for:

- `good first issue` — smaller, well-scoped tasks suitable for new contributors
- `help wanted` — contributions where community help is especially welcome
- `experiment` — reproducible experimental work
- `research` — larger ideas that may require discussion before implementation

If you want to work on an issue, leave a comment describing your intended approach before starting. This helps avoid duplicate work.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a pull request. It contains development setup instructions, testing requirements, experiment guidelines, and the contribution workflow.

## 🗺️ Roadmap

### Completed

- [x] Build a periodic dataset generator
- [x] Implement a basic MLP baseline
- [x] Visualize interpolation vs extrapolation
- [x] Add standardized evaluation metrics
- [x] Implement periodic activation baseline
- [x] Add SIREN experiments
- [x] Create reproducible benchmark experiments
- [x] Add multi-seed benchmark evaluation
- [x] Add learnable harmonic frequency baseline
- [x] Analyze learned frequency recovery
- [x] Run frequency initialization sweeps
- [x] Map the empirical frequency recovery basin
- [x] Add noisy periodic training data
- [x] Measure frequency recovery under observational noise
- [x] Visualize frequency recovery trajectories and robustness
- [x] Add global frequency search and an FFT frequency-estimation baseline
- [x] Extend frequency search to multiple frequencies

### Open for Contributions

- [ ] Add a Fourier feature baseline
- [ ] Add multi-frequency periodic datasets
- [ ] Explore alternative frequency parameterizations
- [ ] Investigate optimization strategies for frequency recovery
- [ ] Add additional periodic activation functions
- [ ] Improve benchmark visualizations
- [ ] Add additional extrapolation metrics
- [ ] Add more benchmark datasets
- [ ] Improve experiment configuration and reproducibility
- [ ] Compare community-submitted approaches

## 🛠️ Technology

NeuralPeriod currently uses:

- Python
- PyTorch
- NumPy
- Matplotlib
- pytest

Additional tools and approaches are welcome when they provide a clear benefit to the project.

## 🌱 Contributor Workflow

A typical contribution looks like:

1. Find an open issue or propose a new idea.
2. Comment on the issue before starting substantial work.
3. Fork the repository.
4. Create a focused branch for your contribution.
5. Implement the change.
6. Add or update tests when appropriate.
7. Run the full test suite.
8. Document experimental results when applicable.
9. Open a pull request describing what changed and why.
10. Respond to review feedback and update the PR if necessary.

Please keep pull requests focused on one contribution whenever possible.

## 🔬 Research Contributions

Research-oriented contributions are especially welcome.

Potential directions include:

- Fourier feature representations
- Alternative periodic activation functions
- Multi-frequency signal learning
- Noisy periodic signals
- Frequency initialization strategies
- Frequency-estimation methods
- Alternative frequency parameterizations
- Optimization strategies for frequency recovery
- Spectral or frequency-aware losses
- Periodic extrapolation metrics
- Additional neural representations
- Robustness experiments
- Ablation studies

If an idea requires a substantial architectural or experimental change, please open an issue first so the approach can be discussed.

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## ⭐ Get Involved

NeuralPeriod is actively evolving, and contributions are welcome.

If you're interested in periodic learning and neural extrapolation:

- ⭐ Star the repository if you find the project useful
- 🐛 Report bugs or reproducibility problems
- 💡 Open an issue with an experiment or research idea
- 🧪 Reproduce an existing experiment
- 🛠️ Pick up an open contribution task
- 🔀 Submit a pull request
- 💬 Participate in technical discussions

Repository:

https://github.com/Ultra1985/NeuralPeriod

