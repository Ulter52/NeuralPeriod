/**
 * In-browser port of NeuralPeriod's frequency tools.
 *
 * - searchFrequency: exact least-squares scan over frequency
 *   (neuralperiod/models/frequency_search.py)
 * - trainHarmonicAdam: the learned-harmonic baseline trained with Adam
 *   (neuralperiod/models/harmonic.py + training/trainer.py)
 *
 * Plain TypeScript with no DOM or React imports so Node can verify it
 * against the Python results (see scripts/verify-demo.mjs).
 */

export interface Signal {
  x: Float64Array;
  y: Float64Array;
}

export interface SinusoidFit {
  frequency: number;
  amplitude: number;
  phase: number;
  bias: number;
  sse: number;
}

export interface HarmonicParams {
  amplitude: number;
  phase: number;
  frequency: number;
  bias: number;
}

export const TRAIN_END = 4 * Math.PI;
export const TEST_END = 12 * Math.PI;

export function linspace(start: number, end: number, count: number): Float64Array {
  const out = new Float64Array(count);
  const step = (end - start) / (count - 1);
  for (let i = 0; i < count; i++) out[i] = start + step * i;
  return out;
}

/** Deterministic PRNG so the demo's noise is reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(random: () => number): number {
  const u = Math.max(random(), 1e-12);
  const v = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Training window [0, 4π] with 256 samples, like the repository benchmark. */
export function makeTrainingSignal(
  trueFrequency: number,
  noise: number,
  seed = 1,
  count = 256,
): Signal {
  const x = linspace(0, TRAIN_END, count);
  const y = new Float64Array(count);
  const random = mulberry32(seed);
  for (let i = 0; i < count; i++) {
    y[i] = Math.sin(trueFrequency * x[i]) + (noise > 0 ? noise * gaussian(random) : 0);
  }
  return { x, y };
}

/** Residual of the best sinusoid + bias at one fixed frequency. */
function residualAt(x: Float64Array, y: Float64Array, w: number): SinusoidFit {
  const n = x.length;
  let sMean = 0;
  let cMean = 0;
  let yMean = 0;
  const s = new Float64Array(n);
  const c = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    s[i] = Math.sin(w * x[i]);
    c[i] = Math.cos(w * x[i]);
    sMean += s[i];
    cMean += c[i];
    yMean += y[i];
  }
  sMean /= n;
  cMean /= n;
  yMean /= n;

  let ss = 0;
  let cc = 0;
  let sc = 0;
  let sy = 0;
  let cy = 0;
  let yy = 0;
  for (let i = 0; i < n; i++) {
    const si = s[i] - sMean;
    const ci = c[i] - cMean;
    const yi = y[i] - yMean;
    ss += si * si;
    cc += ci * ci;
    sc += si * ci;
    sy += si * yi;
    cy += ci * yi;
    yy += yi * yi;
  }

  const ridge = 1e-12;
  ss += ridge;
  cc += ridge;
  const det = ss * cc - sc * sc;
  const aSin = (sy * cc - cy * sc) / det;
  const aCos = (cy * ss - sy * sc) / det;
  const sse = Math.max(yy - (aSin * sy + aCos * cy), 0);

  return {
    frequency: w,
    amplitude: Math.hypot(aSin, aCos),
    phase: Math.atan2(aCos, aSin),
    bias: yMean - aSin * sMean - aCos * cMean,
    sse,
  };
}

export function fitSinusoid(signal: Signal, frequency: number): SinusoidFit {
  return residualAt(signal.x, signal.y, frequency);
}

/** Residual for every frequency in the grid (the "loss landscape"). */
export function frequencyScan(signal: Signal, grid: Float64Array): Float64Array {
  const out = new Float64Array(grid.length);
  for (let i = 0; i < grid.length; i++) {
    out[i] = residualAt(signal.x, signal.y, grid[i]).sse;
  }
  return out;
}

export function defaultFrequencyRange(signal: Signal): [number, number] {
  const span = signal.x[signal.x.length - 1] - signal.x[0];
  const spacing = span / (signal.x.length - 1);
  return [Math.PI / span, Math.PI / spacing];
}

function goldenSection(f: (v: number) => number, left: number, right: number): number {
  const ratio = (Math.sqrt(5) - 1) / 2;
  let c = right - ratio * (right - left);
  let d = left + ratio * (right - left);
  let fc = f(c);
  let fd = f(d);
  while (Math.abs(right - left) > 1e-8) {
    if (fc < fd) {
      right = d;
      d = c;
      fd = fc;
      c = right - ratio * (right - left);
      fc = f(c);
    } else {
      left = c;
      c = d;
      fc = fd;
      d = left + ratio * (right - left);
      fd = f(d);
    }
  }
  return (left + right) / 2;
}

/** Global search: coarse grid scan, then golden-section refinement. */
export function searchFrequency(signal: Signal, numFrequencies = 2000): SinusoidFit {
  const [low, high] = defaultFrequencyRange(signal);
  const grid = linspace(low, high, numFrequencies);
  const sse = frequencyScan(signal, grid);

  let best = 0;
  for (let i = 1; i < sse.length; i++) if (sse[i] < sse[best]) best = i;

  const left = grid[Math.max(best - 1, 0)];
  const right = grid[Math.min(best + 1, grid.length - 1)];
  const refined = goldenSection((v) => residualAt(signal.x, signal.y, v).sse, left, right);

  return residualAt(signal.x, signal.y, refined);
}

export function evaluate(params: HarmonicParams, x: number): number {
  return params.amplitude * Math.sin(params.frequency * x + params.phase) + params.bias;
}

export interface AdamTrace {
  params: HarmonicParams;
  /** Learned frequency every `stride` epochs, including epoch 0. */
  frequencyPath: number[];
  stride: number;
}

/**
 * Adam on y = A sin(wx + phi) + b, MSE loss. Defaults match the repository:
 * A=1, phi=0, b=0, lr=1e-3, 3000 epochs.
 */
export function trainHarmonicAdam(
  signal: Signal,
  initialFrequency: number,
  epochs = 3000,
  learningRate = 1e-3,
  stride = 25,
): AdamTrace {
  const { x, y } = signal;
  const n = x.length;
  const p = [1, 0, initialFrequency, 0]; // A, phi, w, b
  const m = [0, 0, 0, 0];
  const v = [0, 0, 0, 0];
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const path = [initialFrequency];

  for (let t = 1; t <= epochs; t++) {
    const g = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const theta = p[2] * x[i] + p[1];
      const sin = Math.sin(theta);
      const cos = Math.cos(theta);
      const r = 2 * (p[0] * sin + p[3] - y[i]) / n;
      g[0] += r * sin;
      g[1] += r * p[0] * cos;
      g[2] += r * p[0] * cos * x[i];
      g[3] += r;
    }
    for (let k = 0; k < 4; k++) {
      m[k] = beta1 * m[k] + (1 - beta1) * g[k];
      v[k] = beta2 * v[k] + (1 - beta2) * g[k] * g[k];
      const mHat = m[k] / (1 - Math.pow(beta1, t));
      const vHat = v[k] / (1 - Math.pow(beta2, t));
      p[k] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
    }
    if (t % stride === 0) path.push(p[2]);
  }

  return {
    params: { amplitude: p[0], phase: p[1], frequency: p[2], bias: p[3] },
    frequencyPath: path,
    stride,
  };
}

/** Extrapolation NMSE on the clean test window [4π, 12π]. */
export function extrapolationNmse(
  params: HarmonicParams,
  trueFrequency: number,
  count = 512,
): number {
  const x = linspace(TRAIN_END, TEST_END, count);
  let mse = 0;
  let mean = 0;
  const target = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    target[i] = Math.sin(trueFrequency * x[i]);
    mean += target[i];
  }
  mean /= count;
  let variance = 0;
  for (let i = 0; i < count; i++) {
    const e = evaluate(params, x[i]) - target[i];
    mse += e * e;
    variance += (target[i] - mean) ** 2;
  }
  return mse / variance;
}
