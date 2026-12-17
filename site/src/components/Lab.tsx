import { useDeferredValue, useEffect, useId, useMemo, useState } from "react";
import { animate, useReducedMotion } from "motion/react";
import { Check, Play, X } from "lucide-react";
import { Section, Reveal } from "./Section.tsx";
import { WavePlot } from "./WavePlot.tsx";
import {
  TEST_END,
  TRAIN_END,
  evaluate,
  extrapolationNmse,
  fitSinusoid,
  frequencyScan,
  linspace,
  makeTrainingSignal,
  searchFrequency,
  trainHarmonicAdam,
} from "../lib/search.ts";
import { formatFrequency, formatNmse } from "../lib/format.ts";

interface Preset {
  id: string;
  label: string;
  trueW: number;
  initW: number;
  noise: number;
}

const PRESETS: Preset[] = [
  { id: "outside", label: "Start outside the basin", trueW: 1, initW: 0.55, noise: 0 },
  { id: "inside", label: "Start inside the basin", trueW: 1, initW: 0.8, noise: 0 },
  { id: "other", label: "A different true frequency", trueW: 2.7, initW: 0.8, noise: 0 },
  { id: "noisy", label: "Heavy noise", trueW: 1, initW: 0.8, noise: 0.4 },
];

const TOLERANCE = 0.05;
const XS = linspace(0, TEST_END, 360);

// Landscape plot geometry
const LW = 960;
const LH = 230;
const LM = { left: 44, right: 24, top: 18, bottom: 34 };
const W_MAX = 6;

export function Lab() {
  const [trueW, setTrueW] = useState(1);
  const [initW, setInitW] = useState(0.55);
  const [noise, setNoise] = useState(0);
  const [preset, setPreset] = useState<string | null>("outside");
  const [replay, setReplay] = useState(0);
  const [progress, setProgress] = useState(1);
  const reduce = useReducedMotion();

  const params = useDeferredValue({ trueW, initW, noise });

  const data = useMemo(() => {
    const signal = makeTrainingSignal(params.trueW, params.noise, 1);
    const search = searchFrequency(signal);
    const gradient = trainHarmonicAdam(signal, params.initW);

    let mean = 0;
    for (let i = 0; i < signal.y.length; i++) mean += signal.y[i];
    mean /= signal.y.length;
    let total = 0;
    for (let i = 0; i < signal.y.length; i++) total += (signal.y[i] - mean) ** 2;

    const grid = linspace(0.1, W_MAX, 520);
    const sse = frequencyScan(signal, grid);
    const landscape = Array.from(sse, (v) => Math.min(v / total, 1.05));
    const trail = gradient.frequencyPath.map((w) => ({
      w,
      y: Math.min(fitSinusoid(signal, Math.max(w, 0.05)).sse / total, 1.05),
    }));

    const searchPoint = {
      w: search.frequency,
      y: Math.min(fitSinusoid(signal, search.frequency).sse / total, 1.05),
    };

    const truth = Array.from(XS, (x) => Math.sin(params.trueW * x));
    const gradY = Array.from(XS, (x) => evaluate(gradient.params, x));
    const searchY = Array.from(XS, (x) => evaluate(search, x));
    const dots = Array.from(signal.x, (x, i) => ({ x, y: signal.y[i] })).filter((_, i) => i % 3 === 0);

    return {
      grid,
      landscape,
      trail,
      searchPoint,
      truth,
      gradY,
      searchY,
      dots,
      gradW: gradient.params.frequency,
      searchW: search.frequency,
      gradNmse: extrapolationNmse(gradient.params, params.trueW),
      searchNmse: extrapolationNmse(search, params.trueW),
    };
  }, [params.trueW, params.initW, params.noise]);

  // Animate the optimizer rolling along the loss landscape.
  useEffect(() => {
    if (reduce) {
      setProgress(1);
      return;
    }
    setProgress(0);
    const controls = animate(0, 1, {
      duration: 2.4,
      ease: [0.45, 0, 0.2, 1],
      onUpdate: setProgress,
    });
    return () => controls.stop();
  }, [data, replay, reduce]);

  const gradOk = Math.abs(data.gradW - params.trueW) < TOLERANCE;
  const searchOk = Math.abs(data.searchW - params.trueW) < TOLERANCE;

  const applyPreset = (p: Preset) => {
    setTrueW(p.trueW);
    setInitW(p.initW);
    setNoise(p.noise);
    setPreset(p.id);
  };
  // Landscape scales
  const lx = (w: number) => LM.left + (Math.min(Math.max(w, 0), W_MAX) / W_MAX) * (LW - LM.left - LM.right);
  const ly = (v: number) => LM.top + (1 - Math.min(v, 1.05) / 1.05) * (LH - LM.top - LM.bottom);
  const landscapePath = data.grid.reduce(
    (d, w, i) => `${d}${i === 0 ? "M" : "L"}${lx(w).toFixed(1)} ${ly(data.landscape[i]).toFixed(1)}`,
    "",
  );
  const last = data.trail.length - 1;
  const pos = progress * last;
  const whole = Math.floor(pos);
  const frac = pos - whole;
  const visible = data.trail.slice(0, whole + 1);
  const next = data.trail[Math.min(whole + 1, last)];
  const head = {
    w: data.trail[whole].w + (next.w - data.trail[whole].w) * frac,
    y: data.trail[whole].y + (next.y - data.trail[whole].y) * frac,
  };
  const trailPath = [...visible, head].map((p, i) => `${i === 0 ? "M" : "L"}${lx(p.w).toFixed(1)} ${ly(p.y).toFixed(1)}`).join("");
  const startPoint = data.trail[0];

  return (
    <Section
      id="lab"
      eyebrow="04 · Interactive lab"
      title="Break it yourself."
      lede="This runs the same algorithms as the Python code, live in your browser. Pick a starting frequency for gradient descent and watch it roll into whichever valley is nearest, while the global search scans all of them at once."
    >
      <Reveal>
        <div className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
          <div role="group" aria-label="Scenarios" className="mb-6 flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={preset === p.id}
                onClick={() => applyPreset(p)}
                className={`min-h-11 rounded-lg border px-4 text-sm font-medium transition-colors duration-200 ${
                  preset === p.id ? "border-cyan bg-cyan text-bg" : "border-line bg-raised text-soft hover:border-muted"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid gap-5 sm:grid-cols-3">
            <Slider
              label="True frequency ω"
              value={trueW}
              min={0.3}
              max={5}
              step={0.05}
              set={(v) => {
                setTrueW(v);
                setPreset(null);
              }}
            />
            <Slider
              label="Gradient descent starts at ω₀"
              value={initW}
              min={0.2}
              max={5}
              step={0.05}
              set={(v) => {
                setInitW(v);
                setPreset(null);
              }}
            />
            <Slider
              label="Training noise σ"
              value={noise}
              min={0}
              max={0.5}
              step={0.05}
              set={(v) => {
                setNoise(v);
                setPreset(null);
              }}
            />
          </div>

          <div className="mt-6">
            <WavePlot
              xs={XS}
              trainEnd={TRAIN_END}
              yRange={[-2, 2]}
              dots={data.dots}
              replayKey={`${params.trueW}-${params.initW}-${params.noise}-${replay}`}
              ariaLabel={`Predictions beyond the training range for a sine of frequency ${params.trueW}. Gradient descent learned frequency ${formatFrequency(data.gradW)} and ${gradOk ? "continues the wave" : "does not continue the wave"}. Global search found ${formatFrequency(data.searchW)} and ${searchOk ? "continues the wave" : "does not continue the wave"}.`}
              series={[
                { id: "truth", y: data.truth, color: "#e2e8f0", width: 2, dash: "2 6", label: "truth" },
                { id: "grad", y: data.gradY, color: "#fbbf24", width: 2.75, label: "gradient", draw: true, delay: 0.1 },
                { id: "search", y: data.searchY, color: "#22d3ee", width: 3, label: "search", draw: true, delay: 0.4 },
              ]}
            />
          </div>

          <div className="mt-2 flex items-center justify-between">
            <h3 className="font-semibold text-soft">The loss landscape over ω</h3>
            <button
              type="button"
              onClick={() => setReplay((n) => n + 1)}
              className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line bg-raised px-4 text-sm font-medium text-soft transition-colors duration-200 hover:border-cyan/60 hover:text-cyan"
            >
              <Play size={16} aria-hidden="true" />
              Replay descent
            </button>
          </div>
          <svg
            viewBox={`0 0 ${LW} ${LH}`}
            role="img"
            aria-label={`Unexplained variance as a function of frequency. The true frequency is ${params.trueW}. Gradient descent starting at ${params.initW} ends at ${formatFrequency(data.gradW)}. The global search finds ${formatFrequency(data.searchW)}.`}
            style={{ width: "100%", height: "auto", overflow: "visible" }}
          >
            {[0, 1, 2, 3, 4, 5, 6].map((w) => (
              <g key={w}>
                <line x1={lx(w)} x2={lx(w)} y1={LM.top} y2={LH - LM.bottom} stroke="#263249" strokeWidth={0.8} />
                <text x={lx(w)} y={LH - 10} textAnchor="middle" fontSize="12" fill="#94a3b8" fontFamily="var(--font-mono)">
                  {w}
                </text>
              </g>
            ))}
            <text x={LM.left - 8} y={ly(1) + 4} textAnchor="end" fontSize="12" fill="#94a3b8" fontFamily="var(--font-mono)">
              1
            </text>
            <text x={LM.left - 8} y={ly(0) + 4} textAnchor="end" fontSize="12" fill="#94a3b8" fontFamily="var(--font-mono)">
              0
            </text>
            <path d={landscapePath} fill="none" stroke="#94a3b8" strokeWidth={2} strokeLinejoin="round" />

            <line x1={lx(params.trueW)} x2={lx(params.trueW)} y1={LM.top} y2={LH - LM.bottom} stroke="#e2e8f0" strokeWidth={1.4} strokeDasharray="3 5" />
            <text x={lx(params.trueW) + 6} y={LM.top + 12} fontSize="12" fill="#e2e8f0" fontFamily="var(--font-mono)">
              true ω
            </text>

            <path d={trailPath} fill="none" stroke="#fbbf24" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />
            <circle cx={lx(startPoint.w)} cy={ly(startPoint.y)} r={7} fill="none" stroke="#fbbf24" strokeWidth={2} />
            <circle cx={lx(head.w)} cy={ly(head.y)} r={6} fill="#fbbf24" />

            <g transform={`translate(${lx(data.searchPoint.w)} ${ly(data.searchPoint.y)})`}>
              <rect x={-7} y={-7} width={14} height={14} fill="#22d3ee" transform="rotate(45)" />
            </g>
          </svg>
          <p className="mt-1 flex flex-wrap gap-x-6 gap-y-1 text-sm text-muted">
            <span><span className="text-amber">◯ ●</span> gradient descent: start and current position</span>
            <span><span className="text-cyan">◆</span> global search result</span>
            <span>Lower is better: the height is the share of the signal's variance the sinusoid cannot explain.</span>
          </p>

          <div className="mt-6 grid gap-4 sm:grid-cols-2">
            <Result
              title="Gradient descent"
              accent="text-amber"
              border="border-amber/40"
              frequency={data.gradW}
              nmse={data.gradNmse}
              ok={gradOk}
              note={`Adam, 3000 epochs, starts at ω₀ = ${params.initW.toFixed(2)}`}
            />
            <Result
              title="Global frequency search"
              accent="text-cyan"
              border="border-cyan/40"
              frequency={data.searchW}
              nmse={data.searchNmse}
              ok={searchOk}
              note="Exact least squares at every frequency, no starting point"
            />
          </div>
        </div>
      </Reveal>
    </Section>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  set,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  set: (value: number) => void;
}) {
  const id = useId();
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-sm font-medium text-soft">
          {label}
        </label>
        <output htmlFor={id} className="font-mono text-sm text-cyan tabular">
          {value.toFixed(2)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => set(Number(e.target.value))}
      />
    </div>
  );
}

function Result({
  title,
  accent,
  border,
  frequency,
  nmse,
  ok,
  note,
}: {
  title: string;
  accent: string;
  border: string;
  frequency: number;
  nmse: number;
  ok: boolean;
  note: string;
}) {
  return (
    <div className={`rounded-xl border ${border} bg-raised p-5`}>
      <div className="flex items-center justify-between gap-3">
        <h3 className={`font-semibold ${accent}`}>{title}</h3>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
            ok ? "border-cyan/50 bg-cyan/15 text-cyan" : "border-amber/50 bg-amber/15 text-amber"
          }`}
        >
          {ok ? <Check size={14} aria-hidden="true" /> : <X size={14} aria-hidden="true" />}
          {ok ? "Recovered" : "Stuck in a wrong valley"}
        </span>
      </div>
      <dl className="mt-4 grid grid-cols-2 gap-4">
        <div>
          <dt className="text-xs tracking-wide text-muted">Learned frequency ω</dt>
          <dd className="font-mono text-2xl font-semibold tabular">{formatFrequency(frequency)}</dd>
        </div>
        <div>
          <dt className="text-xs tracking-wide text-muted">Extrapolation NMSE</dt>
          <dd className="font-mono text-2xl font-semibold tabular">{formatNmse(nmse)}</dd>
        </div>
      </dl>
      <p className="mt-3 text-sm text-muted">{note}</p>
    </div>
  );
}
