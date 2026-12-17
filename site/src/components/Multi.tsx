import { useState } from "react";
import { Section, Reveal } from "./Section.tsx";
import { WavePlot } from "./WavePlot.tsx";
import { CountUp } from "./CountUp.tsx";
import { predictions } from "../lib/predictions.ts";
import { formatNmse } from "../lib/format.ts";

// Source: README "Multi-Frequency Search" and
// experiments/compare_multi_frequency_search.py (median NMSE over 5 seeds).
const RESULTS = [
  { signal: "sin x + 0.5 sin 2x", noise: "0.0", single: "8.19e-1", fixed: "4.81e-7", auto: "5/5" },
  { signal: "sin x + 0.5 sin 2x", noise: "0.4", single: "1.01", fixed: "5.64e-2", auto: "4/5" },
  { signal: "sin x + 0.7 sin √5 x", noise: "0.0", single: "3.41e-1", fixed: "1.21e-12", auto: "5/5" },
  { signal: "sin x + 0.7 sin √5 x", noise: "0.4", single: "3.42e-1", fixed: "3.81e-2", auto: "4/5" },
  { signal: "Three sinusoids", noise: "0.0", single: "3.85e-1", fixed: "6.79e-7", auto: "5/5" },
  { signal: "Three sinusoids", noise: "0.4", single: "3.96e-1", fixed: "8.19e-2", auto: "4/5" },
];

const COLORS: Record<string, string> = { "1": "#fbbf24", "2": "#22d3ee", "3": "#a78bfa" };

export function Multi() {
  const [k, setK] = useState<1 | 2 | 3>(2);
  const { multi, x, trainEnd } = predictions;
  const comp = multi.components[String(k)];

  return (
    <Section
      id="multi"
      eyebrow="05 · Multi-frequency search"
      title="Real signals have more than one frequency."
      lede={
        <>
          The search extends to several sinusoids: find the best frequency, re-fit everything exactly, repeat. This
          signal is <span className="font-mono text-fg">sin x + 0.7 sin √5·x</span>. Its two frequencies are not
          multiples of each other, so it never repeats exactly.
        </>
      }
    >
      <Reveal>
        <div className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
          <div role="group" aria-label="Number of sinusoids" className="mb-5 flex flex-wrap items-center gap-2">
            <span className="mr-2 text-sm text-muted">Components allowed:</span>
            {([1, 2, 3] as const).map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={k === n}
                onClick={() => setK(n)}
                className={`min-h-11 min-w-11 rounded-lg border px-4 font-mono text-sm font-medium transition-colors duration-200 ${
                  k === n ? "border-transparent text-bg" : "border-line bg-raised text-soft hover:border-muted"
                }`}
                style={k === n ? { background: COLORS[String(n)] } : undefined}
              >
                K = {n}
              </button>
            ))}
          </div>

          <WavePlot
            xs={x}
            trainEnd={trainEnd}
            yRange={[-2, 2]}
            replayKey={k}
            ariaLabel={`A signal made of two sinusoids and the prediction of a search that is allowed ${k} component${k > 1 ? "s" : ""}. Extrapolation error is ${formatNmse(comp.extrapolationNmse)}.`}
            series={[
              { id: "truth", y: multi.truth, color: "#e2e8f0", width: 2, dash: "2 6", label: "truth" },
              {
                id: `k${k}`,
                y: comp.prediction,
                color: COLORS[String(k)],
                width: 3,
                label: `K = ${k}`,
                draw: true,
                duration: 1.4,
              },
            ]}
          />

          <div className="mt-5 grid gap-5 border-t border-line pt-5 sm:grid-cols-[1fr_auto]">
            <div>
              <p className="text-sm text-muted">Frequencies found</p>
              <ul className="mt-1 flex flex-wrap gap-x-6 gap-y-1 font-mono text-soft tabular">
                {comp.frequencies.map((f, i) => (
                  <li key={f}>
                    ω{i + 1} = {f.toFixed(3)} <span className="text-muted">(amplitude {comp.amplitudes[i].toFixed(2)})</span>
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-sm text-muted">
                {k === 1
                  ? "One sinusoid can only capture the strongest frequency, so the other half of the signal is lost."
                  : k === 2
                    ? "Both frequencies are recovered: 1 and √5 ≈ 2.236. The extrapolation is essentially exact."
                    : "A third component is allowed but gets amplitude 0, so it adds nothing. With a variance-gain threshold the search stops at two automatically."}
              </p>
            </div>
            <div className="sm:text-right">
              <p className="text-sm text-muted">Extrapolation NMSE</p>
              <p className="font-mono text-4xl font-bold tabular" style={{ color: COLORS[String(k)] }}>
                <CountUp key={k} value={comp.extrapolationNmse} duration={0.9} format={(v) => formatNmse(k >= 2 ? comp.extrapolationNmse : v)} />
              </p>
            </div>
          </div>
        </div>
      </Reveal>

      <Reveal delay={0.1} className="mt-6">
        <details className="rounded-2xl border border-line bg-surface p-5">
          <summary className="font-medium text-soft">Results across signals and noise (median of 5 seeds)</summary>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[34rem] text-left text-sm">
              <caption className="sr-only">Extrapolation NMSE of single-sinusoid, fixed-K and automatic-K search</caption>
              <thead className="text-muted">
                <tr>
                  <th scope="col" className="py-2 pr-4 font-medium">Signal</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Noise σ</th>
                  <th scope="col" className="py-2 pr-4 font-medium">One sinusoid</th>
                  <th scope="col" className="py-2 pr-4 font-medium">True K given</th>
                  <th scope="col" className="py-2 font-medium">Auto K correct</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular">
                {RESULTS.map((r) => (
                  <tr key={r.signal + r.noise} className="border-t border-line">
                    <th scope="row" className="py-2 pr-4 font-sans font-medium text-soft">{r.signal}</th>
                    <td className="py-2 pr-4">{r.noise}</td>
                    <td className="py-2 pr-4 text-amber">{r.single}</td>
                    <td className="py-2 pr-4 text-cyan">{r.fixed}</td>
                    <td className="py-2">{r.auto}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-sm text-muted">
            Synthetic sums of sinusoids only. Real-world signals, non-sinusoidal waveforms and frequencies closer
            together than the training window can resolve have not been evaluated yet.
          </p>
        </details>
      </Reveal>
    </Section>
  );
}
