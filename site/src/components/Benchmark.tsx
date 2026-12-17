import { useMemo, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Section, Reveal } from "./Section.tsx";
import { MODEL_INFO } from "../data/models.ts";
import { formatNmse } from "../lib/format.ts";
import results from "../data/results.json";

const DATASETS = [
  { id: "sine", label: "Sine" },
  { id: "cosine", label: "Cosine" },
  { id: "multi_frequency", label: "Multi-frequency" },
] as const;

const ROW_ORDER = ["constant", "mlp", "siren", "snake", "learned_harmonic", "oracle_harmonic"];

const LOG_MIN = -11;
const LOG_MAX = 2;
const pct = (value: number) =>
  ((Math.log10(Math.max(value, 10 ** LOG_MIN)) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100;

const TICKS = [-10, -8, -6, -4, -2, 0, 2];

export function Benchmark() {
  const [dataset, setDataset] = useState<(typeof DATASETS)[number]["id"]>("sine");
  const reduce = useReducedMotion();

  const rows = useMemo(
    () =>
      ROW_ORDER.map((model) => results.benchmark.find((b) => b.model === model && b.dataset === dataset)).filter(
        (r): r is NonNullable<typeof r> => Boolean(r),
      ),
    [dataset],
  );

  return (
    <Section
      id="results"
      eyebrow="02 · The benchmark"
      title="No neural architecture beat the constant baseline."
      lede="Five seeds per model, three datasets, one protocol: train on 0 to 4π, evaluate on 4π to 12π. Bars to the right of the dashed line are worse than guessing a constant."
    >
      <Reveal>
        <div className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
          <div role="group" aria-label="Choose a dataset" className="mb-6 flex flex-wrap gap-2">
            {DATASETS.map((d) => (
              <button
                key={d.id}
                type="button"
                aria-pressed={dataset === d.id}
                onClick={() => setDataset(d.id)}
                className={`min-h-11 rounded-lg border px-4 text-sm font-medium transition-colors duration-200 ${
                  dataset === d.id ? "border-cyan bg-cyan text-bg" : "border-line bg-raised text-soft hover:border-muted"
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-[6.5rem_1fr_4.75rem] gap-x-3 sm:grid-cols-[10rem_1fr_6rem] sm:gap-x-4">
            <div />
            <div className="relative h-6 font-mono text-xs text-muted" aria-hidden="true">
              {TICKS.map((t) => (
                <span
                  key={t}
                  className="absolute -translate-x-1/2"
                  style={{ left: `${((t - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100}%` }}
                >
                  {t === 0 ? "1" : `1e${t}`}
                </span>
              ))}
            </div>
            <div />

            <ul className="contents">
              {rows.map((row, index) => {
                const info = MODEL_INFO[row.model];
                const worse = row.nmseMean > 1.001;
                return (
                  <li key={`${dataset}-${row.model}`} className="contents">
                    <span className="flex items-center py-2 text-sm font-medium text-soft">{info.name}</span>
                    <div className="relative flex h-11 items-center">
                      <span
                        className="pointer-events-none absolute inset-y-0 border-l-2 border-dashed border-cyan/70"
                        style={{ left: `${pct(1)}%` }}
                        aria-hidden="true"
                      />
                      <motion.div
                        className="h-6 origin-left rounded-r-md"
                        style={{
                          width: `${pct(row.nmseMean)}%`,
                          background:
                            row.model === "constant"
                              ? "repeating-linear-gradient(45deg,#475569 0 6px,#334155 6px 12px)"
                              : info.color,
                        }}
                        initial={reduce ? false : { scaleX: 0 }}
                        animate={{ scaleX: 1 }}
                        transition={{ duration: 0.8, delay: index * 0.07, ease: [0.22, 1, 0.36, 1] }}
                      />
                    </div>
                    <span
                      className={`flex items-center font-mono text-sm font-medium tabular ${worse ? "text-amber" : row.model === "constant" ? "text-soft" : "text-cyan"}`}
                    >
                      {formatNmse(row.nmseMean)}
                      {worse ? <span aria-label="worse than constant"> ✗</span> : row.model === "constant" ? null : <span aria-label="better than constant"> ✓</span>}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>

          <p className="mt-4 flex items-center gap-2 text-sm text-muted">
            <span className="inline-block h-0 w-8 border-t-2 border-dashed border-cyan" aria-hidden="true" />
            Reference: NMSE = 1, the constant predictor. Log scale. ✗ worse than constant · ✓ better.
          </p>

          <details className="mt-4 rounded-lg border border-line bg-raised p-4">
            <summary className="font-medium text-soft">View as a table</summary>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[28rem] text-left text-sm">
                <caption className="sr-only">Extrapolation NMSE, mean and standard deviation over 5 seeds</caption>
                <thead className="text-muted">
                  <tr>
                    <th scope="col" className="py-2 pr-4 font-medium">Model</th>
                    <th scope="col" className="py-2 pr-4 font-medium">Training MSE</th>
                    <th scope="col" className="py-2 pr-4 font-medium">Extrapolation NMSE</th>
                    <th scope="col" className="py-2 font-medium">R²</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular">
                  {rows.map((r) => (
                    <tr key={r.model} className="border-t border-line">
                      <th scope="row" className="py-2 pr-4 font-sans font-medium text-soft">{MODEL_INFO[r.model].name}</th>
                      <td className="py-2 pr-4">{formatNmse(r.trainMse)}</td>
                      <td className="py-2 pr-4">{formatNmse(r.nmseMean)} ± {formatNmse(r.nmseStd)}</td>
                      <td className="py-2">{r.r2Mean.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      </Reveal>

      <Reveal delay={0.1} className="mt-6">
        <p className="max-w-3xl text-muted">
          These results are limited to the current synthetic datasets, training interval, architectures and
          optimizer settings. They are not a proof that neural networks cannot extrapolate periodic signals.
        </p>
      </Reveal>
    </Section>
  );
}
