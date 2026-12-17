import { useState } from "react";
import { Check, Minus, X } from "lucide-react";
import { Section, Reveal } from "./Section.tsx";
import { WavePlot } from "./WavePlot.tsx";
import { CountUp } from "./CountUp.tsx";
import { predictions } from "../lib/predictions.ts";
import { MODEL_INFO } from "../data/models.ts";
import { formatNmse } from "../lib/format.ts";
import results from "../data/results.json";

const ORDER = ["mlp", "siren", "snake", "constant", "search"] as const;

function fiveSeed(model: string) {
  return results.benchmark.find((b) => b.model === model && b.dataset === "sine");
}

export function Problem() {
  const [selected, setSelected] = useState<(typeof ORDER)[number]>("mlp");
  const info = MODEL_INFO[selected];
  const entry = predictions.single[selected];
  const nmse = entry.extrapolationNmse;
  const agg = fiveSeed(selected);

  const verdict =
    nmse > 1.001
      ? { text: "Worse than predicting a constant", tone: "text-amber", Icon: X }
      : nmse >= 0.999
        ? { text: "Equal to the constant baseline", tone: "text-muted", Icon: Minus }
        : { text: "Beats the constant baseline", tone: "text-cyan", Icon: Check };

  return (
    <Section
      id="problem"
      eyebrow="01 · The problem"
      title="Fitting a wave is not the same as understanding it."
      lede="Every model below was trained only on the shaded region. They all fit it. Pick one and watch what it does once the data stops."
    >
      <Reveal>
        <div className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
          <div role="group" aria-label="Choose a model" className="mb-5 flex flex-wrap gap-2">
            {ORDER.map((id) => {
              const m = MODEL_INFO[id];
              const active = id === selected;
              return (
                <button
                  key={id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setSelected(id)}
                  className={`min-h-11 rounded-lg border px-4 text-sm font-medium transition-colors duration-200 ${
                    active ? "border-transparent text-bg" : "border-line bg-raised text-soft hover:border-muted"
                  }`}
                  style={active ? { background: m.color } : undefined}
                >
                  {m.name}
                </button>
              );
            })}
          </div>

          <WavePlot
            xs={predictions.x}
            trainEnd={predictions.trainEnd}
            replayKey={selected}
            ariaLabel={`True sine wave compared with the ${info.name} prediction. Extrapolation error is ${formatNmse(nmse)}.`}
            series={[
              { id: "truth", y: predictions.truth, color: "#e2e8f0", width: 2, dash: "2 6", label: "true sin(x)" },
              {
                id: selected,
                y: entry.prediction,
                color: info.color,
                width: 3,
                label: info.name,
                draw: true,
                duration: 1.6,
              },
            ]}
          />

          <div className="mt-5 grid gap-5 border-t border-line pt-5 sm:grid-cols-[1fr_auto] sm:items-end">
            <p className="max-w-xl text-soft">{info.blurb}</p>
            <div className="sm:text-right">
              <p className="text-sm text-muted">Extrapolation NMSE, this run (seed 42)</p>
              <p className="font-mono text-4xl font-bold tabular" style={{ color: info.color }}>
                <CountUp
                  key={selected}
                  value={nmse}
                  duration={0.9}
                  format={(v) => formatNmse(selected === "search" ? nmse : v)}
                />
              </p>
              <p className={`mt-1 flex items-center gap-1.5 text-sm font-medium sm:justify-end ${verdict.tone}`}>
                <verdict.Icon size={16} aria-hidden="true" />
                {verdict.text}
              </p>
              {agg && selected !== "search" ? (
                <p className="mt-1 font-mono text-xs text-muted tabular">
                  5-seed mean {formatNmse(agg.nmseMean)} ± {formatNmse(agg.nmseStd)}
                </p>
              ) : null}
            </div>
          </div>
        </div>
      </Reveal>

      <Reveal delay={0.1} className="mt-6">
        <p className="max-w-3xl text-muted">
          <strong className="text-soft">NMSE</strong> is the mean squared error divided by the variance of the true
          signal. A value of 1.0 means the model is exactly as good as guessing a constant. Above 1.0, it is worse.
        </p>
      </Reveal>
    </Section>
  );
}
