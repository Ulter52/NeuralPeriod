import { motion, useReducedMotion } from "motion/react";
import { ArrowRight } from "lucide-react";
import { GithubIcon } from "./GithubIcon.tsx";
import { WavePlot } from "./WavePlot.tsx";
import { CountUp } from "./CountUp.tsx";
import { predictions, REPO_URL } from "../lib/predictions.ts";
import { formatNmse } from "../lib/format.ts";

export function Hero() {
  const reduce = useReducedMotion();
  const { x, truth, single, trainEnd } = predictions;
  const mlp = single.mlp;

  const rise = (delay: number) =>
    reduce
      ? {}
      : {
          initial: { opacity: 0, y: 20 },
          animate: { opacity: 1, y: 0 },
          transition: { duration: 0.7, delay, ease: [0.22, 1, 0.36, 1] as const },
        };

  return (
    <section id="top" className="relative overflow-hidden pt-32 pb-16 sm:pt-40">
      <div className="grid-bg pointer-events-none absolute inset-0" aria-hidden="true" />
      <div className="relative mx-auto max-w-6xl px-5 sm:px-8">
        <motion.p {...rise(0)} className="font-mono text-xs uppercase tracking-[0.2em] text-cyan">
          Open research · periodic extrapolation
        </motion.p>
        <motion.h1 {...rise(0.08)} className="mt-5 max-w-4xl text-5xl font-bold sm:text-7xl">
          Train on cycles.
          <br />
          <span className="text-cyan">Predict beyond them.</span>
        </motion.h1>
        <motion.p {...rise(0.16)} className="mt-6 max-w-2xl text-lg text-soft sm:text-xl">
          A neural network can fit a sine wave to near-perfection and still fall apart the moment it
          leaves the training range. NeuralPeriod measures that failure, and shows what it takes to fix it.
        </motion.p>
        <motion.div {...rise(0.24)} className="mt-8 flex flex-wrap gap-3">
          <a
            href="#lab"
            className="inline-flex min-h-12 items-center gap-2 rounded-xl bg-cyan px-6 font-semibold text-bg transition-transform duration-200 hover:-translate-y-0.5"
          >
            Try the interactive lab
            <ArrowRight size={18} aria-hidden="true" />
          </a>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-12 items-center gap-2 rounded-xl border border-line bg-surface px-6 font-semibold transition-colors duration-200 hover:border-cyan/60"
          >
            <GithubIcon size={18} />
            View the code
            <span className="sr-only">(opens in a new tab)</span>
          </a>
        </motion.div>

        <motion.figure
          {...(reduce
            ? {}
            : {
                initial: { opacity: 0, y: 30 },
                animate: { opacity: 1, y: 0 },
                transition: { duration: 0.8, delay: 0.3, ease: [0.22, 1, 0.36, 1] as const },
              })}
          className="mt-14 rounded-2xl border border-line bg-surface/80 p-4 sm:p-6"
        >
          <WavePlot
            xs={x}
            trainEnd={trainEnd}
            ariaLabel="A sine wave and a trained MLP's prediction. The MLP matches the sine inside the training range from 0 to 4π, then drifts away from it and flattens out beyond 4π."
            series={[
              { id: "truth", y: truth, color: "#e2e8f0", width: 2, dash: "2 6", label: "true sin(x)", delay: 0.4 },
              {
                id: "mlp",
                y: mlp.prediction,
                color: "#fbbf24",
                width: 3,
                label: "MLP",
                draw: true,
                delay: 0.9,
                duration: 2.4,
              },
            ]}
          />
          <figcaption className="mt-3 flex flex-wrap items-center justify-between gap-2 text-sm text-muted">
            <span>Real output of the repository's MLP baseline (seed 42, trained on 0 to 4π only).</span>
            <span className="font-mono text-amber">extrapolation NMSE {formatNmse(mlp.extrapolationNmse)}</span>
          </figcaption>
        </motion.figure>

        <ul className="mt-10 grid gap-4 sm:grid-cols-3">
          <Stat
            value={<span className="font-mono">0 / 9</span>}
            label="neural models beat the constant baseline"
            note="MLP, SIREN and Snake, on sine, cosine and multi-frequency, averaged over 5 seeds"
          />
          <Stat
            value={<CountUp value={8.2133} format={(v) => `${v.toFixed(1)}×`} className="font-mono" />}
            label="the MLP's extrapolation error vs. the constant baseline"
            note="sine wave, mean of 5 seeds; 1.0 would equal predicting a constant"
          />
          <Stat
            value={<span className="font-mono text-cyan">{formatNmse(single.search.extrapolationNmse)}</span>}
            label="extrapolation NMSE with global frequency search"
            note="clean sine, same training window, no initial guess needed"
          />
        </ul>
      </div>
    </section>
  );
}

function Stat({ value, label, note }: { value: React.ReactNode; label: string; note: string }) {
  return (
    <li className="rounded-2xl border border-line bg-surface p-5">
      <p className="text-4xl font-bold tracking-tight">{value}</p>
      <p className="mt-2 font-medium text-soft">{label}</p>
      <p className="mt-1 text-sm text-muted">{note}</p>
    </li>
  );
}
