import { motion, useReducedMotion } from "motion/react";
import { Boxes, FlaskConical, GitBranch, ListChecks, Radar, ScanSearch, Sigma, TestTube2, Waves } from "lucide-react";
import { Section, Reveal } from "./Section.tsx";
import { CountUp } from "./CountUp.tsx";
import results from "../data/results.json";

const MODELS = [
  { name: "MLP", note: "Tanh baseline", Icon: Boxes },
  { name: "SIREN", note: "Sine activations", Icon: Waves },
  { name: "Snake", note: "x + sin²(x) activation", Icon: Waves },
  { name: "Constant", note: "The bar to clear", Icon: Sigma },
  { name: "Oracle harmonic", note: "Given the true ω", Icon: Radar },
  { name: "Learned harmonic", note: "ω by gradient descent", Icon: Radar },
  { name: "Global frequency search", note: "Exact scan over ω", Icon: ScanSearch },
  { name: "FFT estimator", note: "Zero-padded spectrum peak", Icon: ScanSearch },
  { name: "Multi-frequency search", note: "Greedy, automatic K", Icon: ScanSearch },
];

const JOURNEY = [
  ["Baseline", "A tanh MLP on sin(x): perfect fit, failed extrapolation."],
  ["Benchmark suite", "Five seeds, three datasets, a constant reference baseline."],
  ["Periodic activations", "SIREN and Snake. Better, but not better than a constant."],
  ["Explicit frequency", "A harmonic model that extrapolates when it knows ω."],
  ["Recovery basin", "Mapping where gradient descent finds the frequency, and where it does not."],
  ["Noise robustness", "The basin survives moderate observational noise."],
  ["Global frequency search", "Exact least squares over ω removes the starting-point problem."],
  ["Multi-frequency search", "Several sinusoids, with the number chosen automatically."],
];

export function Project() {
  const reduce = useReducedMotion();
  const { stats } = results;

  return (
    <Section
      id="project"
      eyebrow="06 · The project"
      title="Everything here is reproducible."
      lede="Every number on this page comes from code and result files in the repository. Run the experiments yourself and compare."
    >
      <ul className="grid gap-4 sm:grid-cols-3">
        {[
          { icon: TestTube2, value: stats.testFunctions, label: "test functions", suffix: "" },
          { icon: FlaskConical, value: stats.experimentScripts, label: "experiment scripts", suffix: "" },
          { icon: Boxes, value: stats.modelFiles, label: "model implementations", suffix: "" },
        ].map(({ icon: Icon, value, label }) => (
          <li key={label}>
            <Reveal className="h-full">
              <div className="flex h-full items-center gap-4 rounded-2xl border border-line bg-surface p-5">
                <Icon size={28} className="text-cyan" aria-hidden="true" />
                <p>
                  <CountUp value={value} format={(v) => Math.round(v).toString()} className="font-mono text-3xl font-bold tabular" />
                  <span className="ml-2 text-soft">{label}</span>
                </p>
              </div>
            </Reveal>
          </li>
        ))}
      </ul>

      <h3 className="mt-14 text-2xl font-semibold">Models in the repository</h3>
      <ul className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {MODELS.map(({ name, note, Icon }, i) => (
          <motion.li
            key={name}
            initial={reduce ? false : { opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: "-40px" }}
            transition={{ duration: 0.45, delay: (i % 3) * 0.06 }}
            className="flex items-center gap-4 rounded-xl border border-line bg-surface p-4"
          >
            <Icon size={22} className="shrink-0 text-cyan" aria-hidden="true" />
            <div>
              <p className="font-medium">{name}</p>
              <p className="text-sm text-muted">{note}</p>
            </div>
          </motion.li>
        ))}
      </ul>

      <h3 className="mt-14 text-2xl font-semibold">How it got here</h3>
      <ol className="relative mt-6 border-l border-line pl-8">
        {JOURNEY.map(([title, text], i) => (
          <motion.li
            key={title}
            initial={reduce ? false : { opacity: 0, x: -14 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: "-30px" }}
            transition={{ duration: 0.45 }}
            className="relative pb-7 last:pb-0"
          >
            <span
              className="absolute -left-[2.6rem] top-0.5 flex h-5 w-5 items-center justify-center rounded-full border border-cyan bg-bg font-mono text-[10px] text-cyan"
              aria-hidden="true"
            >
              {i + 1}
            </span>
            <p className="font-semibold">{title}</p>
            <p className="text-soft">{text}</p>
          </motion.li>
        ))}
      </ol>
    </Section>
  );
}

export function Contribute() {
  const { roadmap } = results;
  return (
    <Section
      id="contribute"
      eyebrow="07 · Roadmap"
      title="Open for contributions."
      lede="NeuralPeriod welcomes new models, datasets, metrics and honest negative results, as long as they are reproducible."
    >
      <div className="grid gap-6 lg:grid-cols-2">
        <Reveal>
          <div className="h-full rounded-2xl border border-line bg-surface p-6">
            <h3 className="flex items-center gap-2 text-lg font-semibold">
              <ListChecks size={20} className="text-cyan" aria-hidden="true" />
              Done ({roadmap.done.length})
            </h3>
            <ul className="mt-4 space-y-2 text-sm text-soft">
              {roadmap.done.map((item) => (
                <li key={item} className="flex gap-2">
                  <span className="text-cyan" aria-hidden="true">✓</span>
                  {item}
                </li>
              ))}
            </ul>
          </div>
        </Reveal>
        <Reveal delay={0.08}>
          <div className="h-full rounded-2xl border border-line bg-surface p-6">
            <h3 className="flex items-center gap-2 text-lg font-semibold">
              <GitBranch size={20} className="text-amber" aria-hidden="true" />
              Up for grabs ({roadmap.open.length})
            </h3>
            <ul className="mt-4 space-y-2 text-sm text-soft">
              {roadmap.open.map((item) => (
                <li key={item} className="flex gap-2">
                  <span className="text-amber" aria-hidden="true">○</span>
                  {item}
                </li>
              ))}
            </ul>
            <a
              href="https://github.com/Ultra1985/NeuralPeriod/blob/main/CONTRIBUTING.md"
              target="_blank"
              rel="noreferrer"
              className="mt-6 inline-flex min-h-11 items-center rounded-lg bg-cyan px-5 text-sm font-semibold text-bg transition-transform duration-200 hover:-translate-y-0.5"
            >
              Read the contributing guide
              <span className="sr-only">(opens in a new tab)</span>
            </a>
          </div>
        </Reveal>
      </div>
    </Section>
  );
}
