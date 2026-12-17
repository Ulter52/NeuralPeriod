import { motion, useReducedMotion } from "motion/react";
import { Check, X } from "lucide-react";
import { Section, Reveal } from "./Section.tsx";
import results from "../data/results.json";

const NOISE = [0, 0.05, 0.1, 0.2, 0.4];
const STARTS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5];

export function Recovery() {
  const reduce = useReducedMotion();
  const cell = (noise: number, start: number) =>
    results.recovery.find((r) => r.noise === noise && Math.abs(r.initial - start) < 1e-9);

  return (
    <Section
      id="recovery"
      eyebrow="03 · Frequency recovery"
      title="Give a model the frequency and it extrapolates. Finding the frequency is the hard part."
      lede={
        <>
          A harmonic model <span className="font-mono text-fg">y = A·sin(ωx + φ) + b</span> continues the wave almost
          perfectly when it knows ω. When ω has to be learned by gradient descent, success depends on where it starts.
        </>
      }
    >
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <Reveal>
          <div className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
            <h3 className="text-xl font-semibold">Did the learned frequency reach ω = 1?</h3>
            <p className="mt-1 text-sm text-muted">
              Rows are training noise σ, columns are the starting frequency ω₀. Five noise realizations per cell,
              recovery means within 0.01 of the truth.
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[40rem] border-separate border-spacing-1.5 text-center">
                <caption className="sr-only">
                  Frequency recovery rate by training noise and starting frequency
                </caption>
                <thead>
                  <tr>
                    <th scope="col" className="w-16 text-left font-mono text-xs font-normal text-muted">
                      σ \ ω₀
                    </th>
                    {STARTS.map((s) => (
                      <th key={s} scope="col" className="font-mono text-xs font-normal text-muted tabular">
                        {s.toFixed(1)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {NOISE.map((n, row) => (
                    <tr key={n}>
                      <th scope="row" className="text-left font-mono text-xs font-normal text-muted tabular">
                        {n.toFixed(2)}
                      </th>
                      {STARTS.map((s, col) => {
                        const c = cell(n, s);
                        if (!c) return <td key={s} />;
                        const full = c.rate >= 0.999;
                        const partial = c.rate > 0 && !full;
                        const label = `Noise ${n}, start ${s}: ${Math.round(c.rate * 5)} of 5 recovered, mean learned frequency ${c.learned.toFixed(3)}`;
                        return (
                          <td key={s}>
                            <motion.div
                              role="img"
                              aria-label={label}
                              title={label}
                              initial={reduce ? false : { opacity: 0, scale: 0.6 }}
                              whileInView={{ opacity: 1, scale: 1 }}
                              viewport={{ once: true, margin: "-40px" }}
                              transition={{ duration: 0.35, delay: col * 0.04 + row * 0.03 }}
                              className={`mx-auto flex h-10 w-full min-w-9 items-center justify-center rounded-md border text-xs font-medium ${
                                full
                                  ? "border-cyan/60 bg-cyan/20 text-cyan"
                                  : partial
                                    ? "border-cyan/40 bg-cyan/10 text-cyan"
                                    : "border-amber/50 bg-amber/10 text-amber"
                              }`}
                            >
                              {full ? (
                                <Check size={16} aria-hidden="true" />
                              ) : partial ? (
                                <span className="font-mono tabular">{Math.round(c.rate * 5)}/5</span>
                              ) : (
                                <X size={16} aria-hidden="true" />
                              )}
                            </motion.div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="mt-4 text-sm text-muted">
              ✓ recovered in 5 of 5 runs · n/5 recovered in some runs · ✗ never recovered. The pattern holds from no
              noise up to σ = 0.2, then becomes stochastic at σ = 0.4.
            </p>
          </div>
        </Reveal>

        <div className="grid gap-4 self-start">
          <Reveal delay={0.05}>
            <div className="rounded-2xl border border-line bg-surface p-5">
              <p className="font-mono text-xs uppercase tracking-widest text-cyan">The basin</p>
              <p className="mt-2 text-3xl font-bold tabular">0.70 – 1.35</p>
              <p className="mt-2 text-sm text-muted">
                Starting frequencies that recover ω = 1 in a dense sweep with the current optimizer settings.
              </p>
            </div>
          </Reveal>
          <Reveal delay={0.1}>
            <div className="rounded-2xl border border-line bg-surface p-5">
              <p className="font-mono text-xs uppercase tracking-widest text-amber">Outside it</p>
              <p className="mt-2 text-sm text-soft">
                Starts near 0.5 to 0.6 settle at <span className="font-mono text-amber">ω ≈ 0.13</span>. Starts near 1.4
                to 1.5 settle at <span className="font-mono text-amber">ω ≈ 1.69</span>. Both are wrong valleys of the
                loss.
              </p>
            </div>
          </Reveal>
        </div>
      </div>

      <Reveal delay={0.1} className="mt-6">
        <p className="max-w-3xl text-muted">
          The basin is an empirical result for one sine dataset, one optimizer and one recovery tolerance. It is not a
          theoretical guarantee.
        </p>
      </Reveal>
    </Section>
  );
}
