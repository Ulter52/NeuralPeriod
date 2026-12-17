import type { ReactNode } from "react";
import { motion, useReducedMotion } from "motion/react";

interface SectionProps {
  id: string;
  eyebrow: string;
  title: string;
  lede?: ReactNode;
  children: ReactNode;
}

/** Consistent section frame with a single scroll-reveal for the heading. */
export function Section({ id, eyebrow, title, lede, children }: SectionProps) {
  const reduce = useReducedMotion();

  return (
    <section id={id} aria-labelledby={`${id}-title`} className="relative py-20 sm:py-28">
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <motion.header
          initial={reduce ? false : { opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: "-80px" }}
          transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
          className="mb-10 max-w-3xl"
        >
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-cyan">{eyebrow}</p>
          <h2 id={`${id}-title`} className="mt-3 text-3xl font-bold sm:text-5xl">
            {title}
          </h2>
          {lede ? <p className="mt-5 text-lg text-soft">{lede}</p> : null}
        </motion.header>
        {children}
      </div>
    </section>
  );
}

/** Fade-up wrapper for blocks inside a section. */
export function Reveal({
  children,
  delay = 0,
  className,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  const reduce = useReducedMotion();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.55, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      {children}
    </motion.div>
  );
}
