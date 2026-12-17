import { Logo } from "./Logo.tsx";
import { REPO_URL } from "../lib/predictions.ts";

export function Footer() {
  return (
    <footer className="border-t border-line py-12">
      <div className="mx-auto grid max-w-6xl gap-8 px-5 sm:px-8 md:grid-cols-[1fr_auto]">
        <div>
          <div className="flex items-center gap-3 font-semibold">
            <Logo />
            NeuralPeriod
          </div>
          <p className="mt-3 max-w-md text-sm text-muted">
            Open-source research on how neural networks learn periodic structure and extrapolate it. MIT licensed.
            Findings are empirical results on synthetic data, not general guarantees.
          </p>
        </div>
        <nav aria-label="Footer" className="text-sm">
          <ul className="space-y-2">
            <li><a className="text-soft hover:text-cyan" href={REPO_URL} target="_blank" rel="noreferrer">GitHub repository</a></li>
            <li><a className="text-soft hover:text-cyan" href={`${REPO_URL}/blob/main/docs/benchmark-guide.md`} target="_blank" rel="noreferrer">Benchmark guide</a></li>
            <li><a className="text-soft hover:text-cyan" href={`${REPO_URL}/issues`} target="_blank" rel="noreferrer">Issues</a></li>
          </ul>
        </nav>
      </div>
      <p className="mx-auto mt-10 max-w-6xl px-5 text-xs text-muted sm:px-8">
        Built with React, Motion (MIT), Tailwind CSS (MIT), Lucide icons (ISC), and the Inter and JetBrains Mono
        fonts (SIL OFL) via Fontsource. Design guidance from the open-source UI UX Pro Max skill. All figures are
        generated from this repository's own models and result files.
      </p>
    </footer>
  );
}
