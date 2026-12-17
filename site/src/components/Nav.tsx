import { GithubIcon } from "./GithubIcon.tsx";
import { Logo } from "./Logo.tsx";
import { REPO_URL } from "../lib/predictions.ts";

const links = [
  { href: "#problem", label: "Problem" },
  { href: "#results", label: "Results" },
  { href: "#recovery", label: "Recovery" },
  { href: "#lab", label: "Lab" },
  { href: "#multi", label: "Multi-frequency" },
  { href: "#project", label: "Project" },
];

export function Nav() {
  return (
    <header className="fixed inset-x-0 top-0 z-40 border-b border-line/70 bg-bg/80 backdrop-blur-md">
      <nav aria-label="Primary" className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5 sm:px-8">
        <a href="#top" className="flex items-center gap-3 font-semibold tracking-tight">
          <Logo />
          <span className="text-lg">NeuralPeriod</span>
        </a>
        <ul className="hidden items-center gap-1 lg:flex">
          {links.map((l) => (
            <li key={l.href}>
              <a
                href={l.href}
                className="rounded-md px-3 py-2 text-sm text-muted transition-colors duration-200 hover:text-fg"
              >
                {l.label}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-2">
          <a
            href="#lab"
            className="whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium text-cyan transition-colors duration-200 hover:text-fg lg:hidden"
          >
            Try the lab
          </a>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line bg-surface px-4 text-sm font-medium transition-colors duration-200 hover:border-cyan/60 hover:text-cyan"
          >
            <GithubIcon size={18} />
            <span>GitHub</span>
            <span className="sr-only">(opens in a new tab)</span>
          </a>
        </div>
      </nav>
    </header>
  );
}
