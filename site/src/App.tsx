import { MotionConfig } from "motion/react";
import { Nav } from "./components/Nav.tsx";
import { Hero } from "./components/Hero.tsx";
import { Problem } from "./components/Problem.tsx";
import { Benchmark } from "./components/Benchmark.tsx";
import { Recovery } from "./components/Recovery.tsx";
import { Lab } from "./components/Lab.tsx";
import { Multi } from "./components/Multi.tsx";
import { Contribute, Project } from "./components/Project.tsx";
import { Footer } from "./components/Footer.tsx";

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-cyan focus:px-4 focus:py-2 focus:font-semibold focus:text-bg"
      >
        Skip to content
      </a>
      <Nav />
      <main id="main">
        <Hero />
        <Problem />
        <Benchmark />
        <Recovery />
        <Lab />
        <Multi />
        <Project />
        <Contribute />
      </main>
      <Footer />
    </MotionConfig>
  );
}
