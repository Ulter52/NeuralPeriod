// Builds src/data/results.json from the repository's own result files so the
// website never disagrees with the README or the saved experiments.
import { readFileSync, readdirSync, existsSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "..", "..");
const benchmarks = join(repo, "results", "benchmarks");

const benchmark = [];
for (const model of readdirSync(benchmarks, { withFileTypes: true })) {
  if (!model.isDirectory()) continue;
  const modelDir = join(benchmarks, model.name);
  for (const dataset of readdirSync(modelDir, { withFileTypes: true })) {
    if (!dataset.isDirectory()) continue;
    const file = join(modelDir, dataset.name, "aggregate.json");
    if (!existsSync(file)) continue;
    const a = JSON.parse(readFileSync(file, "utf8"));
    benchmark.push({
      model: model.name,
      dataset: dataset.name,
      seeds: a.seeds.length,
      trainMse: a.training_metrics.mse.mean,
      nmseMean: a.extrapolation_metrics.nmse.mean,
      nmseStd: a.extrapolation_metrics.nmse.std,
      r2Mean: a.extrapolation_metrics.r2.mean,
    });
  }
}

const csv = readFileSync(
  join(repo, "results", "frequency_recovery", "noisy_frequency_recovery.csv"),
  "utf8",
)
  .trim()
  .split("\n");
const header = csv[0].split(",");
const recovery = csv.slice(1).map((line) => {
  const cells = Object.fromEntries(line.split(",").map((v, i) => [header[i], Number(v)]));
  return {
    noise: cells.noise_std,
    initial: cells.initial_frequency,
    rate: cells.recovery_rate,
    learned: cells.mean_learned_frequency,
  };
});

// Roadmap, parsed from the README so the site always matches it.
const readme = readFileSync(join(repo, "README.md"), "utf8");
function checklist(heading, mark) {
  const start = readme.indexOf(heading);
  if (start < 0) return [];
  const rest = readme.slice(start + heading.length);
  const end = rest.search(/\n#{2,3} /);
  const block = end < 0 ? rest : rest.slice(0, end);
  return block
    .split("\n")
    .filter((line) => line.startsWith(`- [${mark}] `))
    .map((line) => line.slice(6).trim());
}
const roadmap = {
  done: checklist("### Completed", "x"),
  open: checklist("### Open for Contributions", " "),
};

// Simple repository counts.
const count = (dir, test) =>
  readdirSync(join(repo, dir)).filter((f) => test(f)).length;
let testFunctions = 0;
for (const f of readdirSync(join(repo, "tests"))) {
  if (!f.endsWith(".py")) continue;
  testFunctions += (readFileSync(join(repo, "tests", f), "utf8").match(/^def test_/gm) ?? []).length;
}
const stats = {
  modelFiles: count("neuralperiod/models", (f) => f.endsWith(".py") && f !== "__init__.py"),
  experimentScripts: count("experiments", (f) => f.endsWith(".py")),
  testFiles: count("tests", (f) => f.startsWith("test_") && f.endsWith(".py")),
  testFunctions,
};

mkdirSync(join(here, "..", "src", "data"), { recursive: true });
writeFileSync(
  join(here, "..", "src", "data", "results.json"),
  JSON.stringify({ benchmark, recovery, roadmap, stats }, null, 1),
);
console.log(
  `results.json: ${benchmark.length} benchmark rows, ${recovery.length} recovery rows, ` +
    `${roadmap.done.length} done / ${roadmap.open.length} open roadmap items`,
);
console.log(stats);
