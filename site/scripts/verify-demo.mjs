// Checks the TypeScript port against numbers produced by the Python repo.
import {
  makeTrainingSignal,
  searchFrequency,
  trainHarmonicAdam,
  extrapolationNmse,
} from "../src/lib/search.ts";

let failures = 0;
function check(name, ok, detail) {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}  ${detail}`);
  if (!ok) failures++;
}

const clean = makeTrainingSignal(1.0, 0);

// README "Sensitivity to Frequency Initialization" table (Python, float32 + Adam)
const expected = [
  [0.65, 0.139849, false],
  [0.7, 0.999741, true],
  [0.8, 0.99996, true],
  [1.0, 1.0, true],
  [1.2, 1.000036, true],
  [1.35, 1.000062, true],
  [1.4, 1.687728, false],
];
for (const [w0, learned, recovered] of expected) {
  const t = trainHarmonicAdam(clean, w0);
  const w = t.params.frequency;
  const ok = recovered ? Math.abs(w - 1) < 0.01 : Math.abs(w - learned) < 0.1;
  check(`adam w0=${w0}`, ok, `learned=${w.toFixed(5)} (python ${learned})`);
}

// Global search without any initial guess
for (const trueW of [0.3, 1.0, 2.7, 5.0]) {
  const fit = searchFrequency(makeTrainingSignal(trueW, 0));
  check(`search true w=${trueW}`, Math.abs(fit.frequency - trueW) < 1e-4,
    `found=${fit.frequency.toFixed(6)}`);
}

// Extrapolation error of the searched model
const fit = searchFrequency(makeTrainingSignal(2.7, 0));
const nmse = extrapolationNmse(fit, 2.7);
check("search extrapolation nmse (w=2.7)", nmse < 1e-9, `nmse=${nmse.toExponential(2)}`);

// Noise robustness
const noisy = searchFrequency(makeTrainingSignal(1.0, 0.4, 3));
check("search under noise 0.4", Math.abs(noisy.frequency - 1) < 0.05,
  `found=${noisy.frequency.toFixed(4)}`);

// gradient descent from 0.8 fails when true frequency is 2.7 (as in the experiment)
const g = trainHarmonicAdam(makeTrainingSignal(2.7, 0), 0.8);
check("adam fails for true w=2.7 from 0.8", Math.abs(g.params.frequency - 2.7) > 0.5,
  `learned=${g.params.frequency.toFixed(4)}`);

console.log(failures === 0 ? "\nAll checks passed" : `\n${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);
