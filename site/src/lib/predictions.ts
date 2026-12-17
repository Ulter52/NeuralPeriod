import raw from "../data/predictions.json";

export interface Predictions {
  x: number[];
  trainEnd: number;
  truth: number[];
  single: Record<string, { prediction: number[]; extrapolationNmse: number }>;
  multi: {
    truth: number[];
    components: Record<
      string,
      { frequencies: number[]; amplitudes: number[]; prediction: number[]; extrapolationNmse: number }
    >;
  };
}

export const predictions = raw as unknown as Predictions;
export const REPO_URL = "https://github.com/Ultra1985/NeuralPeriod";
