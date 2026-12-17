/** Format an error value: scientific notation for very small numbers. */
export function formatNmse(value: number): string {
  if (!Number.isFinite(value)) return "n/a";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs < 0.001) {
    const [mantissa, exponent] = value.toExponential(1).split("e");
    return `${mantissa}e${Number(exponent)}`;
  }
  if (abs < 10) return value.toFixed(abs < 0.1 ? 3 : 2);
  return value.toFixed(1);
}

export function formatFrequency(value: number): string {
  return value.toFixed(3);
}
