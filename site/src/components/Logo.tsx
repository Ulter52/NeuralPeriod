export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="#0b1020" stroke="#263249" />
      <path
        d="M8 32 C 15 10, 23 10, 32 32 S 49 54, 56 32"
        fill="none"
        stroke="#22d3ee"
        strokeWidth="5"
        strokeLinecap="round"
      />
    </svg>
  );
}
