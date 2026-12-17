import { useId, useMemo } from "react";
import { motion, useReducedMotion } from "motion/react";

export interface PlotSeries {
  id: string;
  y: ArrayLike<number>;
  color: string;
  width?: number;
  dash?: string;
  /** Direct label drawn at the right end of the line. */
  label?: string;
  /** Draw the line in with a path animation (ignored for dashed lines). */
  draw?: boolean;
  delay?: number;
  duration?: number;
}

interface WavePlotProps {
  xs: ArrayLike<number>;
  series: PlotSeries[];
  trainEnd: number;
  yRange?: [number, number];
  ariaLabel: string;
  className?: string;
  /** Changing this key replays the draw animations. */
  replayKey?: string | number;
  regionLabels?: boolean;
  /** Optional training samples drawn as small dots. */
  dots?: { x: number; y: number }[];
}

const W = 960;
const H = 340;
const M = { left: 40, right: 112, top: 22, bottom: 36 };
const PW = W - M.left - M.right;
const PH = H - M.top - M.bottom;
const PI = Math.PI;

export function WavePlot({
  xs,
  series,
  trainEnd,
  yRange = [-1.6, 1.6],
  ariaLabel,
  className,
  replayKey,
  regionLabels = true,
  dots,
}: WavePlotProps) {
  const clipId = useId();
  const reduce = useReducedMotion();
  const xMax = xs[xs.length - 1];
  const [yMin, yMax] = yRange;

  const sx = (x: number) => M.left + (x / xMax) * PW;
  const sy = (y: number) => M.top + (1 - (y - yMin) / (yMax - yMin)) * PH;

  const paths = useMemo(
    () =>
      series.map((s) => {
        let d = "";
        for (let i = 0; i < xs.length; i++) {
          const v = Math.max(yMin - 1, Math.min(yMax + 1, s.y[i]));
          d += `${i === 0 ? "M" : "L"}${sx(xs[i]).toFixed(1)} ${sy(v).toFixed(1)}`;
        }
        return d;
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [series, xs, yMin, yMax],
  );

  // Direct labels, nudged apart so they never overlap.
  const labels = useMemo(() => {
    const items = series
      .map((s, i) => ({
        text: s.label,
        color: s.color,
        y: sy(Math.max(yMin, Math.min(yMax, s.y[s.y.length - 1]))),
        i,
      }))
      .filter((l) => l.text)
      .sort((a, b) => a.y - b.y);
    for (let k = 1; k < items.length; k++) {
      if (items[k].y - items[k - 1].y < 18) items[k].y = items[k - 1].y + 18;
    }
    return items;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, yMin, yMax]);

  const xTicks = [0, 4 * PI, 8 * PI, 12 * PI].filter((t) => t <= xMax + 1e-6);
  const xTickLabel = (t: number) => (t === 0 ? "0" : `${Math.round(t / PI)}π`);
  const yTicks = [-1, 0, 1];

  return (
    <div className="overflow-x-auto" tabIndex={-1}>
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={ariaLabel}
      className={className}
      style={{ width: "100%", minWidth: "36rem", height: "auto", overflow: "visible" }}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={M.left} y={M.top - 4} width={PW} height={PH + 8} />
        </clipPath>
      </defs>

      <rect
        x={M.left}
        y={M.top}
        width={sx(trainEnd) - M.left}
        height={PH}
        fill="rgb(34 211 238 / 0.07)"
      />

      {yTicks.map((t) => (
        <g key={t}>
          <line
            x1={M.left}
            x2={M.left + PW}
            y1={sy(t)}
            y2={sy(t)}
            stroke="#263249"
            strokeWidth={t === 0 ? 1.2 : 0.8}
          />
          <text x={M.left - 10} y={sy(t) + 4} textAnchor="end" fontSize="14" fill="#94a3b8" fontFamily="var(--font-mono)">
            {t}
          </text>
        </g>
      ))}

      <line
        x1={sx(trainEnd)}
        x2={sx(trainEnd)}
        y1={M.top}
        y2={M.top + PH}
        stroke="#22d3ee"
        strokeWidth={1.2}
        strokeDasharray="4 5"
        opacity={0.8}
      />

      {regionLabels ? (
        <>
          <text x={M.left + 10} y={M.top + 16} fontSize="14" fill="#67e8f9" fontFamily="var(--font-mono)" letterSpacing="1.2">
            TRAINING
          </text>
          <text x={sx(trainEnd) + 10} y={M.top + 16} fontSize="14" fill="#94a3b8" fontFamily="var(--font-mono)" letterSpacing="1.2">
            EXTRAPOLATION
          </text>
        </>
      ) : null}

      {xTicks.map((t) => (
        <text key={t} x={sx(t)} y={H - 10} textAnchor="middle" fontSize="14" fill="#94a3b8" fontFamily="var(--font-mono)">
          {xTickLabel(t)}
        </text>
      ))}

      <g clipPath={`url(#${clipId})`}>
        {dots?.map((d, i) => (
          <circle key={i} cx={sx(d.x)} cy={sy(d.y)} r={2.2} fill="#94a3b8" opacity={0.55} />
        ))}
        {series.map((s, i) => {
          const animated = s.draw && !s.dash && !reduce;
          const common = {
            d: paths[i],
            fill: "none",
            stroke: s.color,
            strokeWidth: s.width ?? 2.5,
            strokeLinecap: "round" as const,
            strokeLinejoin: "round" as const,
            strokeDasharray: s.dash,
          };
          return animated ? (
            <motion.path
              key={`${s.id}-${replayKey ?? ""}`}
              {...common}
              initial={{ pathLength: 0, opacity: 0.4 }}
              animate={{ pathLength: 1, opacity: 1 }}
              transition={{ duration: s.duration ?? 1.4, delay: s.delay ?? 0, ease: [0.45, 0, 0.2, 1] }}
            />
          ) : (
            <motion.path
              key={`${s.id}-${replayKey ?? ""}`}
              {...common}
              initial={reduce ? false : { opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.5, delay: s.delay ?? 0 }}
            />
          );
        })}
      </g>

      {labels.map((l) => (
        <text
          key={l.i}
          x={M.left + PW + 10}
          y={l.y + 4}
          fontSize="15"
          fontWeight={600}
          fill={l.color}
          fontFamily="var(--font-mono)"
        >
          {l.text}
        </text>
      ))}
    </svg>
    </div>
  );
}
