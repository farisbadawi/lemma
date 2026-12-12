import type { ReactElement } from 'react'
import { META } from '../lessons'
// Line-drawing glyphs for each lesson. They echo the actual figure inside, so the index previews the lesson.
const S = { pathLength: 1, fill: 'none', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const }
const dots = (pts: number[][], r = 2.2) => pts.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={r} fill="currentColor" stroke="none" />)

const T: Record<string, ReactElement> = {
  vectors: (
    <>
      <path {...S} d="M20 54 L70 14 M64 14 L70 14 L68 20" />
      <path {...S} d="M20 54 L100 44 M94 41 L100 44 L95 48" />
      <path {...S} strokeDasharray="3 3" d="M70 14 L66 48" />
    </>
  ),
  derivatives: (
    <>
      <path {...S} d="M8 56 C 40 56, 60 8, 112 8" />
      <path {...S} d="M30 58 L92 6" opacity="0.5" />
      <circle cx="58" cy="35" r="3.5" fill="currentColor" />
    </>
  ),
  'linear-regression': (
    <>
      <path {...S} d="M10 56 L110 10" />
      {dots([[22, 44], [36, 48], [48, 34], [62, 36], [74, 22], [90, 24], [100, 12]])}
      <path {...S} strokeDasharray="2 3" d="M36 48 L36 40 M62 36 L62 29 M90 24 L90 18" />
    </>
  ),
  'gradient-descent': (
    <>
      <ellipse {...S} cx="60" cy="34" rx="50" ry="24" opacity="0.35" />
      <ellipse {...S} cx="60" cy="34" rx="30" ry="14" opacity="0.55" />
      <ellipse {...S} cx="60" cy="34" rx="12" ry="5.5" opacity="0.8" />
      <path {...S} d="M14 16 L38 48 L48 22 L56 42 L60 34" />
    </>
  ),
  'logistic-regression': (
    <>
      <path {...S} d="M6 54 C 50 54, 52 10, 114 10" />
      <path {...S} d="M60 4 V 60" strokeDasharray="3 3" opacity="0.5" />
    </>
  ),
  backprop: (
    <>
      {[[14, 20], [14, 46], [60, 12], [60, 33], [60, 54], [106, 33]].map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r="5" {...S} />
      ))}
      <path {...S} opacity="0.55" d="M19 20 L55 12 M19 20 L55 33 M19 20 L55 54 M19 46 L55 12 M19 46 L55 33 M19 46 L55 54 M65 12 L101 33 M65 33 L101 33 M65 54 L101 33" />
    </>
  ),
  pca: (
    <>
      {dots([[24, 50], [36, 42], [44, 40], [52, 34], [60, 30], [70, 28], [78, 22], [90, 18], [48, 28], [68, 38], [40, 48], [84, 26]], 2)}
      <path {...S} d="M14 56 L106 12" />
      <path {...S} d="M50 22 L68 46" opacity="0.5" />
    </>
  ),
  kmeans: (
    <>
      {dots([[20, 20], [28, 14], [30, 26], [18, 30], [80, 40], [90, 46], [86, 34], [96, 40], [56, 54], [62, 48], [50, 50]], 2)}
      <path {...S} d="M24 18 l4 4 m0 -4 l-4 4 M86 38 l4 4 m0 -4 l-4 4 M54 48 l4 4 m0 -4 l-4 4" strokeWidth="2" />
    </>
  ),
  bayes: (
    <>
      <rect {...S} x="10" y="6" width="100" height="52" opacity="0.4" />
      <rect x="10" y="6" width="14" height="52" fill="currentColor" opacity="0.25" />
      <rect x="10" y="10" width="14" height="44" fill="currentColor" opacity="0.7" />
      <rect x="24" y="48" width="86" height="10" fill="currentColor" opacity="0.4" />
    </>
  ),
  entropy: (
    <>
      {[[14, 40], [34, 20], [54, 34], [74, 48], [94, 44]].map(([x, h], i) => (
        <rect key={i} x={x} y={60 - h} width="12" height={h} fill="currentColor" opacity="0.35" />
      ))}
      <path {...S} d="M20 26 L40 36 L60 22 L80 18 L100 28" />
    </>
  ),
  attention: (
    <>
      {[0, 1, 2, 3].map((i) =>
        [0, 1, 2, 3].map((j) => <rect key={i + '' + j} x={30 + j * 15} y={4 + i * 14} width="13" height="12" rx="1.5" fill="currentColor" opacity={j > i ? 0.06 : [0.8, 0.5, 0.3, 0.45, 0.2, 0.65, 0.35, 0.25][(i + j) % 8]} />),
      )}
    </>
  ),
}

export function Thumb({ id }: { id: string }) {
  return (
    <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      {T[id] ?? <path {...S} d={META[id]?.thumb ?? 'M10 50 L110 14'} />}
    </svg>
  )
}
