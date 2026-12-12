// Lines, slopes and curve transformations for the graphs lesson.

export type Pt = [number, number]

/** Slope rise/run between two points; NaN for a vertical pair (run = 0). */
export const slope = (p: Pt, q: Pt) => (q[0] === p[0] ? NaN : (q[1] - p[1]) / (q[0] - p[0]))

/** The line y = m x + c through two points, or null when they are vertically aligned. */
export function lineThrough(p: Pt, q: Pt): { m: number; c: number } | null {
  const m = slope(p, q)
  return isNaN(m) ? null : { m, c: p[1] - m * p[0] }
}

/** Base curves with a landmark point that makes their movement easy to follow. */
export const BASES = {
  sq: { f: (x: number) => x * x, anchor: [0, 0] as Pt },
  abs: { f: (x: number) => Math.abs(x), anchor: [0, 0] as Pt },
  sqrt: { f: (x: number) => (x < 0 ? NaN : Math.sqrt(x)), anchor: [0, 0] as Pt },
  sin: { f: Math.sin, anchor: [Math.PI / 2, 1] as Pt },
  exp: { f: Math.exp, anchor: [0, 1] as Pt },
}
export type BaseKey = keyof typeof BASES
export type TP = { a: number; b: number; h: number; k: number }

/** y = a·f(b(x − h)) + k. */
export const transform = (f: (x: number) => number, { a, b, h, k }: TP) => (x: number) => a * f(b * (x - h)) + k

/** Where the point (x0, y0) of the original lands: inputs are undone (divide by b, add h), outputs are applied (times a, plus k). */
export const mapPoint = ([x0, y0]: Pt, { a, b, h, k }: TP): Pt => [x0 / b + h, a * y0 + k]

/** Parameters after building the transformation up to stage s ∈ [0, 4]: squeeze by b, shift by h, stretch by a, lift by k. */
export function staged(s: number, t: TP): TP {
  const u = (i: number) => Math.max(0, Math.min(1, s - i))
  return { b: 1 + (t.b - 1) * u(0), h: t.h * u(1), a: 1 + (t.a - 1) * u(2), k: t.k * u(3) }
}
