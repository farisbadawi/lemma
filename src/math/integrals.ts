// Riemann sums, numerical integration, and three densities with exact CDFs for the integrals lesson.
import { normalPdf } from './prob'
import { normalCdf } from './randvars'

export type Rule = 'left' | 'mid' | 'right'

/** Riemann sum of f on [a, b] with n equal strips; each strip's height is f at its left end, middle or right end. */
export function riemann(f: (x: number) => number, a: number, b: number, n: number, rule: Rule) {
  const dx = (b - a) / n
  const off = rule === 'left' ? 0 : rule === 'mid' ? 0.5 : 1
  const rects = Array.from({ length: n }, (_, i) => {
    const x0 = a + i * dx
    return { x0, x1: x0 + dx, xs: x0 + off * dx, h: f(x0 + off * dx) }
  })
  return { dx, rects, sum: rects.reduce((s, r) => s + r.h * dx, 0) }
}

/** Accurate area by a fine midpoint sum (plenty for the smooth functions used here). */
export const integrate = (f: (x: number) => number, a: number, b: number, n = 2000) => riemann(f, a, b, n, 'mid').sum

/** Central difference: the slope of F at x. */
export const slope = (F: (x: number) => number, x: number, h = 1e-4) => (F(x + h) - F(x - h)) / (2 * h)

/** Functions for the Riemann-sum figure, each with its exact area on [a, b]. */
export const CURVES = {
  parabola: { f: (x: number) => x * x, a: 0, b: 2, exact: 8 / 3, tex: 'x^2' },
  hill: { f: (x: number) => 1 + Math.sin(x), a: 0, b: 4, exact: 5 - Math.cos(4), tex: '1 + \\sin x' },
  bell: { f: (x: number) => normalPdf(x), a: -3, b: 3, exact: normalCdf(3) - normalCdf(-3), tex: '\\tfrac{1}{\\sqrt{2\\pi}}e^{-x^2/2}' },
}
export type CurveId = keyof typeof CURVES

export type Density = { f: (x: number) => number; F: (x: number) => number; mean: number }

/** Three densities: standard Gaussian shifted by mu, exponential with rate lam, and a two-bump mixture with weight w on the right bump. */
export function density(id: 'gauss' | 'expo' | 'mix', k: number): Density {
  if (id === 'gauss') return { f: (x) => normalPdf(x, k, 1), F: (x) => normalCdf(x, k, 1), mean: k }
  if (id === 'expo') return { f: (x) => (x < 0 ? 0 : k * Math.exp(-k * x)), F: (x) => (x < 0 ? 0 : 1 - Math.exp(-k * x)), mean: 1 / k }
  const [m1, s1, m2, s2] = [-1.5, 0.6, 1.4, 0.8]
  return {
    f: (x) => (1 - k) * normalPdf(x, m1, s1) + k * normalPdf(x, m2, s2),
    F: (x) => (1 - k) * normalCdf(x, m1, s1) + k * normalCdf(x, m2, s2),
    mean: (1 - k) * m1 + k * m2,
  }
}
