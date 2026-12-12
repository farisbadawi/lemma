// Correlation, confounding, Simpson's paradox and confidence intervals.
import { mulberry32, randn } from './prob'

const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length

/** Pearson correlation: the cosine of the angle between the centred data vectors. NaN if either is constant. */
export function pearson(x: number[], y: number[]) {
  const mx = mean(x)
  const my = mean(y)
  let sxy = 0
  let sxx = 0
  let syy = 0
  for (let i = 0; i < x.length; i++) {
    sxy += (x[i] - mx) * (y[i] - my)
    sxx += (x[i] - mx) ** 2
    syy += (y[i] - my) ** 2
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN
}

/** Least-squares line y = a + b x. */
export function fit(x: number[], y: number[]) {
  const mx = mean(x)
  const my = mean(y)
  let sxy = 0
  let sxx = 0
  for (let i = 0; i < x.length; i++) {
    sxy += (x[i] - mx) * (y[i] - my)
    sxx += (x[i] - mx) ** 2
  }
  const b = sxx > 0 ? sxy / sxx : 0
  return { a: my - b * mx, b }
}

/** Residuals of y after regressing it on z: the part of y that z cannot explain linearly. */
export function residualize(y: number[], z: number[]) {
  const { a, b } = fit(z, y)
  return y.map((v, i) => v - (a + b * z[i]))
}

/** Partial correlation of x and y adjusting for z. */
export const partialCorr = (x: number[], y: number[], z: number[]) => pearson(residualize(x, z), residualize(y, z))

/** Pooled within-group correlation: subtract each group's means, then correlate. */
export function withinCorr(x: number[], y: number[], g: number[]) {
  const ids = [...new Set(g)]
  const mx = new Map<number, number>()
  const my = new Map<number, number>()
  for (const k of ids) {
    const idx = g.map((v, i) => (v === k ? i : -1)).filter((i) => i >= 0)
    mx.set(k, mean(idx.map((i) => x[i])))
    my.set(k, mean(idx.map((i) => y[i])))
  }
  return pearson(
    x.map((v, i) => v - mx.get(g[i])!),
    y.map((v, i) => v - my.get(g[i])!),
  )
}

/** Index of the equal-width temperature band (0..k−1) each value falls into. */
export const bands = (t: number[], k: number, lo: number, hi: number) => t.map((v) => Math.min(k - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * k))))

export const TEMP: [number, number] = [10, 35]

/**
 * Hot days drive both ice-cream sales and drownings. `beta` adds a genuine causal effect of ice cream on drownings
 * (0 means none). Noise is fixed by the seed, so moving beta moves points smoothly.
 */
export function confounded(n: number, beta: number, seed = 12) {
  const r = mulberry32(seed)
  const T: number[] = []
  const ice: number[] = []
  const drown: number[] = []
  for (let i = 0; i < n; i++) {
    const t = TEMP[0] + (TEMP[1] - TEMP[0]) * r()
    const I = 2 + 0.3 * t + 1.2 * randn(r)
    const D = 0.5 + 0.12 * t + 0.7 * randn(r) + beta * (I - 7)
    T.push(t)
    ice.push(I)
    drown.push(D)
  }
  return { T, ice, drown }
}

/* ---------- Simpson's paradox: a treatment's overall success is a weighted average ---------- */

/** Overall success rate when a fraction `hard` of patients are hard cases. */
export const overallRate = (easyRate: number, hardRate: number, hard: number) => (1 - hard) * easyRate + hard * hardRate

/** Kidney-stone study (Charig et al., 1986): success rates for small (easy) and large (hard) stones. */
export const KIDNEY = {
  A: { easy: 81 / 87, hard: 192 / 263, hardShare: 263 / 350 },
  B: { easy: 234 / 270, hard: 55 / 80, hardShare: 80 / 350 },
}

/* ---------- Normal and t distributions ---------- */

/** Standard normal CDF (Abramowitz and Stegun 7.1.26 erf approximation, error below 1.5e-7). */
export function normCdf(z: number) {
  const x = Math.abs(z) / Math.SQRT2
  const t = 1 / (1 + 0.3275911 * x)
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y)
}

function lgamma(z: number): number {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z)
  z -= 1
  let x = c[0]
  for (let i = 1; i < 9; i++) x += c[i] / (z + i)
  const t = z + 7.5
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x)
}

/** Student t density with df degrees of freedom. */
export const tPdf = (t: number, df: number) => Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log(1 + (t * t) / df))

/**
 * Student t CDF. Substituting t = √df · tan φ turns the heavy-tailed integral into
 * K ∫₀^φ cos^(df−1) u du over a finite, smooth range, which Simpson's rule handles to about 1e-9.
 */
export function tCdf(t: number, df: number) {
  const phi = Math.atan(Math.abs(t) / Math.sqrt(df))
  const K = Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / Math.sqrt(Math.PI)
  const N = 200
  const h = phi / N
  const f = (u: number) => Math.cos(u) ** (df - 1)
  let s = f(0) + f(phi)
  for (let i = 1; i < N; i++) s += (i % 2 ? 4 : 2) * f(i * h)
  const half = K * ((s * h) / 3)
  return t >= 0 ? 0.5 + half : 0.5 - half
}

function bisect(f: (x: number) => number, target: number, lo: number, hi: number) {
  for (let i = 0; i < 80; i++) {
    const m = (lo + hi) / 2
    if (f(m) < target) lo = m
    else hi = m
  }
  return (lo + hi) / 2
}
/** z such that P(Z ≤ z) = p. */
export const zQuantile = (p: number) => bisect(normCdf, p, -10, 10)
/** t such that P(T ≤ t) = p, for p above 0.5. */
export const tQuantile = (p: number, df: number) => bisect((x) => tCdf(x, df), p, 0, 1000)

export type CI = { mean: number; s: number; lo: number; hi: number; covers: boolean }

/** Draw `count` samples of size n from Normal(mu, sigma) and build a two-sided interval for each. */
export function drawIntervals(count: number, n: number, level: number, useT: boolean, mu: number, sigma: number, r: () => number): CI[] {
  const crit = useT ? tQuantile(1 - (1 - level) / 2, n - 1) : zQuantile(1 - (1 - level) / 2)
  return Array.from({ length: count }, () => {
    const xs = Array.from({ length: n }, () => mu + sigma * randn(r))
    const m = mean(xs)
    const s = Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (n - 1))
    const half = (crit * s) / Math.sqrt(n)
    return { mean: m, s, lo: m - half, hi: m + half, covers: m - half <= mu && mu <= m + half }
  })
}
