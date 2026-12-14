// Preparing messy data: summaries, filling gaps, encoding categories, clipping and scaling.
// Every number in the lesson's figures comes from these pure functions.
import { solve } from './linalg'
import { mulberry32, randn } from './prob'

/* ---------------- Summaries ---------------- */

export const sum = (v: number[]) => v.reduce((a, b) => a + b, 0)
export const mean = (v: number[]) => sum(v) / v.length

/** Variance as the average squared distance from the mean (divide by n, not n - 1). */
export function variance(v: number[]) {
  const m = mean(v)
  return v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length
}
export const std = (v: number[]) => Math.sqrt(variance(v))

/** Quantile by linear interpolation between sorted values: q = 0.5 is the median. */
export function quantile(v: number[], q: number) {
  const s = [...v].sort((a, b) => a - b)
  const pos = Math.max(0, Math.min(1, q)) * (s.length - 1)
  const lo = Math.floor(pos)
  const hi = Math.min(lo + 1, s.length - 1)
  return s[lo] + (pos - lo) * (s[hi] - s[lo])
}
export const median = (v: number[]) => quantile(v, 0.5)
/** Interquartile range: the width of the middle half of the values. */
export const iqr = (v: number[]) => quantile(v, 0.75) - quantile(v, 0.25)

export type Line = { slope: number; intercept: number }

/** Least squares line y = slope * x + intercept. A flat line when x has no spread. */
export function lineFit(x: number[], y: number[]): Line {
  const mx = mean(x)
  const my = mean(y)
  const sxx = x.reduce((s, a) => s + (a - mx) ** 2, 0)
  const sxy = x.reduce((s, a, i) => s + (a - mx) * (y[i] - my), 0)
  const slope = sxx > 1e-12 ? sxy / sxx : 0
  return { slope, intercept: my - slope * mx }
}

/** Correlation between two columns, from -1 to 1. Zero when either column has no spread. */
export function corr(x: number[], y: number[]) {
  const mx = mean(x)
  const my = mean(y)
  const sxx = x.reduce((s, a) => s + (a - mx) ** 2, 0)
  const syy = y.reduce((s, a) => s + (a - my) ** 2, 0)
  const sxy = x.reduce((s, a, i) => s + (a - mx) * (y[i] - my), 0)
  return sxx > 1e-12 && syy > 1e-12 ? sxy / Math.sqrt(sxx * syy) : 0
}

/* ---------------- Figure 1: missing values ---------------- */

export type Survey = { x: number[]; y: number[] }

/** A small survey: x is years of experience (always answered), y is income in thousands (sometimes blank). */
export function makeSurvey(seed: number, n = 40): Survey {
  const r = mulberry32(seed)
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const xi = +(1 + 19 * r()).toFixed(1)
    x.push(xi)
    y.push(+(28 + 3 * xi + 9 * randn(r)).toFixed(1))
  }
  return { x, y }
}

/**
 * Which rows lose their value. Exactly round(share * n) rows go missing.
 * At random: every row is equally likely. Not at random: rows with larger values are much more likely to go missing.
 * Each row keeps one fixed random key per seed, so raising the share only ever adds rows to the missing set.
 */
export function missingMask(y: number[], share: number, notAtRandom: boolean, seed: number): boolean[] {
  const n = y.length
  const k = Math.max(0, Math.min(n, Math.round(share * n)))
  const r = mulberry32(seed * 7919 + 13)
  const key = y.map(() => r())
  const rank: number[] = new Array(n).fill(0)
  y.map((_, i) => i)
    .sort((a, b) => y[a] - y[b])
    .forEach((i, p) => (rank[i] = n > 1 ? p / (n - 1) : 0))
  const score = y.map((_, i) => (notAtRandom ? 0.7 * rank[i] + 0.3 * key[i] : key[i]))
  const miss: boolean[] = new Array(n).fill(false)
  y.map((_, i) => i)
    .sort((a, b) => score[b] - score[a])
    .slice(0, k)
    .forEach((i) => (miss[i] = true))
  return miss
}

export type Strategy = 'drop' | 'mean' | 'median' | 'line'
export type Filled = { x: number[]; y: number[]; filled: boolean[] }

/**
 * Handle the gaps in y. 'drop' removes the rows. 'mean' and 'median' put one value, computed from the
 * observed rows, in every gap. 'line' fits y on x using the complete rows and reads each gap off that line.
 */
export function fillGaps(x: number[], y: number[], miss: boolean[], how: Strategy): Filled {
  const ox = x.filter((_, i) => !miss[i])
  const oy = y.filter((_, i) => !miss[i])
  if (how === 'drop' || oy.length === 0) return { x: ox, y: oy, filled: ox.map(() => false) }
  const line = lineFit(ox, oy)
  const one = how === 'median' ? median(oy) : mean(oy)
  return {
    x: [...x],
    y: y.map((v, i) => (!miss[i] ? v : how === 'line' ? line.intercept + line.slope * x[i] : one)),
    filled: [...miss],
  }
}

/** The four numbers Figure 1 compares against the truth. */
export function describe(x: number[], y: number[]) {
  const l = lineFit(x, y)
  return { mean: mean(y), sd: std(y), corr: corr(x, y), slope: l.slope, intercept: l.intercept }
}

/* ---------------- Figure 2: encoding categories ---------------- */

/** Least squares weights for a table X (one row per example) from the normal equations (XᵀX) w = Xᵀy. */
export function leastSquares(X: number[][], y: number[]): number[] | null {
  const p = X[0].length
  const A = Array.from({ length: p }, (_, a) => Array.from({ length: p }, (_, b) => X.reduce((s, r) => s + r[a] * r[b], 0)))
  const g = Array.from({ length: p }, (_, a) => X.reduce((s, r, i) => s + r[a] * y[i], 0))
  return solve(A, g)
}

/** One indicator per category: a row of zeros with a single 1 in the category's own column. */
export const oneHot = (cat: number, k: number) => Array.from({ length: k }, (_, j) => (j === cat ? 1 : 0))

export type Rows = { cats: number[]; ys: number[] }

/** Rows for each category: its average plus fixed offsets. The offsets must sum to zero so the average is exact. */
export function rowsFrom(means: number[], offsets: number[][]): Rows {
  const cats: number[] = []
  const ys: number[] = []
  means.forEach((m, c) =>
    offsets[c].forEach((o) => {
      cats.push(c)
      ys.push(m + o)
    }),
  )
  return { cats, ys }
}

/** Seeded offsets for each category, shifted so that each category's offsets sum to exactly zero. */
export function centredOffsets(seed: number, k: number, perCat: number, sd: number): number[][] {
  const r = mulberry32(seed)
  return Array.from({ length: k }, () => {
    const raw = Array.from({ length: perCat }, () => sd * randn(r))
    const m = mean(raw)
    return raw.map((v) => v - m)
  })
}

export const catMeans = ({ cats, ys }: Rows, k: number) => Array.from({ length: k }, (_, c) => mean(ys.filter((_, i) => cats[i] === c)))

export type EncFit = {
  weights: number[]
  preds: number[] // the model's prediction for each category
  gapMse: number // mean squared gap between a row's prediction and its category's average
}

const gapMse = (rows: Rows, preds: number[], k: number) => {
  const m = catMeans(rows, k)
  return mean(rows.cats.map((c) => (preds[c] - m[c]) ** 2))
}

/** Linear model on integer codes: prediction = weight * code + bias. codes[c] is the integer given to category c. */
export function integerFit(rows: Rows, codes: number[]): EncFit {
  const w = leastSquares(rows.cats.map((c) => [codes[c], 1]), rows.ys) ?? [0, mean(rows.ys)]
  const preds = codes.map((c) => w[0] * c + w[1])
  return { weights: w, preds, gapMse: gapMse(rows, preds, codes.length) }
}

/** Linear model on indicators: prediction = the weight of the row's own category. */
export function indicatorFit(rows: Rows, k: number): EncFit {
  const w = leastSquares(rows.cats.map((c) => oneHot(c, k)), rows.ys) ?? new Array(k).fill(mean(rows.ys))
  return { weights: w, preds: [...w], gapMse: gapMse(rows, w, k) }
}

/**
 * Three equally sized categories on codes 1, 2, 3: the line must predict the middle one exactly halfway
 * between the outer two. Its mean squared gap is (2/9) * d², where d is how far the middle average sits from halfway.
 */
export function equalSpacingGap(first: number, middle: number, last: number) {
  const d = middle - (first + last) / 2
  return (2 / 9) * d * d
}

/* ---------------- Figure 3: skew, outliers and scale ---------------- */

/** Right-skewed positive values (log-normal), like delivery times in minutes. */
export function makeSkewed(seed: number, n = 40, mid = 30, sigma = 0.45): number[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => +(mid * Math.exp(sigma * randn(r))).toFixed(1))
}

/** Pull every value above the pct-th percentile down to that percentile. pct = 100 changes nothing. */
export function clipAbove(v: number[], pct: number): number[] {
  if (pct >= 100) return [...v]
  const cap = quantile(v, pct / 100)
  return v.map((a) => Math.min(a, cap))
}

/** The preparation used in Figure 3: clip first (in the original units), then optionally take log base 10. */
export function prepare(v: number[], opts: { clipPct: number; log: boolean }): number[] {
  const c = clipAbove(v, opts.clipPct)
  return opts.log ? c.map((a) => Math.log10(a)) : c
}

export type Scaler = { centre: number; scale: number }
/** Standard scaling: centre on the mean, divide by the standard deviation. */
export const standardScaler = (v: number[]): Scaler => ({ centre: mean(v), scale: std(v) })
/** Robust scaling: centre on the median, divide by the interquartile range. */
export const robustScaler = (v: number[]): Scaler => ({ centre: median(v), scale: iqr(v) })
/** Apply a scaler that was fitted elsewhere (for example on the training rows) to any values. */
export const applyScaler = (v: number[], s: Scaler) => v.map((a) => (s.scale > 1e-12 ? (a - s.centre) / s.scale : 0))

export const summarise = (v: number[]) => ({ mean: mean(v), median: median(v), sd: std(v), iqr: iqr(v) })

/** Counts in equal-width bins over [lo, hi]. The top edge belongs to the last bin; values outside are ignored. */
export function histogram(v: number[], lo: number, hi: number, bins: number): number[] {
  const out: number[] = new Array(bins).fill(0)
  const w = (hi - lo) / bins
  for (const a of v) {
    if (a < lo || a > hi) continue
    out[Math.min(bins - 1, Math.floor((a - lo) / w))]++
  }
  return out
}
