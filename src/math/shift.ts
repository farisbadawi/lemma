// Distribution shift: the maths behind the lesson's three figures.
//  1. Covariate shift: a line fitted under one input density and judged under another.
//  2. Label shift: per-class behaviour stays fixed, the class mix moves, and the prior correction repairs the probabilities.
//  3. Importance weights: density ratios, weighted least squares and the effective sample size.
import { mulberry32, normalPdf, randn } from './prob'

/** A Normal input density: its centre and its width (standard deviation). */
export type Gauss = { mu: number; sigma: number }
export type Line = { slope: number; intercept: number }

/** Standard normal cumulative probability (Abramowitz and Stegun 26.2.17, error below 1e-7). */
export function Phi(z: number) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z))
  const poly = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
  const tail = normalPdf(z) * poly
  return z >= 0 ? 1 - tail : tail
}
export const sig = (z: number) => 1 / (1 + Math.exp(-z))
export const logit = (p: number) => Math.log(p / (1 - p))

/* ---------- Covariate shift: the inputs move, the rule does not ---------- */

/** The true rule of Figures 1 and 3. It never changes: only the inputs it is asked about do. */
export const truth = (x: number) => 0.5 + 0.12 * x * x
/** Where the training inputs sit in Figures 1 and 3. */
export const TRAIN: Gauss = { mu: 4, sigma: 1.3 }
/** How many training examples the figures draw, and how noisy their outputs are. */
export const N_TRAIN = 60
export const NOISE = 0.7
export const lineAt = (l: Line, x: number) => l.slope * x + l.intercept

/** n noisy training examples: inputs drawn from `g`, outputs from the true rule plus Normal noise. Seeded. */
export function sampleTraining(n: number, seed: number, g: Gauss = TRAIN, noise = NOISE, f: (x: number) => number = truth) {
  const r = mulberry32(seed)
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const xi = g.mu + g.sigma * randn(r)
    x.push(xi)
    y.push(f(xi) + noise * randn(r))
  }
  return { x, y }
}

/**
 * Least-squares line, optionally weighted: minimises sum_i w_i (y_i - slope x_i - intercept)^2.
 * Without weights every example counts once.
 */
export function fitLineW(x: number[], y: number[], w?: number[]): Line {
  let sw = 0
  let sx = 0
  let sy = 0
  for (let i = 0; i < x.length; i++) {
    const k = w ? w[i] : 1
    sw += k
    sx += k * x[i]
    sy += k * y[i]
  }
  if (!(sw > 0)) return { slope: 0, intercept: 0 }
  const mx = sx / sw
  const my = sy / sw
  let sxx = 0
  let sxy = 0
  for (let i = 0; i < x.length; i++) {
    const k = w ? w[i] : 1
    sxx += k * (x[i] - mx) ** 2
    sxy += k * (x[i] - mx) * (y[i] - my)
  }
  // All the weight on one input: no slope can be learned, so fall back to a flat line through it.
  const slope = sxx > 1e-12 * sw ? sxy / sxx : 0
  return { slope, intercept: my - slope * mx }
}

/** Average of f(x) when x is drawn from the Normal density g (trapezoid rule over 7 widths each side). */
export function gaussAvg(f: (x: number) => number, g: Gauss, n = 600) {
  const lo = g.mu - 7 * g.sigma
  const h = (14 * g.sigma) / n
  let s = 0
  for (let i = 0; i <= n; i++) {
    const x = lo + i * h
    s += (i === 0 || i === n ? 0.5 : 1) * normalPdf(x, g.mu, g.sigma) * f(x)
  }
  return s * h
}

/** Average squared gap between a line and the true rule over inputs drawn from g. */
export const avgSqError = (l: Line, g: Gauss, f: (x: number) => number = truth) => gaussAvg((x) => (lineAt(l, x) - f(x)) ** 2, g)

/** Importance weight of one input: deployment density over training density, computed in logs so far tails stay finite. */
export function densityRatio(x: number, deploy: Gauss, train: Gauss) {
  const zd = (x - deploy.mu) / deploy.sigma
  const zt = (x - train.mu) / train.sigma
  return Math.exp(Math.log(train.sigma / deploy.sigma) - 0.5 * zd * zd + 0.5 * zt * zt)
}
export const importanceWeights = (xs: number[], deploy: Gauss, train: Gauss) => xs.map((x) => densityRatio(x, deploy, train))

/** Each weight as a share of the total (they sum to 1). */
export function weightShares(w: number[]) {
  const s = w.reduce((a, b) => a + b, 0)
  return w.map((v) => (s > 0 ? v / s : 1 / w.length))
}

/** Kish effective sample size: (sum w)^2 / sum w^2. Equals n for equal weights and 1 when one example holds all the weight. */
export function effectiveSize(w: number[]) {
  let s = 0
  let s2 = 0
  for (const v of w) {
    s += v
    s2 += v * v
  }
  return s2 > 0 ? (s * s) / s2 : 0
}

/** Weighted average: sum w_i v_i / sum w_i. */
export function weightedMean(values: number[], w: number[]) {
  let s = 0
  let sw = 0
  for (let i = 0; i < values.length; i++) {
    s += w[i] * values[i]
    sw += w[i]
  }
  return s / sw
}

/** Share of inputs drawn from g that fall outside the interval [lo, hi]. */
export const massOutside = (g: Gauss, lo: number, hi: number) => 1 - (Phi((hi - g.mu) / g.sigma) - Phi((lo - g.mu) / g.sigma))

/* ---------- Label shift: the class mix moves, each class looks the same ---------- */
// Scores: actual positives score Normal(+d/2, 1), actual negatives Normal(-d/2, 1). That never changes.

export type CM = { tp: number; fp: number; fn: number; tn: number }

/**
 * The probability a model states at score z if it learned where a share `pi` of cases were positive.
 * This is Bayes' rule for the two Normal score piles: log odds = d z + log(pi / (1 - pi)).
 */
export const statedProb = (z: number, d: number, pi: number) => sig(d * z + logit(pi))
/** The score at which that stated probability equals p. */
export const scoreAt = (p: number, d: number, pi: number) => (logit(p) - logit(pi)) / d

/** Within-class rates for "flag when the score is at or above the threshold". Neither depends on the class mix. */
export function classRates(threshold: number, d: number) {
  return { recall: 1 - Phi(threshold - d / 2), fpr: 1 - Phi(threshold + d / 2) }
}

/** Expected confusion counts among n cases when a share `pi` of them is positive. Each class keeps its exact size. */
export function mixCounts(pi: number, recall: number, fpr: number, n = 1000): CM {
  const pos = Math.round(n * pi)
  const neg = n - pos
  const tp = Math.round(pos * recall)
  const fp = Math.round(neg * fpr)
  return { tp, fp, fn: pos - tp, tn: neg - fp }
}

export function mixRates({ tp, fp, fn, tn }: CM) {
  const n = tp + fp + fn + tn
  return {
    precision: tp + fp ? tp / (tp + fp) : NaN,
    recall: tp + fn ? tp / (tp + fn) : NaN,
    fpr: fp + tn ? fp / (fp + tn) : NaN,
    accuracy: (tp + tn) / n,
  }
}

/** Overall error as a mixture: each group's error rate weighted by that group's share of the cases. */
export const mixtureError = (shares: number[], errors: number[]) => shares.reduce((s, q, i) => s + q * errors[i], 0)

/**
 * Prior correction under label shift. Multiply the stated odds by (new class odds) / (old class odds),
 * then turn the odds back into a probability.
 */
export function priorCorrect(p: number, piTrain: number, piDeploy: number) {
  return sig(logit(p) + logit(piDeploy) - logit(piTrain))
}

/**
 * Calibration gap at deployment: the average of |stated probability - true probability| over the cases
 * that turn up when a share `piDeploy` is positive. Zero means the stated numbers can be taken at face value.
 */
export function calibrationGap(d: number, piTrain: number, piDeploy: number, corrected = false, n = 1600) {
  const lo = -d / 2 - 8
  const h = (d + 16) / n
  let s = 0
  for (let i = 0; i <= n; i++) {
    const z = lo + i * h
    const dens = piDeploy * normalPdf(z, d / 2) + (1 - piDeploy) * normalPdf(z, -d / 2)
    const raw = statedProb(z, d, piTrain)
    const stated = corrected ? priorCorrect(raw, piTrain, piDeploy) : raw
    s += (i === 0 || i === n ? 0.5 : 1) * dens * Math.abs(stated - statedProb(z, d, piDeploy))
  }
  return s * h
}
