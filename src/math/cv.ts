// Train/validation/test splits, k-fold cross-validation and data leakage through preprocessing.
import { truth } from './bias-variance'
import { ridge } from './l1l2'
import type { Mat, Vec } from './linalg'
import { fitPoly, type Pt } from './ml'
import { mulberry32, randn } from './prob'
import { polyEval } from './regularization'

/** n noisy samples of the true curve with inputs drawn uniformly from [−1, 1]. */
export function makeData(seed: number, n: number, sigma = 0.3): Pt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const x = -1 + 2 * r()
    return { x, y: truth(x) + sigma * randn(r) }
  })
}

/** A seeded random permutation of 0..n−1 (Fisher–Yates). */
export function shuffled(n: number, seed: number) {
  const r = mulberry32(seed)
  const p = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[p[i], p[j]] = [p[j], p[i]]
  }
  return p
}

/** Shuffle once, then cut into train / validation / test by the given fractions (test gets the rest). */
export function splitIdx(n: number, fTrain: number, fVal: number, seed: number) {
  const p = shuffled(n, seed)
  const a = Math.round(n * fTrain)
  const b = Math.min(n, a + Math.round(n * fVal))
  return { train: p.slice(0, a), val: p.slice(a, b), test: p.slice(b) }
}

/** Shuffle once, then deal the indices into k folds whose sizes differ by at most one. */
export function foldsOf(n: number, k: number, seed: number) {
  const p = shuffled(n, seed)
  const out: number[][] = Array.from({ length: k }, () => [])
  const base = Math.floor(n / k)
  const extra = n % k
  let at = 0
  for (let f = 0; f < k; f++) {
    const size = base + (f < extra ? 1 : 0)
    out[f] = p.slice(at, at + size)
    at += size
  }
  return out
}

export const mseOn = (pts: Pt[], idx: number[], th: number[]) => idx.reduce((s, i) => s + (polyEval(th, pts[i].x) - pts[i].y) ** 2, 0) / Math.max(1, idx.length)

/** Fit a degree-d polynomial on the given indices (a tiny ridge term keeps high degrees solvable). */
export const fitOn = (pts: Pt[], idx: number[], deg: number) => fitPoly(idx.map((i) => pts[i]), deg, 1e-8) ?? Array(deg + 1).fill(0)

/** One round of k-fold CV: train on every fold except `i`, score on fold `i`. */
export function cvFold(pts: Pt[], deg: number, folds: number[][], i: number) {
  const trainIdx = folds.flatMap((f, j) => (j === i ? [] : f))
  const th = fitOn(pts, trainIdx, deg)
  return { th, trainIdx, train: mseOn(pts, trainIdx, th), val: mseOn(pts, folds[i], th) }
}

/** k-fold CV: per-fold validation MSE, their mean, and the standard error of that mean. */
export function cvScores(pts: Pt[], deg: number, folds: number[][]) {
  const scores = folds.map((_, i) => cvFold(pts, deg, folds, i).val)
  const k = scores.length
  const mean = scores.reduce((a, b) => a + b, 0) / k
  const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, k - 1))
  return { scores, mean, se: sd / Math.sqrt(k) }
}

/** CV error, training error (fit on all points) and true error on a large fresh test set, for each degree. */
export function cvCurve(pts: Pt[], degrees: number[], folds: number[][], fresh: Pt[]) {
  const all = pts.map((_, i) => i)
  const freshIdx = fresh.map((_, i) => i)
  return degrees.map((d) => {
    const cv = cvScores(pts, d, folds)
    const th = fitOn(pts, all, d)
    return { deg: d, cv: cv.mean, se: cv.se, train: mseOn(pts, all, th), test: mseOn(fresh, freshIdx, th) }
  })
}

/** The degree with the lowest mean CV error, and the simplest degree within one standard error of it. */
export function pickDegree(curve: { deg: number; cv: number; se: number }[]) {
  const best = curve.reduce((b, r) => (r.cv < b.cv ? r : b))
  const oneSE = curve.find((r) => r.cv <= best.cv + best.se)!
  return { best: best.deg, oneSE: oneSE.deg }
}

/* ---------- Leakage: preprocessing fitted on all data versus inside each training fold ---------- */

export type Pipe = { select: number; lambda: number } // select = 0 keeps every feature

const colStats = (X: Mat, idx: number[]) => {
  const p = X[0].length
  const mu = Array.from({ length: p }, (_, j) => idx.reduce((s, i) => s + X[i][j], 0) / idx.length)
  const sd = Array.from({ length: p }, (_, j) => Math.sqrt(idx.reduce((s, i) => s + (X[i][j] - mu[j]) ** 2, 0) / idx.length) || 1)
  return { mu, sd }
}

/** Learn the preprocessing (standardization, then optionally the `select` features most correlated with y) from rows `idx`. */
export function learnPrep(X: Mat, y: Vec, idx: number[], pipe: Pipe) {
  const { mu, sd } = colStats(X, idx)
  let keep = mu.map((_, j) => j)
  if (pipe.select > 0) {
    const ym = idx.reduce((s, i) => s + y[i], 0) / idx.length
    const corr = keep.map((j) => Math.abs(idx.reduce((s, i) => s + ((X[i][j] - mu[j]) / sd[j]) * (y[i] - ym), 0)))
    keep = keep.sort((a, b) => corr[b] - corr[a]).slice(0, pipe.select)
  }
  return { mu, sd, keep }
}
type Prep = ReturnType<typeof learnPrep>
const apply = (row: Vec, pr: Prep) => pr.keep.map((j) => (row[j] - pr.mu[j]) / pr.sd[j])

/** Fit ridge (with an unpenalized intercept) on rows `fitIdx` after preprocessing `pr`, and return a predictor. */
function fitModel(X: Mat, y: Vec, fitIdx: number[], pr: Prep, lambda: number) {
  const Z = fitIdx.map((i) => apply(X[i], pr))
  const zm = Z[0].map((_, j) => Z.reduce((s, z) => s + z[j], 0) / Z.length)
  const ym = fitIdx.reduce((s, i) => s + y[i], 0) / fitIdx.length
  const w = ridge(Z.map((z) => z.map((v, j) => v - zm[j])), fitIdx.map((i) => y[i] - ym), lambda)
  return (row: Vec) => ym + apply(row, pr).reduce((s, v, j) => s + w[j] * (v - zm[j]), 0)
}

/**
 * Mean k-fold CV error of the pipeline. With `leak`, the preprocessing is learned once from ALL rows
 * (so each validation fold has already been seen); without it, it is relearned inside every training fold.
 */
export function pipelineCV(X: Mat, y: Vec, folds: number[][], pipe: Pipe, leak: boolean) {
  const all = X.map((_, i) => i)
  const shared = leak ? learnPrep(X, y, all, pipe) : null
  const errs = folds.map((val, f) => {
    const trainIdx = folds.flatMap((g, j) => (j === f ? [] : g))
    const pr = shared ?? learnPrep(X, y, trainIdx, pipe)
    const predict = fitModel(X, y, trainIdx, pr, pipe.lambda)
    return val.reduce((s, i) => s + (predict(X[i]) - y[i]) ** 2, 0) / val.length
  })
  return errs.reduce((a, b) => a + b, 0) / errs.length
}

/** The honest answer: fit the whole pipeline on all rows, then measure error on fresh data from the same source. */
export function pipelineTrue(X: Mat, y: Vec, pipe: Pipe, Xt: Mat, yt: Vec) {
  const all = X.map((_, i) => i)
  const predict = fitModel(X, y, all, learnPrep(X, y, all, pipe), pipe.lambda)
  return Xt.reduce((s, row, i) => s + (predict(row) - yt[i]) ** 2, 0) / Xt.length
}

/** Scenario "scale": five useful features on wildly different scales. Scenario "select": many pure-noise features and a target unrelated to all of them. */
export function leakData(kind: 'scale' | 'select', seed: number, n: number) {
  const r = mulberry32(seed)
  if (kind === 'scale') {
    const scales = [1, 10, 100, 0.1, 5]
    const w = [1.2, 0.08, -0.006, 6, 0.1]
    const X = Array.from({ length: n }, () => scales.map((s) => s * randn(r)))
    const y = X.map((row) => row.reduce((s, v, j) => s + v * w[j], 0) + 1.5 * randn(r))
    return { X, y }
  }
  const p = 100
  const X = Array.from({ length: n }, () => Array.from({ length: p }, () => randn(r)))
  const y = X.map(() => randn(r))
  return { X, y }
}

export const PIPES: Record<'scale' | 'select', Pipe> = { scale: { select: 0, lambda: 1 }, select: { select: 10, lambda: 0.01 } }

/** One repetition of the leakage experiment: leaky CV estimate, clean CV estimate and the actual error on fresh data. */
export function leakTrial(kind: 'scale' | 'select', seed: number, n = 50, k = 5) {
  const { X, y } = leakData(kind, seed, n)
  const fresh = leakData(kind, seed + 100003, kind === 'select' ? 200 : 400)
  const folds = foldsOf(n, k, seed + 17)
  const pipe = PIPES[kind]
  const baseline = fresh.y.reduce((s, v) => s + v * v, 0) / fresh.y.length // error of always predicting 0, the true mean
  return { leaky: pipelineCV(X, y, folds, pipe, true), clean: pipelineCV(X, y, folds, pipe, false), actual: pipelineTrue(X, y, pipe, fresh.X, fresh.y), baseline }
}
