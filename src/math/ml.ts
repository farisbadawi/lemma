// Core ML routines: losses, sigmoid/softmax, regression, logistic regression, PCA, k-means, information theory.
import { type Vec, type Mat, covariance, dot, eigSym2, mean, solve, sub, dist } from './linalg'

/* ---------- Numerically stable primitives ---------- */

/** σ(z) = 1/(1+e^{−z}), written in two branches so exp never overflows. */
export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)))

/** log Σ exp(x_i), shifted by the max so the largest exponent is e^0 = 1. */
export function logSumExp(x: Vec) {
  const m = Math.max(...x)
  if (!isFinite(m)) return m
  return m + Math.log(x.reduce((s, xi) => s + Math.exp(xi - m), 0))
}

/** softmax(z/T). Lower T sharpens toward argmax, higher T flattens toward uniform. */
export function softmax(z: Vec, T = 1) {
  const s = z.map((zi) => zi / T)
  const lse = logSumExp(s)
  return s.map((si) => Math.exp(si - lse))
}

/** Naive softmax, kept only to demonstrate overflow in the numerics lesson and tests. */
export const softmaxNaive = (z: Vec) => {
  const e = z.map(Math.exp)
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((ei) => ei / s)
}

/* ---------- Losses ---------- */

export const mse = (yhat: Vec, y: Vec) => yhat.reduce((s, v, i) => s + (v - y[i]) ** 2, 0) / y.length

/** Binary cross-entropy from a logit z (stable form): log(1+e^z) − y z. */
export const bceFromLogit = (z: number, y: number) => Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z)))

export const bce = (p: number, y: number, eps = 1e-12) => -(y * Math.log(Math.max(p, eps)) + (1 - y) * Math.log(Math.max(1 - p, eps)))

/* ---------- Information theory (base-2 by default) ---------- */

const lg = (x: number, base: number) => Math.log(x) / Math.log(base)

/** H(p) = −Σ p log p, with the convention 0 log 0 = 0. */
export const entropy = (p: Vec, base = 2) => -p.reduce((s, pi) => s + (pi > 0 ? pi * lg(pi, base) : 0), 0)

/** H(p, q) = −Σ p log q. Infinite if q assigns zero to an outcome that p considers possible. */
export const crossEntropy = (p: Vec, q: Vec, base = 2) =>
  -p.reduce((s, pi, i) => s + (pi > 0 ? (q[i] > 0 ? pi * lg(q[i], base) : -Infinity) : 0), 0)

/** KL(p‖q) = Σ p log(p/q) = H(p,q) − H(p). Always ≥ 0, zero iff p = q. */
export const kl = (p: Vec, q: Vec, base = 2) =>
  p.reduce((s, pi, i) => s + (pi > 0 ? (q[i] > 0 ? pi * lg(pi / q[i], base) : Infinity) : 0), 0)

export const normalize = (p: Vec) => {
  const s = p.reduce((a, b) => a + b, 0)
  return s === 0 ? p.map(() => 1 / p.length) : p.map((x) => x / s)
}

/* ---------- Linear regression ---------- */

export type Pt = { x: number; y: number }

/** Closed-form least-squares line: w = cov(x,y)/var(x), b = ȳ − w x̄. */
export function fitLine(pts: Pt[]): { w: number; b: number } | null {
  const n = pts.length
  if (n < 2) return null
  const mx = pts.reduce((s, p) => s + p.x, 0) / n
  const my = pts.reduce((s, p) => s + p.y, 0) / n
  let sxy = 0
  let sxx = 0
  for (const p of pts) {
    sxy += (p.x - mx) * (p.y - my)
    sxx += (p.x - mx) ** 2
  }
  if (sxx < 1e-12) return null
  const w = sxy / sxx
  return { w, b: my - w * mx }
}

export const lineMSE = (pts: Pt[], w: number, b: number) => pts.reduce((s, p) => s + (w * p.x + b - p.y) ** 2, 0) / pts.length

/** ∂L/∂w = (2/n) Σ (ŷ−y) x,  ∂L/∂b = (2/n) Σ (ŷ−y). */
export function lineGrad(pts: Pt[], w: number, b: number) {
  let gw = 0
  let gb = 0
  for (const p of pts) {
    const r = w * p.x + b - p.y
    gw += r * p.x
    gb += r
  }
  return { gw: (2 * gw) / pts.length, gb: (2 * gb) / pts.length }
}

/** Polynomial least squares through the normal equation (XᵀX) θ = Xᵀy. Returns coefficients θ0..θd. */
export function fitPoly(pts: Pt[], degree: number, lambda = 0): Vec | null {
  const X = pts.map((p) => Array.from({ length: degree + 1 }, (_, k) => p.x ** k))
  const XtX: Mat = Array.from({ length: degree + 1 }, (_, i) =>
    Array.from({ length: degree + 1 }, (_, j) => X.reduce((s, r) => s + r[i] * r[j], 0) + (i === j && i > 0 ? lambda : 0)),
  )
  const Xty = Array.from({ length: degree + 1 }, (_, i) => X.reduce((s, r, n) => s + r[i] * pts[n].y, 0))
  return solve(XtX, Xty)
}

/* ---------- Logistic regression (2 features) ---------- */

export type LPt = { x: number; y: number; label: 0 | 1 }
export type LParams = { w1: number; w2: number; b: number }

export const logit = (p: LParams, x: number, y: number) => p.w1 * x + p.w2 * y + p.b

export function logisticLoss(pts: LPt[], p: LParams) {
  if (!pts.length) return 0
  return pts.reduce((s, q) => s + bceFromLogit(logit(p, q.x, q.y), q.label), 0) / pts.length
}

/** For BCE with a sigmoid output, ∂L/∂z = σ(z) − y. Then ∂z/∂w1 = x, ∂z/∂w2 = y, ∂z/∂b = 1. */
export function logisticGrad(pts: LPt[], p: LParams): LParams {
  const g = { w1: 0, w2: 0, b: 0 }
  for (const q of pts) {
    const r = sigmoid(logit(p, q.x, q.y)) - q.label
    g.w1 += r * q.x
    g.w2 += r * q.y
    g.b += r
  }
  const n = Math.max(1, pts.length)
  return { w1: g.w1 / n, w2: g.w2 / n, b: g.b / n }
}

/* ---------- PCA (2D) ---------- */

export function pca2(X: Vec[]) {
  const mu = mean(X)
  const C = covariance(X)
  const { values, vectors } = eigSym2(C)
  const total = values[0] + values[1]
  const u = vectors[0]
  const proj = X.map((x) => {
    const t = dot(sub(x, mu), u)
    return [mu[0] + t * u[0], mu[1] + t * u[1]] as Vec
  })
  const reconErr = X.reduce((s, x, i) => s + dist(x, proj[i]) ** 2, 0) / X.length
  return { mu, C, values, vectors, explained: total > 0 ? values[0] / total : 1, proj, reconErr }
}

/* ---------- k-means ---------- */

export function assign(X: Vec[], C: Vec[]): number[] {
  return X.map((x) => {
    let best = 0
    let bd = Infinity
    C.forEach((c, k) => {
      const d = dist(x, c)
      if (d < bd) [bd, best] = [d, k]
    })
    return best
  })
}

/** Move each centroid to the mean of its points. An empty cluster keeps its previous centroid. */
export function updateCentroids(X: Vec[], a: number[], C: Vec[]): Vec[] {
  return C.map((c, k) => {
    const mine = X.filter((_, i) => a[i] === k)
    return mine.length ? mean(mine) : c
  })
}

/** Within-cluster sum of squared distances, the quantity k-means decreases at every step. */
export const inertia = (X: Vec[], a: number[], C: Vec[]) => X.reduce((s, x, i) => s + dist(x, C[a[i]]) ** 2, 0)
