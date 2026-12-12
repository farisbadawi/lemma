// L1 and L2 regularization: constrained optima in 2-D, ridge in closed form, lasso by coordinate descent.
import { eigSym2, solve, type Mat, type Vec } from './linalg'
import { mulberry32, randn } from './prob'

/* ---------- 2-D geometry: a quadratic loss bowl and a budget region ---------- */

/** Bowl-shaped loss q(w) = (w − c)ᵀ A (w − c), lowest at the least-squares point c. A is symmetric positive definite. */
export function quad(A: Mat, c: Vec, w: Vec) {
  const d0 = w[0] - c[0]
  const d1 = w[1] - c[1]
  return A[0][0] * d0 * d0 + 2 * A[0][1] * d0 * d1 + A[1][1] * d1 * d1
}

/** Points on the ellipse q(w) = level, for drawing contours. */
export function ellipse(A: Mat, c: Vec, level: number, n = 120): Vec[] {
  const { values, vectors } = eigSym2(A)
  const r0 = Math.sqrt(Math.max(level, 0) / values[0])
  const r1 = Math.sqrt(Math.max(level, 0) / values[1])
  return Array.from({ length: n + 1 }, (_, i) => {
    const t = (2 * Math.PI * i) / n
    const a = r0 * Math.cos(t)
    const b = r1 * Math.sin(t)
    return [c[0] + a * vectors[0][0] + b * vectors[1][0], c[1] + a * vectors[0][1] + b * vectors[1][1]]
  })
}

/** Minimize q over the L2 ball ‖w‖₂ ≤ t. Outside the ball, w(μ) = (A + μI)⁻¹ A c with μ ≥ 0 chosen so ‖w‖₂ = t. */
export function constrainedL2(A: Mat, c: Vec, t: number): Vec {
  if (Math.hypot(c[0], c[1]) <= t) return [...c]
  const Ac = [A[0][0] * c[0] + A[0][1] * c[1], A[1][0] * c[0] + A[1][1] * c[1]]
  const at = (mu: number) => solve([[A[0][0] + mu, A[0][1]], [A[1][0], A[1][1] + mu]], Ac)!
  let lo = 0
  let hi = 1
  while (Math.hypot(...at(hi)) > t) hi *= 2
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2
    if (Math.hypot(...at(mid)) > t) lo = mid
    else hi = mid
  }
  return at(hi)
}

/** Minimize q over the L1 diamond |w₁| + |w₂| ≤ t by checking each of its four edges exactly (a 1-D quadratic per edge). */
export function constrainedL1(A: Mat, c: Vec, t: number): Vec {
  if (Math.abs(c[0]) + Math.abs(c[1]) <= t) return [...c]
  const V: Vec[] = [[t, 0], [0, t], [-t, 0], [0, -t]]
  let best: Vec = V[0]
  let bq = Infinity
  for (let e = 0; e < 4; e++) {
    const a = V[e]
    const d = [V[(e + 1) % 4][0] - a[0], V[(e + 1) % 4][1] - a[1]]
    const g = [a[0] - c[0], a[1] - c[1]]
    const Ad = [A[0][0] * d[0] + A[0][1] * d[1], A[1][0] * d[0] + A[1][1] * d[1]]
    const s = Math.max(0, Math.min(1, -(Ad[0] * g[0] + Ad[1] * g[1]) / (Ad[0] * d[0] + Ad[1] * d[1])))
    const w = [a[0] + s * d[0], a[1] + s * d[1]] // s = 0 or 1 lands exactly on a corner, so one weight is exactly 0
    const q = quad(A, c, w)
    if (q < bq) (bq = q), (best = w)
  }
  return best
}

/* ---------- Penalized regression with standardized features ---------- */

/** S(z, λ) = sign(z)·max(|z| − λ, 0): move z toward 0 by λ, stopping at 0. */
export const softThreshold = (z: number, lam: number) => (z > lam ? z - lam : z < -lam ? z + lam : 0)

/** Ridge: minimize (1/2n)‖y − Xw‖² + (λ/2)‖w‖², solved as (XᵀX/n + λI) w = Xᵀy/n. */
export function ridge(X: Mat, y: Vec, lam: number): Vec {
  const n = X.length
  const p = X[0].length
  const C = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => X.reduce((s, r) => s + r[i] * r[j], 0) / n + (i === j ? lam : 0)))
  const r = Array.from({ length: p }, (_, j) => X.reduce((s, row, i) => s + row[j] * y[i], 0) / n)
  return solve(C, r) ?? Array(p).fill(0)
}

/**
 * Lasso: minimize (1/2n)‖y − Xw‖² + λ‖w‖₁ by cyclic coordinate descent.
 * Each update sets w_j = S(ρ_j, λ) / (x_jᵀx_j/n), where ρ_j = (1/n) x_jᵀ(residual with w_j's own contribution added back).
 */
export function lasso(X: Mat, y: Vec, lam: number, w0?: Vec, maxIter = 2000, tol = 1e-10): { w: Vec; iters: number } {
  const n = X.length
  const p = X[0].length
  const w = w0 ? [...w0] : Array(p).fill(0)
  const r = y.map((yi, i) => yi - X[i].reduce((s, x, j) => s + x * w[j], 0))
  const z = Array.from({ length: p }, (_, j) => X.reduce((s, row) => s + row[j] * row[j], 0) / n)
  let it = 0
  for (; it < maxIter; it++) {
    let delta = 0
    for (let j = 0; j < p; j++) {
      let rho = 0
      for (let i = 0; i < n; i++) rho += X[i][j] * (r[i] + X[i][j] * w[j])
      rho /= n
      const nw = softThreshold(rho, lam) / z[j]
      const dw = nw - w[j]
      if (dw !== 0) {
        for (let i = 0; i < n; i++) r[i] -= X[i][j] * dw
        w[j] = nw
        delta = Math.max(delta, Math.abs(dw))
      }
    }
    if (delta < tol) break
  }
  return { w, iters: it + 1 }
}

/** The smallest λ at which the lasso sets every weight to zero: max_j |x_jᵀy| / n. */
export const lambdaMax = (X: Mat, y: Vec) => Math.max(...X[0].map((_, j) => Math.abs(X.reduce((s, r, i) => s + r[j] * y[i], 0)) / X.length))

export const FEATURES = ['size', 'rooms', 'age', 'distance', 'noise'] as const
export const TRUE_W = [2, 0.8, -1.5, 0, 0]

/**
 * A synthetic regression with known true weights. "rooms" is strongly correlated with "size";
 * "distance" and "noise" do not affect y at all. Columns are standardized and y is centred, so no intercept is needed.
 */
export function makeRegression(seed = 4, n = 40, noise = 1) {
  const r = mulberry32(seed)
  const raw = Array.from({ length: n }, () => {
    const size = randn(r)
    const rooms = 0.85 * size + 0.53 * randn(r)
    return [size, rooms, randn(r), randn(r), randn(r)]
  })
  const p = raw[0].length
  const mu = Array.from({ length: p }, (_, j) => raw.reduce((s, x) => s + x[j], 0) / n)
  const sd = Array.from({ length: p }, (_, j) => Math.sqrt(raw.reduce((s, x) => s + (x[j] - mu[j]) ** 2, 0) / n))
  const X = raw.map((x) => x.map((v, j) => (v - mu[j]) / sd[j]))
  const y0 = X.map((x) => x.reduce((s, v, j) => s + v * TRUE_W[j], 0) + noise * randn(r))
  const ym = y0.reduce((a, b) => a + b, 0) / n
  return { X, y: y0.map((v) => v - ym) }
}

/** Ridge and lasso coefficients along a grid of λ (lasso warm-started from the previous λ). */
export function paths(X: Mat, y: Vec, lams: number[]) {
  const ridgeW = lams.map((l) => ridge(X, y, l))
  const lassoW: Vec[] = []
  let w: Vec | undefined
  for (const l of lams) {
    w = lasso(X, y, l, w).w
    lassoW.push(w)
  }
  return { ridge: ridgeW, lasso: lassoW }
}
