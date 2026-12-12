// Gaussian mixture models in 2D, fitted by expectation-maximization (EM). Pure functions, unit tested.
import { type Mat, type Vec, det2, eigSym2 } from './linalg'
import { assign, inertia, logSumExp, updateCentroids } from './ml'
import { mulberry32, randn } from './prob'

/** One mixture component: mean μ, covariance Σ (2×2, symmetric positive definite) and mixing weight π. */
export type Comp = { mu: Vec; S: Mat; pi: number }

/** Squared Mahalanobis distance (x − μ)ᵀ Σ⁻¹ (x − μ), using the closed-form 2×2 inverse. */
export function mahal2(x: Vec, mu: Vec, S: Mat) {
  const dx = x[0] - mu[0]
  const dy = x[1] - mu[1]
  return (S[1][1] * dx * dx - 2 * S[0][1] * dx * dy + S[0][0] * dy * dy) / det2(S)
}

/** log N(x | μ, Σ) in 2D: −½ d² − log(2π) − ½ log|Σ|. */
export const logGauss = (x: Vec, mu: Vec, S: Mat) => -0.5 * mahal2(x, mu, S) - Math.log(2 * Math.PI) - 0.5 * Math.log(det2(S))
export const gauss = (x: Vec, mu: Vec, S: Mat) => Math.exp(logGauss(x, mu, S))

/** E step. r_ik = π_k N(x_i | μ_k, Σ_k) / Σ_j π_j N(x_i | μ_j, Σ_j), computed in log space. Also returns the log-likelihood. */
export function eStep(X: Vec[], C: Comp[]): { R: number[][]; ll: number } {
  let ll = 0
  const R = X.map((x) => {
    const lp = C.map((c) => Math.log(c.pi) + logGauss(x, c.mu, c.S))
    const l = logSumExp(lp)
    ll += l
    return lp.map((v) => Math.exp(v - l))
  })
  return { R, ll }
}

/** Responsibilities of a single point (used by the probe in the figure). */
export const resp = (x: Vec, C: Comp[]) => eStep([x], C).R[0]

/** ℓ = Σ_i log Σ_k π_k N(x_i | μ_k, Σ_k). */
export const logLik = (X: Vec[], C: Comp[]) => eStep(X, C).ll

/**
 * M step. N_k = Σ_i r_ik, π_k = N_k / n, μ_k = Σ_i r_ik x_i / N_k, Σ_k = Σ_i r_ik (x_i − μ_k)(x_i − μ_k)ᵀ / N_k.
 * A small ridge `reg` is added to the diagonal so a component that collapses onto one point keeps an invertible Σ.
 * A component with (almost) no responsibility keeps its previous mean and covariance.
 */
export function mStep(X: Vec[], R: number[][], prev: Comp[], reg = 1e-3): Comp[] {
  const n = X.length
  return prev.map((p, k) => {
    const Nk = R.reduce((s, r) => s + r[k], 0)
    if (Nk < 1e-6) return { ...p, pi: Math.max(Nk / n, 1e-12) }
    let mx = 0
    let my = 0
    X.forEach((x, i) => {
      mx += R[i][k] * x[0]
      my += R[i][k] * x[1]
    })
    mx /= Nk
    my /= Nk
    let sxx = 0
    let sxy = 0
    let syy = 0
    X.forEach((x, i) => {
      const dx = x[0] - mx
      const dy = x[1] - my
      sxx += R[i][k] * dx * dx
      sxy += R[i][k] * dx * dy
      syy += R[i][k] * dy * dy
    })
    return { mu: [mx, my], S: [[sxx / Nk + reg, sxy / Nk], [sxy / Nk, syy / Nk + reg]], pi: Nk / n }
  })
}

/** Points on the ellipse {x : (x − μ)ᵀ Σ⁻¹ (x − μ) = c²}: the "c standard deviations" contour of N(μ, Σ). */
export function ellipse(mu: Vec, S: Mat, c: number, n = 72): Vec[] {
  const { values, vectors } = eigSym2(S)
  const a = c * Math.sqrt(Math.max(values[0], 0))
  const b = c * Math.sqrt(Math.max(values[1], 0))
  const [u, v] = vectors
  return Array.from({ length: n + 1 }, (_, i) => {
    const t = (2 * Math.PI * i) / n
    return [mu[0] + a * Math.cos(t) * u[0] + b * Math.sin(t) * v[0], mu[1] + a * Math.cos(t) * u[1] + b * Math.sin(t) * v[1]]
  })
}

/** Components with the given means, identity covariance and equal weights. */
export const initComps = (means: Vec[]): Comp[] => means.map((m) => ({ mu: [...m], S: [[1, 0], [0, 1]], pi: 1 / means.length }))

/** Run EM to convergence. Returns the final parameters, responsibilities and log-likelihood history (one entry per iteration, starting with the initial ℓ). */
export function emRun(X: Vec[], C0: Comp[], maxIt = 300, tol = 1e-7) {
  let C = C0
  let { R, ll } = eStep(X, C)
  const hist = [ll]
  for (let t = 0; t < maxIt; t++) {
    C = mStep(X, R, C)
    const e = eStep(X, C)
    R = e.R
    hist.push(e.ll)
    if (Math.abs(e.ll - ll) < tol * Math.max(1, Math.abs(ll))) {
      ll = e.ll
      break
    }
    ll = e.ll
  }
  return { C, R, ll, hist }
}

/** k-means to convergence from the given centroids (for the hard-versus-soft comparison). */
export function kmeansRun(X: Vec[], C0: Vec[]) {
  let C = C0
  let a = assign(X, C)
  for (let t = 0; t < 200; t++) {
    C = updateCentroids(X, a, C)
    const a2 = assign(X, C)
    const same = a2.every((v, i) => v === a[i])
    a = a2
    if (same) break
  }
  return { C, a, J: inertia(X, a, C) }
}

/** k distinct data points chosen with a seeded shuffle. */
export function pickPoints(X: Vec[], k: number, seed: number): Vec[] {
  const r = mulberry32(seed)
  const idx = X.map((_, i) => i)
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
  }
  return idx.slice(0, k).map((i) => [...X[i]])
}

/** Best of several seeded starts: k-means by lowest inertia, EM by highest log-likelihood. */
export function bestKmeans(X: Vec[], k: number, tries = 8) {
  let best = kmeansRun(X, pickPoints(X, k, 1))
  for (let s = 2; s <= tries; s++) {
    const r = kmeansRun(X, pickPoints(X, k, s))
    if (r.J < best.J - 1e-9) best = r
  }
  return best
}
export function bestEM(X: Vec[], k: number, tries = 8) {
  let best = emRun(X, initComps(pickPoints(X, k, 1)))
  for (let s = 2; s <= tries; s++) {
    const r = emRun(X, initComps(pickPoints(X, k, s)))
    if (r.ll > best.ll + 1e-9) best = r
  }
  return best
}

/* ---------- Seeded datasets ---------- */

const r2 = (v: number) => +v.toFixed(2)
/** n points from N(c, L Lᵀ): x = c + L z with z standard normal. */
function blob(r: () => number, c: Vec, L: Mat, n: number): Vec[] {
  return Array.from({ length: n }, () => {
    const z = [randn(r), randn(r)]
    return [r2(c[0] + L[0][0] * z[0] + L[0][1] * z[1]), r2(c[1] + L[1][0] * z[0] + L[1][1] * z[1])]
  })
}

/** Three clusters with different shapes and sizes (Figure 1). Returns points and the true cluster of each. */
export function threeClusters(seed = 7): { X: Vec[]; y: number[] } {
  const r = mulberry32(seed)
  const A = blob(r, [-1.9, -0.7], [[0.95, 0], [0.65, 0.42]], 40)
  const B = blob(r, [2.0, -1.2], [[0.55, 0], [0, 0.55]], 28)
  const C = blob(r, [0.7, 1.7], [[0.85, 0], [0, 0.32]], 22)
  return { X: [...A, ...B, ...C], y: [...A.map(() => 0), ...B.map(() => 1), ...C.map(() => 2)] }
}

export type TwoId = 'round' | 'stretched' | 'unequal'
/** Two-cluster datasets for the k-means versus GMM comparison (Figure 2). */
export function twoClusters(id: TwoId): { X: Vec[]; y: number[] } {
  const r = mulberry32(id === 'round' ? 11 : id === 'stretched' ? 12 : 13)
  let A: Vec[]
  let B: Vec[]
  if (id === 'round') {
    A = blob(r, [-1.7, 0], [[0.6, 0], [0, 0.6]], 35)
    B = blob(r, [1.7, 0.2], [[0.6, 0], [0, 0.6]], 35)
  } else if (id === 'stretched') {
    A = blob(r, [0, 0.9], [[1.7, 0], [0, 0.2]], 40)
    B = blob(r, [0, -0.9], [[1.7, 0], [0, 0.2]], 40)
  } else {
    A = blob(r, [-1.3, 0], [[1.15, 0], [0, 1.15]], 60)
    B = blob(r, [1.9, 0.3], [[0.3, 0], [0, 0.3]], 15)
  }
  return { X: [...A, ...B], y: [...A.map(() => 0), ...B.map(() => 1)] }
}

/** Fraction of points whose label matches the truth, for two clusters (labels are only defined up to swapping). */
export function agreement2(a: number[], y: number[]) {
  const same = a.filter((v, i) => v === y[i]).length / a.length
  return Math.max(same, 1 - same)
}
