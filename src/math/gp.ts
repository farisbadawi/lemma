// Gaussian process regression in 1D with an RBF kernel. Pure functions, unit tested.
import { mulberry32, randn } from './prob'

export type Hyp = { ell: number; sf2: number; sn: number } // length-scale ℓ, signal variance σ_f², noise standard deviation σ_n
export type Obs = { x: number; y: number }

/** RBF (squared-exponential) kernel: k(x, x') = σ_f² exp(−(x − x')² / (2ℓ²)). */
export const rbf = (a: number, b: number, h: Pick<Hyp, 'ell' | 'sf2'>) => h.sf2 * Math.exp(-((a - b) ** 2) / (2 * h.ell * h.ell))

/** Matrix K with K_ij = k(a_i, b_j). */
export const kernelMatrix = (a: number[], b: number[], h: Pick<Hyp, 'ell' | 'sf2'>) => a.map((ai) => b.map((bj) => rbf(ai, bj, h)))

/** Cholesky factor L (lower triangular, L Lᵀ = A) of a symmetric positive definite matrix. Tiny negative pivots from rounding are clamped. */
export function cholesky(A: number[][]): number[][] {
  const n = A.length
  const L = A.map(() => new Array(n).fill(0))
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i][j]
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j]
    }
  return L
}

/** Solve L x = b (forward substitution) and Lᵀ x = b (back substitution). */
export function fwd(L: number[][], b: number[]) {
  const x: number[] = []
  for (let i = 0; i < b.length; i++) {
    let s = b[i]
    for (let k = 0; k < i; k++) s -= L[i][k] * x[k]
    x.push(s / L[i][i])
  }
  return x
}
export function bwd(L: number[][], b: number[]) {
  const n = b.length
  const x = new Array(n).fill(0)
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i]
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]
    x[i] = s / L[i][i]
  }
  return x
}
/** Solve A x = b for symmetric positive definite A. */
export const solveSPD = (A: number[][], b: number[]) => {
  const L = cholesky(A)
  return bwd(L, fwd(L, b))
}

/**
 * Posterior at test inputs xs:
 *   mean = k*ᵀ (K + σ_n² I)⁻¹ y,   cov = K** − k*ᵀ (K + σ_n² I)⁻¹ k*.
 * With no observations it returns the prior (mean 0, cov K**). Also returns the log marginal likelihood log p(y).
 */
export function posterior(obs: Obs[], xs: number[], h: Hyp, fullCov = false) {
  const Kss = fullCov ? kernelMatrix(xs, xs, h) : null
  if (!obs.length) return { mean: xs.map(() => 0), sd: xs.map(() => Math.sqrt(h.sf2)), cov: Kss, logml: 0 }
  const X = obs.map((o) => o.x)
  const y = obs.map((o) => o.y)
  const K = kernelMatrix(X, X, h).map((r, i) => r.map((v, j) => v + (i === j ? h.sn * h.sn : 0)))
  const L = cholesky(K)
  const alpha = bwd(L, fwd(L, y))
  const Ks = xs.map((x) => X.map((xi) => rbf(x, xi, h))) // row j holds k(x*_j, X)
  const mean = Ks.map((k) => k.reduce((s, v, i) => s + v * alpha[i], 0))
  const V = Ks.map((k) => fwd(L, k)) // column j of L⁻¹ k*
  const sd = V.map((v) => Math.sqrt(Math.max(h.sf2 - v.reduce((s, a) => s + a * a, 0), 0)))
  const cov = Kss ? Kss.map((r, a) => r.map((v, b) => v - V[a].reduce((s, q, i) => s + q * V[b][i], 0))) : null
  const logml = -0.5 * y.reduce((s, v, i) => s + v * alpha[i], 0) - L.reduce((s, r, i) => s + Math.log(r[i]), 0) - (y.length / 2) * Math.log(2 * Math.PI)
  return { mean, sd, cov, logml }
}

/** Standard normal vectors, one per sample, from a seed (fixed z so samples deform smoothly as the data change). */
export const normals = (seed: number, count: number, n: number) => {
  const r = mulberry32(seed)
  return Array.from({ length: count }, () => Array.from({ length: n }, () => randn(r)))
}

/** Sample functions f = m + L z with L L ᵀ = C + jitter·I. */
export function sampleFns(mean: number[], cov: number[][], Z: number[][], jitter = 1e-6) {
  const L = cholesky(cov.map((r, i) => r.map((v, j) => v + (i === j ? jitter : 0))))
  return Z.map((z) => mean.map((m, i) => m + L[i].reduce((s, l, k) => s + (k <= i ? l * z[k] : 0), 0)))
}

/** Weights w = (K + σ_n² I)⁻¹ k*: the posterior mean at x* is Σ w_i y_i. */
export function weightsAt(obs: Obs[], xs: number, h: Hyp) {
  const X = obs.map((o) => o.x)
  const K = kernelMatrix(X, X, h).map((r, i) => r.map((v, j) => v + (i === j ? h.sn * h.sn : 0)))
  const ks = X.map((xi) => rbf(xs, xi, h))
  const w = solveSPD(K, ks)
  const mean = w.reduce((s, wi, i) => s + wi * obs[i].y, 0)
  const v = h.sf2 - w.reduce((s, wi, i) => s + wi * ks[i], 0)
  return { K, ks, w, mean, v: Math.max(v, 0) }
}
