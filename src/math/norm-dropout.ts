// Normalization layers, dropout and residual gradient flow. Pure functions on plain arrays.
import type { Mat, Vec } from './linalg'
import { mulberry32, randn } from './prob'

export type NormAxis = 'batch' | 'layer'
export type NormResult = { Y: Mat; mu: Vec; v: Vec; xhat: Mat }

/**
 * Batch norm (axis 'batch'): each feature column is standardized using statistics over the batch (rows).
 * Layer norm (axis 'layer'): each sample row is standardized using statistics over its features (columns).
 * y = γ (x − μ)/√(σ² + ε) + β, with the biased variance (divide by the group size), as frameworks do.
 * `mu` and `v` hold one entry per group: per column for batch norm, per row for layer norm.
 */
export function normalize(X: Mat, axis: NormAxis, gamma = 1, beta = 0, eps = 1e-5): NormResult {
  const B = X.length
  const F = X[0].length
  const groups = axis === 'batch' ? F : B
  const get = (g: number, k: number) => (axis === 'batch' ? X[k][g] : X[g][k])
  const size = axis === 'batch' ? B : F
  const mu: Vec = []
  const v: Vec = []
  for (let g = 0; g < groups; g++) {
    let m = 0
    for (let k = 0; k < size; k++) m += get(g, k)
    m /= size
    let s = 0
    for (let k = 0; k < size; k++) s += (get(g, k) - m) ** 2
    mu.push(m)
    v.push(s / size)
  }
  const xhat = X.map((r, i) => r.map((x, j) => {
    const g = axis === 'batch' ? j : i
    return (x - mu[g]) / Math.sqrt(v[g] + eps)
  }))
  const Y = xhat.map((r) => r.map((z) => gamma * z + beta))
  return { Y, mu, v, xhat }
}

/** Mean and (biased) variance of each column and of each row of a matrix. */
export function axisStats(X: Mat) {
  const mean = (a: Vec) => a.reduce((s, x) => s + x, 0) / a.length
  const vr = (a: Vec) => {
    const m = mean(a)
    return a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length
  }
  const cols = X[0].map((_, j) => X.map((r) => r[j]))
  return { colMean: cols.map(mean), colVar: cols.map(vr), rowMean: X.map(mean), rowVar: X.map(vr) }
}

/** A Bernoulli keep-mask: 1 with probability 1 − p, 0 with probability p. */
export function dropoutMask(n: number, p: number, rand: () => number): number[] {
  return Array.from({ length: n }, () => (rand() < p ? 0 : 1))
}

/** Apply a mask. Inverted dropout divides survivors by 1 − p so that E[y] = a. */
export function dropout(a: Vec, mask: number[], p: number, inverted = true): Vec {
  const k = inverted && p < 1 ? 1 / (1 - p) : 1
  return a.map((x, i) => x * mask[i] * k)
}

/** Monte Carlo average of the dropout output over `trials` fresh masks. */
export function dropoutMean(a: Vec, p: number, trials: number, seed: number, inverted = true): Vec {
  const r = mulberry32(seed)
  const acc = a.map(() => 0)
  for (let t = 0; t < trials; t++) {
    const y = dropout(a, dropoutMask(a.length, p, r), p, inverted)
    for (let i = 0; i < a.length; i++) acc[i] += y[i]
  }
  return acc.map((s) => s / trials)
}

/**
 * Gradient norms through a deep stack of tanh layers of width d, plain versus residual.
 * Plain: h_{l+1} = tanh(W_l h_l).  Residual: h_{l+1} = h_l + α·tanh(W_l h_l).
 * W_l has entries N(0, σ²/d). Both stacks use the same weights and input.
 * Starting from a unit gradient at the top, backpropagate and return ‖∂L/∂h_l‖ for l = 0..L
 * (index 0 = the input, index L = the output).
 */
export function gradNorms(depth: number, width: number, sigma: number, seed: number, residual: boolean, alpha = 1): number[] {
  const r = mulberry32(seed)
  const W: Mat[] = []
  for (let l = 0; l < depth; l++) W.push(Array.from({ length: width }, () => Array.from({ length: width }, () => (randn(r) * sigma) / Math.sqrt(width))))
  let h: Vec = Array.from({ length: width }, () => randn(r))
  const u: Vec = Array.from({ length: width }, () => randn(r))
  const un = Math.hypot(...u)
  const Z: Vec[] = []
  for (let l = 0; l < depth; l++) {
    const z = W[l].map((row) => row.reduce((s, w, j) => s + w * h[j], 0))
    Z.push(z)
    const a = z.map(Math.tanh)
    h = residual ? h.map((x, i) => x + alpha * a[i]) : a
  }
  let g = u.map((x) => x / un)
  const out = new Array<number>(depth + 1)
  out[depth] = 1
  for (let l = depth - 1; l >= 0; l--) {
    const t = g.map((gi, i) => gi * (1 - Math.tanh(Z[l][i]) ** 2))
    const back = h.map((_, j) => t.reduce((s, ti, i) => s + ti * W[l][i][j], 0))
    g = residual ? g.map((gi, j) => gi + alpha * back[j]) : back
    out[l] = Math.hypot(...g)
  }
  return out
}

/** Scalar picture: derivative of a chain of L layers each with local slope s. Plain sᴸ, residual (1 + s)ᴸ. */
export const chainGrad = (s: number, L: number, residual: boolean) => (residual ? (1 + s) ** L : s ** L)
