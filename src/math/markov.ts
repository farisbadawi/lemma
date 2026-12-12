// Markov chains (finite states) and the Metropolis sampler.
import { solve } from './linalg'
import { normalPdf, randn } from './prob'

export type Mat = number[][]

/** One step of the distribution: p_{t+1}(j) = Σ_i p_t(i) P_ij (row vector times matrix). */
export const stepDist = (p: number[], P: Mat) => P[0].map((_, j) => p.reduce((s, pi, i) => s + pi * P[i][j], 0))

/** Distribution after t steps from p0. */
export function distAfter(p0: number[], P: Mat, t: number) {
  let p = p0
  for (let k = 0; k < t; k++) p = stepDist(p, P)
  return p
}

/** Stationary distribution: solve π P = π with Σ π = 1 (replace one balance equation by the sum). */
export function stationary(P: Mat): number[] | null {
  const n = P.length
  const A = Array.from({ length: n }, (_, j) => Array.from({ length: n }, (_, i) => P[i][j] - (i === j ? 1 : 0)))
  A[n - 1] = Array(n).fill(1)
  const b = Array(n).fill(0)
  b[n - 1] = 1
  return solve(A, b)
}

/** Total variation distance: half the sum of absolute differences (0 = identical, 1 = disjoint). */
export const tv = (p: number[], q: number[]) => 0.5 * p.reduce((s, pi, i) => s + Math.abs(pi - q[i]), 0)

/** Set P[i][j] = v and rescale the rest of row i so it still sums to 1. */
export function setRowEntry(P: Mat, i: number, j: number, v: number): Mat {
  v = Math.max(0, Math.min(1, v))
  const row = P[i]
  const rest = row.reduce((s, x, k) => (k === j ? s : s + x), 0)
  const others = row.length - 1
  const next = row.map((x, k) => (k === j ? v : rest > 1e-12 ? (x / rest) * (1 - v) : (1 - v) / others))
  return P.map((r, k) => (k === i ? next : r))
}

/* ---------- Metropolis on a 1D target ---------- */

/** Target: 0.4·N(−2, 0.6²) + 0.6·N(2.5, 0.8²). The sampler only sees an unnormalized version (×7). */
export const TARGET = { comps: [{ w: 0.4, m: -2, s: 0.6 }, { w: 0.6, m: 2.5, s: 0.8 }], scale: 7 }
export const targetPdf = (x: number) => TARGET.comps.reduce((s, c) => s + c.w * normalPdf(x, c.m, c.s), 0)
export const targetUnnorm = (x: number) => TARGET.scale * targetPdf(x)
export const targetMean = TARGET.comps.reduce((s, c) => s + c.w * c.m, 0)

export type MHStep = { from: number; proposal: number; alpha: number; u: number; accepted: boolean; x: number }

/** One Metropolis step with a symmetric Normal proposal of standard deviation `width`. */
export function metropolisStep(x: number, width: number, r: () => number, p: (x: number) => number = targetUnnorm): MHStep {
  const proposal = x + width * randn(r)
  const alpha = Math.min(1, p(proposal) / p(x))
  const u = r()
  const accepted = u < alpha
  return { from: x, proposal, alpha, u, accepted, x: accepted ? proposal : x }
}

/** Run a chain; returns the visited states (including repeats after rejections) and the acceptance rate. */
export function runMetropolis(x0: number, width: number, steps: number, r: () => number, p?: (x: number) => number) {
  const xs: number[] = []
  let x = x0
  let acc = 0
  for (let t = 0; t < steps; t++) {
    const s = metropolisStep(x, width, r, p)
    x = s.x
    acc += s.accepted ? 1 : 0
    xs.push(x)
  }
  return { xs, rate: acc / steps }
}
