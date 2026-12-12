// Expectation, variance and covariance for small discrete distributions and point clouds.

/** E[X] = Σ x p(x). */
export const expect = (xs: number[], ps: number[]) => xs.reduce((s, x, i) => s + x * ps[i], 0)

/** Average squared distance from a point c: E[(X − c)²]. Equals Var(X) when c is the mean. */
export const msdAbout = (xs: number[], ps: number[], c: number) => xs.reduce((s, x, i) => s + (x - c) ** 2 * ps[i], 0)

/** Var(X) = E[(X − μ)²]. */
export const variance = (xs: number[], ps: number[]) => msdAbout(xs, ps, expect(xs, ps))

/** Set probability i to v and rescale the others so everything still sums to 1. */
export function setProb(ps: number[], i: number, v: number) {
  const p = Math.max(0, Math.min(1, v))
  const rest = ps.reduce((s, q, k) => (k === i ? s : s + q), 0)
  return ps.map((q, k) => (k === i ? p : rest > 0 ? (q * (1 - p)) / rest : (1 - p) / (ps.length - 1)))
}

export type Coupling = 'indep' | 'same' | 'opposite'

/** Joint of two fair dice under a coupling: independent, the same die read twice (Y = X), or opposite faces (Y = 7 − X). */
export function diceJoint(c: Coupling) {
  return Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (c === 'indep' ? 1 / 36 : c === 'same' ? (i === j ? 1 / 6 : 0) : i + j === 5 ? 1 / 6 : 0)))
}

/** PMF of S = X + Y over 2..12 (index 0 is S = 2), with E[S], Var(S) and Cov(X, Y). */
export function diceSum(c: Coupling) {
  const J = diceJoint(c)
  const pmf = new Array(11).fill(0)
  let cov = 0
  J.forEach((r, i) => r.forEach((p, j) => {
    pmf[i + j] += p
    cov += p * (i + 1 - 3.5) * (j + 1 - 3.5)
  }))
  const xs = pmf.map((_, k) => k + 2)
  return { pmf, mean: expect(xs, pmf), variance: variance(xs, pmf), cov }
}

export type Pt = [number, number]

/** Means, variances, covariance and correlation of a point cloud, each point weighted 1/n. */
export function covStats(P: Pt[]) {
  const n = P.length
  const mx = P.reduce((s, p) => s + p[0], 0) / n
  const my = P.reduce((s, p) => s + p[1], 0) / n
  const prods = P.map(([x, y]) => (x - mx) * (y - my))
  const vx = P.reduce((s, p) => s + (p[0] - mx) ** 2, 0) / n
  const vy = P.reduce((s, p) => s + (p[1] - my) ** 2, 0) / n
  const cov = prods.reduce((s, v) => s + v, 0) / n
  const corr = vx > 0 && vy > 0 ? cov / Math.sqrt(vx * vy) : NaN
  return { mx, my, vx, vy, cov, corr, prods, matrix: [[vx, cov], [cov, vy]] }
}
