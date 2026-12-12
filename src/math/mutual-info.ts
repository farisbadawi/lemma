// Mutual information of two discrete variables from their joint table. All logs base 2 (bits).
import { entropy, kl } from './ml'
import { mulberry32 } from './prob'

export type Grid = number[][]

/** Scale non-negative weights so they sum to 1 (all-zero becomes uniform). */
export function normalize2(W: Grid): Grid {
  const s = W.flat().reduce((a, b) => a + Math.max(0, b), 0)
  const n = W.length * W[0].length
  return W.map((r) => r.map((v) => (s > 0 ? Math.max(0, v) / s : 1 / n)))
}

/** Marginals: p(x) sums each row, p(y) sums each column. */
export function marginals(P: Grid) {
  const px = P.map((r) => r.reduce((a, b) => a + b, 0))
  const py = P[0].map((_, j) => P.reduce((a, r) => a + r[j], 0))
  return { px, py }
}

/** The product table p(x)p(y): what the joint would be if X and Y were independent with the same marginals. */
export function product(P: Grid): Grid {
  const { px, py } = marginals(P)
  return px.map((a) => py.map((b) => a * b))
}

/** H(X), H(Y), H(X,Y), the two conditional entropies and I(X;Y) = H(X) + H(Y) − H(X,Y). */
export function infoMeasures(P: Grid) {
  const { px, py } = marginals(P)
  const Hx = entropy(px)
  const Hy = entropy(py)
  const Hxy = entropy(P.flat())
  const I = Math.max(0, Hx + Hy - Hxy)
  return { px, py, Hx, Hy, Hxy, HxGy: Hxy - Hy, HyGx: Hxy - Hx, I }
}

/** Per-cell terms p(x,y) log₂ [p(x,y) / (p(x)p(y))]; they sum to I(X;Y). Empty cells contribute 0. */
export function contributions(P: Grid): Grid {
  const Q = product(P)
  return P.map((r, i) => r.map((p, j) => (p > 0 ? p * Math.log2(p / Q[i][j]) : 0)))
}

/** I(X;Y) computed the other way: KL(p(x,y) ‖ p(x)p(y)). */
export const miKL = (P: Grid) => kl(P.flat(), product(P).flat())

/**
 * A noisy channel over k symbols: X is sent with P(X = first) = pA and the rest shared equally;
 * Y = X with probability 1 − ε, otherwise one of the other k − 1 symbols uniformly.
 */
export function channel(eps: number, pA = 1 / 4, k = 4): Grid {
  const px = [pA, ...Array(k - 1).fill((1 - pA) / (k - 1))]
  return px.map((a, i) => px.map((_, j) => a * (i === j ? 1 - eps : eps / (k - 1))))
}

export const PRESETS: Record<string, { l: string; W: () => Grid }> = {
  independent: { l: 'Independent', W: () => [0.4, 0.3, 0.2, 0.1].map((a) => [0.1, 0.2, 0.3, 0.4].map((b) => +(16 * a * b).toFixed(4))) },
  copy: { l: 'Copy', W: () => [4, 3, 2, 1].map((a, i) => [0, 1, 2, 3].map((j) => (i === j ? a : 0))) },
  noisy: { l: 'Noisy channel', W: () => channel(0.3).map((r) => r.map((v) => +(16 * v).toFixed(4))) },
  worked: { l: 'Worked example', W: () => [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]] },
}

/** A random joint table (seeded) with a few strong cells, so the result is neither independent nor a copy. */
export function randomGrid(seed: number, k = 4): Grid {
  const r = mulberry32(seed)
  return Array.from({ length: k }, () => Array.from({ length: k }, () => +(r() ** 3 * 6).toFixed(2)))
}
