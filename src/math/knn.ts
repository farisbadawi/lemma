// k-nearest neighbours: distances under three norms, neighbour search, voting, error curves,
// and the distance-concentration experiment behind the curse of dimensionality.
import { mulberry32 } from './prob'

export type LPt = { x: number; y: number; c: 0 | 1 }
export type Metric = 'L1' | 'L2' | 'Linf'

/** ‖a − b‖ under L1 (sum of |differences|), L2 (Euclidean) or L∞ (largest |difference|). Works in any dimension. */
export function mdist(a: number[], b: number[], m: Metric) {
  let s = 0
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i])
    if (m === 'L1') s += d
    else if (m === 'L2') s += d * d
    else s = Math.max(s, d)
  }
  return m === 'L2' ? Math.sqrt(s) : s
}

export type Nb = { i: number; d: number }

/** The k labelled points closest to q, nearest first. Distance ties break by index so results are deterministic. `skip` leaves one point out. */
export function nearest(pts: LPt[], q: number[], k: number, m: Metric, skip = -1): Nb[] {
  const all: Nb[] = []
  for (let i = 0; i < pts.length; i++) if (i !== skip) all.push({ i, d: mdist([pts[i].x, pts[i].y], q, m) })
  all.sort((a, b) => a.d - b.d || a.i - b.i)
  return all.slice(0, Math.max(0, k))
}

/** Majority vote of the neighbours. `frac` is the share voting class 1. A tie goes to the class of the single nearest neighbour. */
export function vote(pts: LPt[], nb: Nb[]) {
  const n1 = nb.reduce((s, b) => s + pts[b.i].c, 0)
  const n0 = nb.length - n1
  const tie = n1 === n0
  const pred: 0 | 1 = nb.length === 0 ? 0 : tie ? pts[nb[0].i].c : n1 > n0 ? 1 : 0
  return { n0, n1, frac: nb.length ? n1 / nb.length : 0.5, pred, tie }
}

export function predict(pts: LPt[], q: number[], k: number, m: Metric) {
  const nb = nearest(pts, q, k, m)
  return { nb, ...vote(pts, nb) }
}

/**
 * Error rate for k = 1..kmax, measured two ways.
 * train: each point is classified with itself still in the data set (so at k = 1 it is its own neighbour).
 * loo: leave-one-out, each point classified by the others only. This is an honest estimate of error on new data.
 */
export function errorCurve(pts: LPt[], kmax: number, m: Metric) {
  const n = pts.length
  const withSelf = pts.map((p) => nearest(pts, [p.x, p.y], n, m))
  const without = pts.map((p, i) => nearest(pts, [p.x, p.y], n - 1, m, i))
  const out: { k: number; train: number; loo: number }[] = []
  for (let k = 1; k <= kmax; k++) {
    let tr = 0
    let lo = 0
    for (let i = 0; i < n; i++) {
      if (vote(pts, withSelf[i].slice(0, k)).pred !== pts[i].c) tr++
      if (vote(pts, without[i].slice(0, k)).pred !== pts[i].c) lo++
    }
    out.push({ k, train: n ? tr / n : 0, loo: n ? lo / n : 0 })
  }
  return out
}

/**
 * Distance concentration: n points and one query drawn uniformly from the unit cube [0,1]^d.
 * Returns the n Euclidean distances from the query, plus summary statistics of the squared distances.
 */
export function concentration(d: number, n: number, seed: number) {
  const r = mulberry32(seed)
  const q = Array.from({ length: d }, r)
  const dists: number[] = []
  for (let j = 0; j < n; j++) {
    let s = 0
    for (let i = 0; i < d; i++) {
      const t = r() - q[i]
      s += t * t
    }
    dists.push(Math.sqrt(s))
  }
  const sq = dists.map((x) => x * x)
  const mean2 = sq.reduce((a, b) => a + b, 0) / n
  const sd2 = Math.sqrt(sq.reduce((a, b) => a + (b - mean2) ** 2, 0) / n)
  const min = Math.min(...dists)
  const max = Math.max(...dists)
  return { dists, min, max, ratio: min / max, mean2, spread: sd2 / mean2 }
}

/** Theory for two uniform points in [0,1]^d: E[D²] = d/6, sd(D²) = √(7d/180), so sd/mean = √(1.4/d). */
export const spreadTheory = (d: number) => Math.sqrt(1.4 / d)
