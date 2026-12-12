// Bagging and random forests: bootstrap samples, depth-limited Gini trees, vote averaging, and a variance study.
import { mulberry32 } from './prob'

export type Pt = { x: number; y: number; label: 0 | 1 }

/** n draws with replacement from the indices 0..n-1. */
export function bootstrap(n: number, r: () => number): number[] {
  return Array.from({ length: n }, () => Math.floor(r() * n))
}

/** How many times each original index appears in a bootstrap sample. */
export function multiplicity(idx: number[], n: number): number[] {
  const c = new Array(n).fill(0)
  for (const i of idx) c[i]++
  return c
}

/** Probability that one particular point is never drawn in n draws: (1 − 1/n)ⁿ, which tends to 1/e ≈ 0.368. */
export const pOutOfBag = (n: number) => Math.pow(1 - 1 / n, n)

/** Gini impurity of a node with n1 positives out of n: 1 − p² − (1 − p)² = 2p(1 − p). */
export function gini(n1: number, n: number) {
  if (n === 0) return 0
  const p = n1 / n
  return 2 * p * (1 - p)
}

export type Node = { leaf: true; p: number; n: number } | { leaf: false; f: 0 | 1; t: number; lo: Node; hi: Node }

const coord = (q: Pt, f: 0 | 1) => (f === 0 ? q.x : q.y)

/** Best threshold on feature f for the multiset idx, by weighted Gini of the two children. */
function bestSplit(pts: Pt[], idx: number[], f: 0 | 1) {
  const s = [...idx].sort((a, b) => coord(pts[a], f) - coord(pts[b], f))
  const n = s.length
  let pos = 0
  for (const i of s) pos += pts[i].label
  let lp = 0
  let best = { imp: Infinity, t: NaN }
  for (let k = 0; k < n - 1; k++) {
    lp += pts[s[k]].label
    const a = coord(pts[s[k]], f)
    const b = coord(pts[s[k + 1]], f)
    if (b - a < 1e-12) continue
    const nl = k + 1
    const imp = (nl * gini(lp, nl) + (n - nl) * gini(pos - lp, n - nl)) / n
    if (imp < best.imp - 1e-12) best = { imp, t: (a + b) / 2 }
  }
  return best
}

/**
 * Grow a classification tree of at most `depth` levels on the multiset of points `idx` (a bootstrap sample may repeat points).
 * At every split only `mtry` features, picked at random, are searched: mtry = 2 is plain bagging, mtry = 1 is a random forest.
 */
export function growTree(pts: Pt[], idx: number[], depth: number, mtry: 1 | 2, r: () => number): Node {
  const n = idx.length
  let n1 = 0
  for (const i of idx) n1 += pts[i].label
  const leaf: Node = { leaf: true, p: n ? n1 / n : 0.5, n }
  if (depth <= 0 || n1 === 0 || n1 === n) return leaf
  const feats: (0 | 1)[] = mtry === 2 ? [0, 1] : [r() < 0.5 ? 0 : 1]
  let best = { imp: Infinity, t: NaN, f: 0 as 0 | 1 }
  for (const f of feats) {
    const b = bestSplit(pts, idx, f)
    if (b.imp < best.imp) best = { ...b, f }
  }
  if (!(best.imp < gini(n1, n) - 1e-12)) return leaf
  const lo = idx.filter((i) => coord(pts[i], best.f) < best.t)
  const hi = idx.filter((i) => coord(pts[i], best.f) >= best.t)
  return { leaf: false, f: best.f, t: best.t, lo: growTree(pts, lo, depth - 1, mtry, r), hi: growTree(pts, hi, depth - 1, mtry, r) }
}

/** Fraction of class 1 in the leaf that (x, y) falls into. */
export function leafP(node: Node, x: number, y: number): number {
  let nd = node
  while (!nd.leaf) nd = (nd.f === 0 ? x : y) < nd.t ? nd.lo : nd.hi
  return nd.p
}

/** A tree's hard vote: 1 if its leaf is mostly class 1, 0 if mostly class 0, 0.5 on an exact tie. */
export const vote = (node: Node, x: number, y: number) => {
  const p = leafP(node, x, y)
  return p > 0.5 ? 1 : p < 0.5 ? 0 : 0.5
}

/** Number of leaves (regions) in a tree. */
export const leaves = (node: Node): number => (node.leaf ? 1 : leaves(node.lo) + leaves(node.hi))

export type Forest = { trees: Node[]; boots: number[][] }

/** B trees, each grown on its own bootstrap sample of pts. */
export function growForest(pts: Pt[], B: number, depth: number, mtry: 1 | 2, seed: number): Forest {
  const r = mulberry32(seed)
  const trees: Node[] = []
  const boots: number[][] = []
  for (let b = 0; b < B; b++) {
    const idx = bootstrap(pts.length, r)
    boots.push(idx)
    trees.push(growTree(pts, idx, depth, mtry, r))
  }
  return { trees, boots }
}

/** Fraction of the first k trees voting class 1 at (x, y). The forest predicts class 1 when this exceeds 0.5. */
export function forestVote(trees: Node[], x: number, y: number, k = trees.length) {
  let s = 0
  for (let b = 0; b < k; b++) s += vote(trees[b], x, y)
  return k ? s / k : 0.5
}

export function accuracy(f: (x: number, y: number) => number, pts: Pt[]) {
  let ok = 0
  for (const q of pts) {
    const v = f(q.x, q.y)
    ok += v === 0.5 ? 0.5 : (v > 0.5 ? 1 : 0) === q.label ? 1 : 0
  }
  return pts.length ? ok / pts.length : 0
}

/** The true class boundary of the synthetic data: a gentle wave. */
export const waveBoundary = (x: number) => 1.1 * Math.sin(1.1 * x)

/** Points in [−3, 3] × [−2.2, 2.2]; the label is 1 above the wave, with label noise near it (P(1) = σ(3·distance)). */
export function makeData(n: number, seed: number): Pt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const x = r() * 6 - 3
    const y = r() * 4.4 - 2.2
    const p = 1 / (1 + Math.exp(-3 * (y - waveBoundary(x))))
    return { x: +x.toFixed(2), y: +y.toFixed(2), label: (r() < p ? 1 : 0) as 0 | 1 }
  })
}

/**
 * How much does the forest's vote wobble when the training set is redrawn?
 * Trains R forests of B trees on R fresh training sets, records every tree's vote at fixed test points, and returns
 *  sigma2: variance of a single tree's vote, rho: correlation between two trees of the same forest,
 *  curve[b-1]: measured variance of the average of the first b trees.
 * All variances are averaged over the test points.
 */
export function varianceStudy(o: { R: number; B: number; n: number; depth: number; mtry: 1 | 2; seed: number; test: { x: number; y: number }[] }) {
  const { R, B, test } = o
  const T = test.length
  // votes[r][b][t]
  const votes: number[][][] = []
  for (let r = 0; r < R; r++) {
    const data = makeData(o.n, o.seed + 1000 + r * 17)
    const { trees } = growForest(data, B, o.depth, o.mtry, o.seed * 31 + r)
    votes.push(trees.map((tr) => test.map((q) => vote(tr, q.x, q.y))))
  }
  let total = 0
  let within = 0
  const curve = new Array(B).fill(0)
  for (let t = 0; t < T; t++) {
    let m = 0
    for (let r = 0; r < R; r++) for (let b = 0; b < B; b++) m += votes[r][b][t]
    m /= R * B
    let v = 0
    for (let r = 0; r < R; r++) for (let b = 0; b < B; b++) v += (votes[r][b][t] - m) ** 2
    total += v / (R * B - 1)
    for (let r = 0; r < R; r++) {
      let mr = 0
      for (let b = 0; b < B; b++) mr += votes[r][b][t]
      mr /= B
      let vr = 0
      for (let b = 0; b < B; b++) vr += (votes[r][b][t] - mr) ** 2
      within += vr / Math.max(1, B - 1) / R
    }
    // Running averages of the first k trees in every replicate, then their variance across replicates.
    const run = new Array(R).fill(0)
    for (let k = 1; k <= B; k++) {
      let mean = 0
      for (let r = 0; r < R; r++) {
        run[r] += votes[r][k - 1][t]
        mean += run[r] / k
      }
      mean /= R
      let vk = 0
      for (let r = 0; r < R; r++) vk += (run[r] / k - mean) ** 2
      curve[k - 1] += vk / (R - 1)
    }
  }
  const sigma2 = total / T
  const rho = sigma2 > 1e-12 ? Math.max(0, Math.min(1, 1 - within / T / sigma2)) : 0
  return { sigma2, rho, curve: curve.map((c) => c / T) }
}

/** Variance of an average of B identically distributed votes with variance σ² and pairwise correlation ρ. */
export const avgVariance = (sigma2: number, rho: number, B: number) => rho * sigma2 + ((1 - rho) * sigma2) / B

/** Seeded grid of test points for the variance study. */
export function testGrid(k = 15) {
  const out: { x: number; y: number }[] = []
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) out.push({ x: -2.8 + (5.6 * i) / (k - 1), y: -2 + (4 * j) / (k - 1) })
  return out
}
