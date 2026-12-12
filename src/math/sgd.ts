// Full-batch, stochastic and mini-batch gradient descent on a one-feature linear regression.
import { lineMSE, type Pt } from './ml'
import { mulberry32, randn } from './prob'

/** 60 seeded points around y = 0.8x + 1 with Gaussian noise (σ = 0.7). */
export function makeData(seed = 11, n = 60): Pt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const x = -1.5 + 4 * r()
    return { x: +x.toFixed(2), y: +(0.8 * x + 1 + randn(r) * 0.7).toFixed(2) }
  })
}

/** Four points with hand-checkable numbers, used in the worked example. */
export const TINY: Pt[] = [
  { x: 0, y: 1 },
  { x: 1, y: 3 },
  { x: 2, y: 2 },
  { x: 3, y: 5 },
]

/** Gradient of one example's loss ℓᵢ = (w xᵢ + b − yᵢ)²: 2rᵢ·(xᵢ, 1), with residual rᵢ = w xᵢ + b − yᵢ. */
export function exGrad(p: Pt, w: number, b: number): [number, number] {
  const r = w * p.x + b - p.y
  return [2 * r * p.x, 2 * r]
}

/** Mean of the per-example gradients over the examples whose indices are in `idx`. */
export function batchGrad(pts: Pt[], idx: number[], w: number, b: number): [number, number] {
  let gw = 0
  let gb = 0
  for (const i of idx) {
    const g = exGrad(pts[i], w, b)
    gw += g[0]
    gb += g[1]
  }
  return [gw / idx.length, gb / idx.length]
}

export const fullGrad = (pts: Pt[], w: number, b: number) =>
  batchGrad(
    pts,
    pts.map((_, i) => i),
    w,
    b,
  )

/** Fisher–Yates shuffle of 0..n−1 driven by a seeded generator. */
export function permutation(n: number, seed: number) {
  const r = mulberry32(seed)
  const a = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

/** One record per parameter update: examples processed so far (n), update count, parameters and full-data loss. */
export type Rec = { n: number; step: number; w: number; b: number; L: number }

/**
 * Mini-batch gradient descent with batch size B (B = 1 is SGD, B = N is full batch).
 * Every epoch visits the data in a fresh random order cut into batches of B (the last one smaller if B does not divide N).
 * With `decay`, the learning rate is η₀ / (1 + epochs completed).
 */
export function train(pts: Pt[], start: number[], o: { B: number; lr: number; epochs: number; seed: number; decay?: boolean }): Rec[] {
  const N = pts.length
  let [w, b] = start
  let n = 0
  let step = 0
  const out: Rec[] = [{ n, step, w, b, L: lineMSE(pts, w, b) }]
  for (let e = 0; e < o.epochs; e++) {
    const order = permutation(N, o.seed * 7919 + e)
    for (let k = 0; k < N; k += o.B) {
      const idx = order.slice(k, k + o.B)
      const [gw, gb] = batchGrad(pts, idx, w, b)
      const eta = o.decay ? o.lr / (1 + n / N) : o.lr
      w -= eta * gw
      b -= eta * gb
      n += idx.length
      step++
      if (!isFinite(w) || !isFinite(b) || Math.abs(w) + Math.abs(b) > 1e6) return out
      out.push({ n, step, w, b, L: lineMSE(pts, w, b) })
    }
  }
  return out
}

/** K random batches of size B, each drawn without replacement. */
export function sampleBatches(N: number, B: number, K: number, seed: number) {
  return Array.from({ length: K }, (_, k) => permutation(N, seed * 104729 + k).slice(0, B))
}

/** Every subset of size B of 0..N−1 (only sensible for tiny N). */
export function allBatches(N: number, B: number): number[][] {
  const out: number[][] = []
  const rec = (start: number, cur: number[]) => {
    if (cur.length === B) return void out.push([...cur])
    for (let i = start; i < N; i++) rec(i + 1, [...cur, i])
  }
  rec(0, [])
  return out
}

/**
 * Predicted root-mean-square distance between a random batch gradient and the full gradient:
 * √( (1/B)·(N−B)/(N−1)·σ² ), where σ² = (1/N) Σ ‖∇ℓᵢ − ∇L‖² is the spread of single-example gradients.
 * The factor (N−B)/(N−1) appears because batches are drawn without replacement; it makes the spread exactly 0 at B = N.
 */
export function gradSpread(pts: Pt[], w: number, b: number, B: number) {
  const N = pts.length
  const g = fullGrad(pts, w, b)
  let s2 = 0
  for (const p of pts) {
    const gi = exGrad(p, w, b)
    s2 += (gi[0] - g[0]) ** 2 + (gi[1] - g[1]) ** 2
  }
  s2 /= N
  return N === 1 ? 0 : Math.sqrt((s2 / B) * ((N - B) / (N - 1)))
}
