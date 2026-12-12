// Gradient boosting for 1D regression with decision stumps and squared loss.
import { mulberry32, randn } from './prob'

/** A decision stump: predicts `a` left of the threshold t and `b` at or right of it. */
export type Stump = { t: number; a: number; b: number }
export const stumpAt = (s: Stump, x: number) => (x < s.t ? s.a : s.b)

const mean = (v: number[]) => (v.length ? v.reduce((p, q) => p + q, 0) / v.length : 0)

/** Least-squares stump for targets r at inputs xs: try every midpoint between sorted distinct inputs, keep the smallest squared error. */
export function fitStump(xs: number[], r: number[]): Stump & { sse: number } {
  const n = xs.length
  const order = xs.map((_, i) => i).sort((i, j) => xs[i] - xs[j])
  const tot = r.reduce((p, q) => p + q, 0)
  const tot2 = r.reduce((p, q) => p + q * q, 0)
  const m = n ? tot / n : 0
  let best: Stump & { sse: number } = { t: Infinity, a: m, b: m, sse: tot2 - n * m * m }
  let ls = 0
  for (let k = 0; k < n - 1; k++) {
    ls += r[order[k]]
    const x0 = xs[order[k]]
    const x1 = xs[order[k + 1]]
    if (x1 - x0 < 1e-12) continue
    const nl = k + 1
    const nr = n - nl
    // SSE = Σr² − nl·meanL² − nr·meanR²
    const sse = tot2 - (ls * ls) / nl - ((tot - ls) * (tot - ls)) / nr
    if (sse < best.sse - 1e-12) best = { t: (x0 + x1) / 2, a: ls / nl, b: (tot - ls) / nr, sse }
  }
  return best
}

export type Model = { f0: number; lr: number; stumps: Stump[] }

/** F_m(x) = f0 + η Σ_{k ≤ m} h_k(x). */
export function predict(model: Model, x: number, m = model.stumps.length) {
  let f = model.f0
  for (let k = 0; k < m; k++) f += model.lr * stumpAt(model.stumps[k], x)
  return f
}

export const mse = (ys: number[], fs: number[]) => mean(ys.map((y, i) => (y - fs[i]) ** 2))

/**
 * Boosting with squared loss. Start from the mean; each round fits a stump to the current residuals r = y − F
 * (the negative gradient of ½(y − F)²) and adds η times it. loss[m] is the training MSE after m stumps.
 */
export function boost(xs: number[], ys: number[], rounds: number, lr: number) {
  const f0 = mean(ys)
  const F = ys.map(() => f0)
  const stumps: Stump[] = []
  const loss = [mse(ys, F)]
  for (let m = 0; m < rounds; m++) {
    const r = ys.map((y, i) => y - F[i])
    const { t, a, b } = fitStump(xs, r)
    const h = { t, a, b }
    stumps.push(h)
    for (let i = 0; i < F.length; i++) F[i] += lr * stumpAt(h, xs[i])
    loss.push(mse(ys, F))
  }
  return { model: { f0, lr, stumps } as Model, loss }
}

/** MSE on held-out data after m = 0..M stumps. */
export function lossCurve(model: Model, xs: number[], ys: number[]) {
  const F = xs.map(() => model.f0)
  const out = [mse(ys, F)]
  for (const h of model.stumps) {
    for (let i = 0; i < F.length; i++) F[i] += model.lr * stumpAt(h, xs[i])
    out.push(mse(ys, F))
  }
  return out
}

/** The smooth curve behind the synthetic data. */
export const waveTruth = (x: number) => 1.2 * Math.sin(1.3 * x) + 0.25 * x

/** n noisy samples of waveTruth on [0.15, 5.85]. Evenly spaced inputs keep the stumps readable. */
export function waveData(n: number, seed: number, noise = 0.35) {
  const r = mulberry32(seed)
  return Array.from({ length: n }, (_, i) => {
    const x = 0.15 + (5.7 * (i + 0.2 + 0.6 * r())) / n
    return { x: +x.toFixed(3), y: +(waveTruth(x) + noise * randn(r)).toFixed(3) }
  })
}
