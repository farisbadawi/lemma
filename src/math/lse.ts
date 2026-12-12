// Naive versus stable softmax, log-sum-exp and cross-entropy, in float64 or simulated float32. Pure functions, unit tested.
import { mulberry32 } from './prob'

export type Prec = 64 | 32
/** Rounding after every operation: identity for float64, Math.fround for float32 (as on a GPU). */
export const rnd = (p: Prec) => (p === 32 ? Math.fround : (x: number) => x)

/** softmax computed literally: e^{z_i} / Σ_j e^{z_j}. Overflows to ∞ (then NaN) for large logits, underflows to 0/0 for very negative ones. */
export function naiveSoftmax(z: number[], prec: Prec) {
  const r = rnd(prec)
  const e = z.map((v) => r(Math.exp(r(v))))
  let S = 0
  for (const v of e) S = r(S + v)
  return { e, S, p: e.map((v) => r(v / S)), lse: r(Math.log(S)) }
}

/** softmax after subtracting m = max z: every exponent is ≤ 0, the largest term is exactly 1, so Σ ∈ [1, n]. */
export function stableSoftmax(z: number[], prec: Prec) {
  const r = rnd(prec)
  const zz = z.map(r)
  const m = Math.max(...zz)
  const d = zz.map((v) => r(v - m))
  const e = d.map((v) => r(Math.exp(v)))
  let S = 0
  for (const v of e) S = r(S + v)
  const lse = r(m + r(Math.log(S)))
  return { m, d, e, S, p: e.map((v) => r(v / S)), lse, logp: zz.map((v) => r(v - lse)) }
}

/** Cross-entropy of the true class y. Naive: −log of the naive softmax. Stable: LSE(z) − z_y. */
export const ceNaive = (z: number[], y: number, prec: Prec) => rnd(prec)(-Math.log(naiveSoftmax(z, prec).p[y]))
export const ceStable = (z: number[], y: number, prec: Prec) => rnd(prec)(stableSoftmax(z, prec).lse - rnd(prec)(z[y]))

/** Thresholds where e^x stops being representable: above `over` it is ∞, below `under` it rounds to 0. */
export const EXP_LIMITS: Record<Prec, { over: number; under: number }> = {
  64: { over: Math.log(Number.MAX_VALUE), under: Math.log(Number.MIN_VALUE) - Math.log(2) },
  32: { over: Math.log(3.4028234663852886e38), under: Math.log(2 ** -149) - Math.log(2) },
}

/** Seeded per-token probabilities, like the probabilities a language model assigns to each token of a sentence. */
export const tokenProbs = (n: number, seed = 4) => {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => 0.05 + 0.85 * r())
}

/** Running product (direct) and running sum of logs, both in the given precision. */
export function runningLik(ps: number[], prec: Prec) {
  const r = rnd(prec)
  let prod = 1
  let ls = 0
  const out: { prod: number; logsum: number }[] = [{ prod, logsum: ls }]
  for (const p of ps) {
    prod = r(prod * r(p))
    ls = r(ls + r(Math.log(r(p))))
    out.push({ prod, logsum: ls })
  }
  return out
}
