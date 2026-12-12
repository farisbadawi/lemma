// Exponents, logarithms and the numerics of long products for the explog lesson.
import { mulberry32, randn } from './prob'

/** log base b of y. NaN outside the domain (y ≤ 0, b ≤ 0 or b = 1). */
export const logb = (b: number, y: number) => (y <= 0 || b <= 0 || b === 1 ? NaN : Math.log(y) / Math.log(b))

/** Split a positive number given by its base-10 log into mantissa × 10^exponent, even far outside float range. */
export function sciFromLog10(l: number): [number, number] {
  let e = Math.floor(l)
  let m = 10 ** (l - e)
  if (m >= 9.995) (m /= 10), (e += 1)
  return [m, e]
}

/** Per-example probabilities a model gives the correct answer: scattered around `typical`, always in (0, 1). Seeded. */
export function probabilities(typical: number, n: number, seed = 7) {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => Math.min(0.999, Math.max(1e-4, typical * Math.exp(0.45 * randn(r)))))
}

/**
 * Multiply probabilities one at a time the naive way (in float64, or float32 like a GPU), and also add their logs.
 * prod[n] and logSum[n] cover the first n factors; firstZero is the n at which the product underflows to exactly 0 (or -1).
 */
export function longProduct(p: number[], f32 = false) {
  const R = f32 ? Math.fround : (x: number) => x
  const prod = [1]
  const logSum = [0]
  let firstZero = -1
  for (let i = 0; i < p.length; i++) {
    const v = R(prod[i] * R(p[i]))
    prod.push(v)
    logSum.push(logSum[i] + Math.log(p[i]))
    if (v === 0 && firstZero < 0) firstZero = i + 1
  }
  return { prod, logSum, firstZero }
}

/** Simulated growth: an exponential series (factor g per step) and a straight-line series, for x = 0..n. */
export function growth(g: number, n: number, slope = 2000, start = 100) {
  return Array.from({ length: n + 1 }, (_, x) => ({ x, exp: g ** x, lin: start + slope * x }))
}
