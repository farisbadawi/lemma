// Probability helpers and a seeded random number generator (so demos are reproducible).

/** mulberry32: a tiny, fast, seedable PRNG returning floats in [0, 1). */
export function mulberry32(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Standard normal sample via Box–Muller. */
export function randn(r: () => number) {
  const u = Math.max(r(), 1e-12)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r())
}

export const normalPdf = (x: number, mu = 0, sigma = 1) => Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI))

/**
 * Bayes' theorem for a binary test.
 *  P(D|+) = P(+|D)P(D) / [P(+|D)P(D) + P(+|¬D)P(¬D)]
 */
export function bayesTest(prior: number, sensitivity: number, specificity: number) {
  const tp = sensitivity * prior
  const fp = (1 - specificity) * (1 - prior)
  const fn = (1 - sensitivity) * prior
  const tn = specificity * (1 - prior)
  const pPos = tp + fp
  return { tp, fp, fn, tn, pPos, posterior: pPos > 0 ? tp / pPos : 0, negPosterior: fn + tn > 0 ? fn / (fn + tn) : 0 }
}
