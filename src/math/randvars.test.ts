import { describe, expect, it } from 'vitest'
import { mulberry32 } from './prob'
import { choose, densityHist, freq, intervalProb, makeDist, normalCdf, sampleStats, type DistId, type Params } from './randvars'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const P: Params = { p: 0.3, n: 10, lam: 3, a: -1, b: 2, mu: 0.5, sigma: 1.2, rate: 1.5 }
const IDS: DistId[] = ['bernoulli', 'binomial', 'poisson', 'uniform', 'gaussian', 'exponential']

/** Numeric sum (discrete) or midpoint integral (continuous) of g(x) weighted by the PMF/PDF. */
function moment(id: DistId, g: (x: number) => number) {
  const d = makeDist(id, P)
  if (d.discrete) {
    let s = 0
    for (let k = 0; k <= d.kmax; k++) s += g(k) * d.f(k)
    return s
  }
  const [lo, hi, n] = [-15, 25, 400000]
  const h = (hi - lo) / n
  let s = 0
  for (let i = 0; i < n; i++) {
    const x = lo + (i + 0.5) * h
    s += g(x) * d.f(x) * h
  }
  return s
}

describe('randvars', () => {
  it('binomial worked example: C(10,3) 0.3^3 0.7^7', () => {
    expect(choose(10, 3)).toBe(120)
    close(makeDist('binomial', P).f(3), 0.266827932, 1e-8)
    close(makeDist('binomial', { ...P, n: 4, p: 0.5 }).f(2), 0.375)
  })
  it('every distribution has total probability 1 and the stated mean and variance', () => {
    for (const id of IDS) {
      const d = makeDist(id, P)
      close(moment(id, () => 1), 1, 1e-4)
      close(moment(id, (x) => x), d.mean, 1e-3)
      close(moment(id, (x) => (x - d.mean) ** 2), d.variance, 1e-3)
    }
  })
  it('CDFs: Gaussian 68% within one sigma, exponential and uniform in closed form', () => {
    close(normalCdf(1) - normalCdf(-1), 0.682689, 1e-6)
    close(normalCdf(0), 0.5, 1e-9)
    close(makeDist('exponential', P).F(1), 1 - Math.exp(-1.5))
    close(makeDist('uniform', P).F(0.5), 0.5)
    close(makeDist('binomial', P).F(10), 1, 1e-12)
  })
  it('interval probability: sum of bars for discrete, area for continuous', () => {
    const b = makeDist('binomial', P)
    close(intervalProb(b, 2.5, 4.2), b.f(3) + b.f(4))
    close(intervalProb(b, 3, 3), b.f(3))
    const g = makeDist('gaussian', { ...P, mu: 0, sigma: 1 })
    close(intervalProb(g, -1, 1), 0.682689, 1e-6)
    expect(intervalProb(g, 0.7, 0.7)).toBe(0)
  })
  it('seeded samples converge to the mean and variance', () => {
    for (const id of IDS) {
      const d = makeDist(id, P)
      const r = mulberry32(7)
      const xs = Array.from({ length: 40000 }, () => d.sample(r))
      const s = sampleStats(xs)
      close(s.mean, d.mean, 0.04 * Math.max(1, Math.sqrt(d.variance)))
      close(s.variance, d.variance, 0.06 * Math.max(1, d.variance))
    }
  })
  it('histograms: frequencies sum to 1 and density bins integrate to 1', () => {
    const xs = [0, 1, 1, 2, 2, 2]
    expect(freq(xs, 3)).toEqual([1 / 6, 2 / 6, 3 / 6, 0])
    const h = densityHist([0.1, 0.2, 0.6, 0.9], 0, 0.5, 2)
    close(h[0] * 0.5 + h[1] * 0.5, 1)
    close(sampleStats([1, 3]).variance, 1)
  })
})
