import { describe, expect, it } from 'vitest'
import { POPS, binsFor, drawSample, fractionWithin, histogram, meanOf, sdOf, spreadBySim, standardError, toDensity } from './clt'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('populations', () => {
  it('stated mean and sd match a large simulation', () => {
    for (const pop of Object.values(POPS)) {
      const xs = drawSample(pop, 200000, mulberry32(7))
      close(meanOf(xs), pop.mean, 0.02 * Math.max(1, pop.sd))
      close(sdOf(xs), pop.sd, 0.02 * Math.max(1, pop.sd))
    }
  })
  it('hand-worked moments: die and two-bump mixture', () => {
    close(POPS.die.sd ** 2, 35 / 12)
    close(POPS.bimodal.mean, 2.6)
    close(POPS.bimodal.sd ** 2, 4.312)
    close(POPS.coin.sd, Math.sqrt(0.21))
  })
  it('continuous densities integrate to about 1 over their domain', () => {
    for (const pop of [POPS.exp, POPS.bimodal]) {
      const [a, b] = [pop.dom[0] - 3, pop.dom[1] + 3]
      let s = 0
      const N = 20000
      for (let i = 0; i < N; i++) s += pop.pdf!(a + ((i + 0.5) * (b - a)) / N) * ((b - a) / N)
      close(s, 1, 1e-3)
    }
  })
})

describe('sample means', () => {
  it('standard error: sigma 12, n 36 gives 2', () => {
    expect(standardError(12, 36)).toBe(2)
  })
  it('spread of the mean shrinks like sigma / sqrt(n); the sum grows like sigma sqrt(n)', () => {
    const [m1, m16] = spreadBySim(POPS.exp, [1, 16], 20000, mulberry32(3))
    close(m1, 1, 0.03)
    close(m16, 0.25, 0.01)
    const [s16] = spreadBySim(POPS.die, [16], 20000, mulberry32(4), 'sum')
    close(s16, POPS.die.sd * 4, 0.1)
  })
  it('about 95% of means of n = 30 exponential draws fall within 2 SE', () => {
    const r = mulberry32(11)
    const means = Array.from({ length: 20000 }, () => meanOf(drawSample(POPS.exp, 30, r)))
    close(fractionWithin(means, 1, standardError(1, 30)), 0.954, 0.01)
  })
})

describe('histogram bins', () => {
  it('discrete means land in the middle of bins (never on an edge)', () => {
    for (const n of [1, 2, 3, 7, 50]) {
      const b = binsFor(POPS.die, n)
      expect(b.e0).toBeLessThanOrEqual(POPS.die.dom[0] + 1e-12)
      for (let k = n; k <= 6 * n; k++) {
        const pos = (k / n - b.e0) / (1 / n)
        expect(Math.abs(pos - Math.round(pos))).toBeGreaterThan(0.4)
      }
    }
  })
  it('density of a die with n = 1 is 1/6 per unit', () => {
    const r = mulberry32(5)
    const xs = drawSample(POPS.die, 60000, r)
    const b = binsFor(POPS.die, 1)
    const d = toDensity(histogram(xs, b), xs.length, b.bw)
    expect(b.bw).toBe(1)
    for (const v of d) close(v, 1 / 6, 0.01)
  })
  it('counts ignore out-of-range values', () => {
    expect(histogram([-1, 0.1, 0.2, 9], { e0: 0, bw: 0.5, k: 2 })).toEqual([2, 0])
  })
})
