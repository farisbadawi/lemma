import { describe, expect, it } from 'vitest'
import { KIDNEY, TEMP, bands, confounded, drawIntervals, fit, normCdf, overallRate, partialCorr, pearson, tCdf, tQuantile, withinCorr, zQuantile } from './causation'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('correlation', () => {
  it('perfect lines give ±1; constant data gives NaN', () => {
    close(pearson([1, 2, 3], [2, 4, 6]), 1)
    close(pearson([1, 2, 3], [3, 2, 1]), -1)
    expect(pearson([1, 1, 1], [1, 2, 3])).toBeNaN()
  })
  it('hand-worked r for four points', () => {
    // centred x: −1.5, −0.5, 0.5, 1.5; centred y: −1, −1, 1, 1 → r = 4 / √(5 · 4)
    close(pearson([1, 2, 3, 4], [1, 1, 3, 3]), 4 / Math.sqrt(20))
    const { a, b } = fit([1, 2, 3, 4], [1, 1, 3, 3])
    close(b, 0.8)
    close(a, 0)
  })
  it('confounded data: strong raw correlation that vanishes after adjusting for temperature', () => {
    const { T, ice, drown } = confounded(4000, 0)
    expect(pearson(ice, drown)).toBeGreaterThan(0.6)
    expect(Math.abs(partialCorr(ice, drown, T))).toBeLessThan(0.05)
    const r1 = withinCorr(ice, drown, bands(T, 1, ...TEMP))
    const r5 = withinCorr(ice, drown, bands(T, 5, ...TEMP))
    const r10 = withinCorr(ice, drown, bands(T, 10, ...TEMP))
    close(r1, pearson(ice, drown), 1e-12)
    expect(r5).toBeLessThan(r1)
    expect(r10).toBeLessThan(r5)
    expect(r10).toBeLessThan(0.15)
  })
  it('a real causal effect survives adjustment', () => {
    const { T, ice, drown } = confounded(4000, 0.3)
    expect(partialCorr(ice, drown, T)).toBeGreaterThan(0.3)
  })
})

describe("Simpson's paradox", () => {
  it('A wins in each group but loses overall (kidney stones)', () => {
    const A = KIDNEY.A
    const B = KIDNEY.B
    expect(A.easy).toBeGreaterThan(B.easy)
    expect(A.hard).toBeGreaterThan(B.hard)
    close(overallRate(A.easy, A.hard, A.hardShare), 273 / 350, 1e-12)
    close(overallRate(B.easy, B.hard, B.hardShare), 289 / 350, 1e-12)
    expect(overallRate(A.easy, A.hard, 0.5)).toBeGreaterThan(overallRate(B.easy, B.hard, 0.5))
  })
})

describe('normal and t quantiles', () => {
  it('standard values', () => {
    close(normCdf(0), 0.5, 1e-7)
    close(normCdf(1.959964), 0.975, 1e-6)
    close(zQuantile(0.975), 1.959964, 1e-4)
    close(tQuantile(0.975, 1), 12.7062, 1e-3)
    close(tQuantile(0.975, 9), 2.2622, 1e-3)
    close(tQuantile(0.975, 29), 2.0452, 1e-3)
    close(tQuantile(0.995, 4), 4.6041, 1e-3)
    close(tCdf(1.96, 2), 0.5 + 1.96 / (2 * Math.sqrt(2 + 1.96 ** 2)), 1e-6)
  })
  it('t intervals cover 95% even for n = 3; z with s does not', () => {
    const t = drawIntervals(20000, 3, 0.95, true, 10, 3, mulberry32(1))
    const z = drawIntervals(20000, 3, 0.95, false, 10, 3, mulberry32(1))
    close(t.filter((c) => c.covers).length / 20000, 0.95, 0.01)
    close(z.filter((c) => c.covers).length / 20000, 0.811, 0.015)
  })
})
