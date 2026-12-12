import { describe, expect, it } from 'vitest'
import { EXP_LIMITS, ceNaive, ceStable, naiveSoftmax, runningLik, stableSoftmax, tokenProbs } from './lse'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('softmax', () => {
  it('worked example: logits (1000, 999, 998, −1000)', () => {
    const z = [1000, 999, 998, -1000]
    const n = naiveSoftmax(z, 64)
    expect(n.S).toBe(Infinity)
    expect(n.p.slice(0, 3).every(Number.isNaN)).toBe(true)
    const s = stableSoftmax(z, 64)
    const S = 1 + Math.exp(-1) + Math.exp(-2)
    close(s.S, S)
    close(s.p[0], 1 / S)
    close(s.p[1], Math.exp(-1) / S)
    expect(s.p[3]).toBe(0)
    close(s.lse, 1000 + Math.log(S))
    close(ceStable(z, 1, 64), 1 + Math.log(S), 1e-9)
    close(ceStable(z, 3, 64), 2000 + Math.log(S), 1e-9)
    expect(ceNaive(z, 3, 64)).toBe(Infinity)
    expect(ceNaive(z, 1, 64)).toBeNaN()
  })
  it('shift invariance: same probabilities as logits (2, 1, 0, −1998)', () => {
    const a = stableSoftmax([1000, 999, 998, -1000], 64).p
    const b = naiveSoftmax([2, 1, 0, -1998], 64).p
    a.forEach((v, i) => close(v, b[i], 1e-15))
  })
  it('float32 overflows much earlier than float64', () => {
    expect(naiveSoftmax([89, 0], 32).S).toBe(Infinity)
    expect(naiveSoftmax([89, 0], 64).S).toBeLessThan(Infinity)
    expect(stableSoftmax([89, 0], 32).p[0]).toBeCloseTo(1, 6)
    close(EXP_LIMITS[32].over, 88.7228, 1e-3)
    close(EXP_LIMITS[64].over, 709.7827, 1e-3)
  })
  it('all very negative logits: naive gives 0/0 = NaN, stable is fine', () => {
    const z = [-1000, -1001, -1003]
    expect(naiveSoftmax(z, 64).p.every(Number.isNaN)).toBe(true)
    const s = stableSoftmax(z, 64)
    close(s.p.reduce((a, b) => a + b, 0), 1, 1e-15)
    expect(s.lse).toBeGreaterThan(-1000)
    expect(s.lse).toBeLessThan(-1000 + Math.log(3))
  })
  it('log-softmax equals log of softmax for moderate logits', () => {
    const z = [0.3, -1.2, 2.5, 0]
    const s = stableSoftmax(z, 64)
    s.logp.forEach((v, i) => close(v, Math.log(s.p[i]), 1e-12))
    close(ceNaive(z, 2, 64), ceStable(z, 2, 64), 1e-12)
  })
  it('e^x underflow limit: just above is positive, just below is zero', () => {
    expect(Math.exp(EXP_LIMITS[64].under + 0.01)).toBeGreaterThan(0)
    expect(Math.exp(EXP_LIMITS[64].under - 0.01)).toBe(0)
    expect(Math.fround(Math.exp(EXP_LIMITS[32].under - 0.01))).toBe(0)
  })
})

describe('products of probabilities', () => {
  it('the direct product underflows to 0, the log-sum stays finite', () => {
    const run = runningLik(tokenProbs(1000), 64)
    expect(run[1000].prod).toBe(0)
    expect(Number.isFinite(run[1000].logsum)).toBe(true)
    const k = run.findIndex((r) => r.prod === 0)
    expect(k).toBeGreaterThan(100)
    close(run[10].logsum, Math.log(run[10].prod), 1e-9)
    const r32 = runningLik(tokenProbs(1000), 32)
    expect(r32.findIndex((r) => r.prod === 0)).toBeLessThan(k)
  })
})
