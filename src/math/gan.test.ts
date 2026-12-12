import { describe, expect, it } from 'vitest'
import { ZBANK, dLogit, dLogitDx, dStar, disc0, dLoss, gen0, genJac, genX, ganInit, histogram, realPdf, round, valueAtOptimum, type GanState } from './gan'
import { normalPdf } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)
const train = (s: GanState, real: 'one' | 'two', n: number) => {
  for (let i = 0; i < n; i++) s = round(s, real, 2, 1, 0.05, true)
  return ZBANK.slice(0, 500).map((z) => genX(s.kind, s.th, z))
}

describe('GAN pieces', () => {
  it('real densities integrate to 1', () => {
    for (const k of ['one', 'two'] as const) {
      let a = 0
      for (let x = -10; x < 10; x += 0.01) a += realPdf(k, x) * 0.01
      close(a, 1, 1e-4)
    }
  })
  it('discriminator slope matches finite differences', () => {
    const D = { w: disc0().w.map((_, k) => Math.sin(k)), c: 0.3 }
    for (const x of [-2.2, 0, 0.7, 3.1]) close(dLogitDx(D, x), (dLogit(D, x + 1e-5) - dLogit(D, x - 1e-5)) / 2e-5, 1e-5)
  })
  it('generator Jacobian matches finite differences', () => {
    const th = gen0('mlp', 3)
    for (const z of [-1.3, 0.2, 2]) {
      const J = genJac('mlp', th, z)
      th.forEach((_, k) => {
        const p = [...th]
        const m = [...th]
        p[k] += 1e-6
        m[k] -= 1e-6
        close(J[k], (genX('mlp', p, z) - genX('mlp', m, z)) / 2e-6, 1e-6)
      })
    }
    expect(genJac('linear', [2, 1], 0.5)).toEqual([0.5, 1])
  })
  it('an untrained discriminator scores ½ everywhere, giving D loss 2 ln 2', () => {
    close(dLoss(disc0(), [1, 2], [3, -1]), 2 * Math.log(2))
  })
  it('histogram is a density', () => {
    const h = histogram(ZBANK, -6, 6, 60)
    close(h.reduce((s, v) => s + v * 0.2, 0), 1, 1e-9)
  })
})

describe('optimal discriminator and the value of the game', () => {
  it('D* = p_data / (p_data + p_g)', () => {
    expect(dStar(0.3, 0.1)).toBeCloseTo(0.75, 12)
    expect(dStar(0.2, 0.2)).toBe(0.5)
  })
  it('V(D*, G) = −log 4 exactly when p_g = p_data, and JSD → ln 2 when they do not overlap', () => {
    const pd = (x: number) => realPdf('one', x)
    close(valueAtOptimum(pd, pd).V, -Math.log(4), 1e-6)
    close(valueAtOptimum(pd, pd).jsd, 0, 1e-6)
    const far = valueAtOptimum(pd, (x) => normalPdf(x, -6, 0.6))
    close(far.jsd, Math.log(2), 1e-3)
    const near = valueAtOptimum(pd, (x) => normalPdf(x, 1, 0.6))
    expect(near.jsd).toBeGreaterThan(0)
    expect(near.jsd).toBeLessThan(far.jsd)
  })
})

describe('training (the figure presets)', () => {
  it('a linear generator learns one bump: mean 1.5, spread 0.6', () => {
    const xs = train(ganInit('linear', 1), 'one', 600)
    const m = xs.reduce((a, b) => a + b, 0) / xs.length
    const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length)
    expect(Math.abs(m - 1.5)).toBeLessThan(0.1)
    expect(Math.abs(sd - 0.6)).toBeLessThan(0.1)
  })
  it('an MLP generator collapses onto one of two bumps from seed 1, but covers both from seed 3', () => {
    const left = (xs: number[]) => xs.filter((x) => x < 0).length / xs.length
    expect(left(train(ganInit('mlp', 1), 'two', 600))).toBeGreaterThan(0.97)
    const both = left(train(ganInit('mlp', 3), 'two', 600))
    expect(both).toBeGreaterThan(0.4)
    expect(both).toBeLessThan(0.6)
  })
})
