import { describe, expect, it } from 'vitest'
import { gradProfile, gradVectors, identityError, makeWeights, perLayerFactor, scalarBlock, type Kind, type ResAct } from './resnet'

describe('backpropagation through the stacks', () => {
  it('matches finite differences on the input, for both kinds and every activation', () => {
    const Ws = makeWeights(6, 4, 1.3, 5)
    const x = [0.3, -0.7, 1.1, 0.2]
    const y = [0.5, 0.1, -0.4, 0.9]
    for (const kind of ['plain', 'residual'] as Kind[])
      for (const act of ['tanh', 'sigmoid', 'relu'] as ResAct[]) {
        const { gs } = gradVectors(Ws, kind, act, x, y, 0.4)
        for (let k = 0; k < 4; k++) {
          const e = 1e-6
          const up = gradVectors(Ws, kind, act, x.map((v, i) => (i === k ? v + e : v)), y, 0.4).loss
          const dn = gradVectors(Ws, kind, act, x.map((v, i) => (i === k ? v - e : v)), y, 0.4).loss
          expect(Math.abs((up - dn) / (2 * e) - gs[0][k])).toBeLessThan(1e-5)
        }
      }
  })
  it('a residual stack whose branches are switched off (β = 0) passes the gradient back unchanged', () => {
    const p = gradProfile(20, 'tanh', 1, 'residual', { beta: 0 })
    p.rel.forEach((v) => expect(Math.abs(v - 1)).toBeLessThan(1e-12))
  })
  it('deep plain sigmoid stacks lose almost all of the signal; residual ones keep it', () => {
    const plain = gradProfile(30, 'sigmoid', 1, 'plain')
    const res = gradProfile(30, 'sigmoid', 1, 'residual')
    expect(plain.rel[0]).toBeLessThan(1e-12)
    expect(res.rel[0]).toBeGreaterThan(0.3)
    expect(res.rel[0]).toBeLessThan(3)
  })
  it('plain tanh stacks sit on a knife edge: small weights vanish, large weights explode', () => {
    expect(gradProfile(40, 'tanh', 0.5, 'plain').rel[0]).toBeLessThan(1e-6)
    expect(gradProfile(40, 'tanh', 3, 'plain').rel[0]).toBeGreaterThan(10)
    for (const g of [0.5, 1, 3]) {
      const r = gradProfile(40, 'tanh', g, 'residual').rel[0]
      expect(r).toBeGreaterThan(0.2)
      expect(r).toBeLessThan(5)
    }
  })
  it('per-layer factor is the geometric mean', () => {
    expect(perLayerFactor([0.001, 0.01, 0.1, 1])).toBeCloseTo(0.1, 12)
  })
})

describe('identity and the scalar block', () => {
  it('a residual block is the identity when its branch is zero; a plain one never exactly', () => {
    expect(identityError('residual', 2.3, 0)).toBe(0)
    let best = Infinity
    for (let w = -3; w <= 3; w += 0.05) for (let a = -3; a <= 3; a += 0.05) best = Math.min(best, identityError('plain', w, a))
    expect(best).toBeGreaterThan(1e-3)
    expect(identityError('plain', 0.01, 100)).toBeLessThan(1e-3) // only far outside the box
  })
  it('worked example numbers', () => {
    const b = scalarBlock(1, 1, 0.2)
    expect(b.F).toBeCloseTo(0.1523, 4)
    expect(b.dF).toBeCloseTo(0.084, 3)
    expect(b.dy).toBeCloseTo(1.084, 3)
  })
})
