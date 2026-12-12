import { describe, expect, it } from 'vitest'
import { axisStats, chainGrad, dropout, dropoutMask, dropoutMean, gradNorms, normalize } from './norm-dropout'
import { mulberry32, randn } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('batch norm and layer norm', () => {
  const X = [
    [1, 10],
    [3, 20],
    [5, 60],
  ]
  it('batch norm standardizes each column (hand-worked: column 1 is 1, 3, 5)', () => {
    const { Y, mu, v } = normalize(X, 'batch', 1, 0, 0)
    close(mu[0], 3)
    close(v[0], 8 / 3)
    close(Y[0][0], -2 / Math.sqrt(8 / 3))
    const s = axisStats(Y)
    s.colMean.forEach((m) => close(m, 0))
    s.colVar.forEach((x) => close(x, 1))
  })
  it('layer norm standardizes each row', () => {
    const { Y, mu } = normalize(X, 'layer', 1, 0, 0)
    close(mu[1], 11.5)
    const s = axisStats(Y)
    s.rowMean.forEach((m) => close(m, 0))
    s.rowVar.forEach((x) => close(x, 1))
    // a 2-feature row always becomes (−1, 1)
    close(Y[0][0], -1)
    close(Y[0][1], 1)
  })
  it('γ and β set the new standard deviation and mean', () => {
    const { Y } = normalize(X, 'batch', 2, 0.5, 0)
    const s = axisStats(Y)
    s.colMean.forEach((m) => close(m, 0.5))
    s.colVar.forEach((x) => close(x, 4))
  })
  it('ε keeps a constant group finite', () => {
    const { Y } = normalize([[2, 2, 2]], 'layer')
    Y[0].forEach((y) => expect(y).toBe(0))
  })
})

describe('dropout', () => {
  it('mask drops about a fraction p and inverted scaling keeps survivors at a/(1−p)', () => {
    const m = dropoutMask(10000, 0.3, mulberry32(1))
    const kept = m.reduce((s, x) => s + x, 0) / m.length
    expect(Math.abs(kept - 0.7)).toBeLessThan(0.02)
    expect(dropout([2, 4], [1, 0], 0.5)).toEqual([4, 0])
    expect(dropout([2, 4], [1, 0], 0.5, false)).toEqual([2, 0])
  })
  it('expected value: inverted dropout preserves a; plain dropout shrinks it by 1 − p', () => {
    const a = [1, 2, 3]
    const inv = dropoutMean(a, 0.5, 20000, 3)
    const raw = dropoutMean(a, 0.5, 20000, 3, false)
    inv.forEach((x, i) => expect(Math.abs(x - a[i]) / a[i]).toBeLessThan(0.05))
    raw.forEach((x, i) => expect(Math.abs(x - 0.5 * a[i]) / a[i]).toBeLessThan(0.05))
  })
})

describe('residual gradient flow', () => {
  it('scalar chain: 0.5^10 vanishes, (1 + 0.5)^10 does not', () => {
    close(chainGrad(0.5, 10, false), 0.0009765625)
    close(chainGrad(0.5, 10, true), 57.6650390625)
  })
  it('small weights: plain gradient vanishes with depth, residual stays near 1', () => {
    const plain = gradNorms(30, 16, 0.5, 7, false)
    const res = gradNorms(30, 16, 0.5, 7, true, 1 / Math.sqrt(30))
    expect(plain[30]).toBe(1)
    expect(plain[0]).toBeLessThan(1e-6)
    expect(res[0]).toBeGreaterThan(0.3)
    expect(res[0]).toBeLessThan(5)
  })
  it('matches a finite-difference derivative on a width-1, depth-2 stack', () => {
    // Rebuild the same weights and input from the seed: two weights, then h0.
    const r = mulberry32(11)
    const w = [randn(r) * 1.3, randn(r) * 1.3]
    const h0 = randn(r)
    for (const residual of [false, true]) {
      const f = (x: number) => w.reduce((h, wl) => (residual ? h + Math.tanh(wl * h) : Math.tanh(wl * h)), x)
      const fd = (f(h0 + 1e-6) - f(h0 - 1e-6)) / 2e-6
      close(gradNorms(2, 1, 1.3, 11, residual)[0], Math.abs(fd), 1e-6)
    }
  })
})
