import { describe, expect, it } from 'vitest'
import { ACTS, ACT_IDS, LEAK, Phi, bendNet, blend, erf, gaussSamples, histogram, lowGradIntervals, pushThrough } from './activations'
import { numDeriv } from './optim'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('activation values (hand-worked)', () => {
  it('erf and Φ match tables', () => {
    close(erf(0), 0)
    close(erf(1), 0.8427007929, 2e-7)
    close(erf(-0.5), -0.5204998778, 2e-7)
    close(Phi(0), 0.5)
    close(Phi(1), 0.8413447461, 2e-7)
    close(Phi(-1.96), 0.0249978952, 2e-7)
  })
  it('known values of f and f′', () => {
    close(ACTS.sigmoid.df(0), 0.25)
    close(ACTS.tanh.df(0), 1)
    close(ACTS.tanh.f(1), 0.761594156)
    close(ACTS.tanh.df(1), 0.4199743416)
    close(ACTS.sigmoid.f(2), 0.880797078)
    close(ACTS.sigmoid.df(2), 0.1049935854)
    close(ACTS.gelu.f(0), 0)
    close(ACTS.gelu.df(0), 0.5)
    close(ACTS.gelu.f(1), 0.8413447461, 2e-7)
    close(ACTS.silu.df(0), 0.5)
    expect(ACTS.relu.f(-3)).toBe(0)
    expect(ACTS.relu.df(-3)).toBe(0)
    expect(ACTS.leaky.f(-3)).toBeCloseTo(-3 * LEAK)
    expect(ACTS.leaky.df(-3)).toBe(LEAK)
  })
  it('every analytic derivative matches a finite difference', () => {
    for (const id of ACT_IDS)
      for (const z of [-4, -2.5, -1.3, -0.4, 0.3, 0.9, 2.2, 4.5]) close(ACTS[id].df(z), numDeriv(ACTS[id].f, z), 2e-5)
  })
  it('blend at t = 0 is the identity, at t = 1 the activation', () => {
    close(blend('relu', 0)(-2), -2)
    close(blend('relu', 1)(-2), 0)
    close(blend('tanh', 0.5)(1), 0.5 + 0.5 * Math.tanh(1))
  })
})

describe('saturating regions', () => {
  it('ReLU is flat for all z < 0', () => {
    const iv = lowGradIntervals(ACTS.relu.df, -5, 5)
    expect(iv.length).toBe(1)
    close(iv[0][0], -5)
    close(iv[0][1], 0, 1e-6)
  })
  it('tanh saturates beyond |z| = atanh(√0.95)', () => {
    const edge = Math.atanh(Math.sqrt(0.95))
    const iv = lowGradIntervals(ACTS.tanh.df, -5, 5)
    expect(iv.length).toBe(2)
    close(iv[0][1], -edge, 1e-6)
    close(iv[1][0], edge, 1e-6)
  })
  it('leaky ReLU (slope 0.1) never counts as near zero', () => {
    expect(lowGradIntervals(ACTS.leaky.df, -5, 5)).toEqual([])
  })
})

describe('pushing a Gaussian through', () => {
  const eps = gaussSamples(20000, 3)
  it('ReLU zero-gradient fraction matches Φ(−μ/σ)', () => {
    for (const [mu, sd] of [[0, 1], [0.5, 1], [-1, 0.5], [2, 3]]) close(pushThrough('relu', mu, sd, eps).fracLow, Phi(-mu / sd), 0.015)
  })
  it('sigmoid output of N(0,1) has mean 0.5 by symmetry', () => {
    close(pushThrough('sigmoid', 0, 1, eps).meanOut, 0.5, 0.01)
  })
  it('histogram counts everything inside the range', () => {
    const h = histogram([0, 0.1, 0.5, 0.99, 1, 2], 0, 1, 4)
    expect(h.counts).toEqual([2, 0, 1, 2])
    close(h.width, 0.25)
  })
})

describe('bend network', () => {
  it('worked example at x = (1, 0.5) with c = −1.2', () => {
    const r = bendNet(ACTS.relu.f, -1.2, 1, 0.5)
    close(r.h1, 1.5)
    close(r.h2, 0)
    close(r.g, 0.3)
    const lin = bendNet((z) => z, -1.2, 1, 0.5)
    close(lin.g, -0.2)
  })
})
