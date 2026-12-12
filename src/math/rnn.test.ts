import { describe, expect, it } from 'vitest'
import { bptt, finalFrom, noiseSeq, rnnForward, type Rnn } from './rnn'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('recurrent network', () => {
  it('forward pass matches a hand computation', () => {
    const p: Rnn = { w: 0.8, u: 1, b: 0, act: 'tanh' }
    const { h } = rnnForward([1, -0.5, 0.5], p)
    close(h[1], Math.tanh(1))
    close(h[2], Math.tanh(0.8 * Math.tanh(1) - 0.5))
    close(h[3], Math.tanh(0.8 * h[2] + 0.5))
  })

  it('BPTT equals finite differences of h_T with respect to every h_t', () => {
    for (const act of ['tanh', 'linear'] as const) {
      const p: Rnn = { w: 1.3, u: 0.7, b: 0.2, act }
      const xs = [0.4, -1, 0.3, 0.8, -0.2, 0.1]
      const { h, g } = bptt(xs, p)
      for (let t = 0; t <= xs.length; t++) {
        const e = 1e-6
        const num = (finalFrom(xs, p, t, h[t] + e) - finalFrom(xs, p, t, h[t] - e)) / (2 * e)
        close(g[t], num, 1e-6)
      }
      expect(g[xs.length]).toBe(1)
    }
  })

  it('linear recurrence gives exactly w^(T−t); tanh is bounded by |w|^(T−t)', () => {
    const xs = noiseSeq(12, 0.8, 5)
    const lin = bptt(xs, { w: 1.2, u: 1, b: 0, act: 'linear' })
    lin.g.forEach((gt, t) => close(gt, 1.2 ** (12 - t), 1e-9))
    const th = bptt(xs, { w: 1.2, u: 1, b: 0, act: 'tanh' })
    th.g.forEach((gt, t) => expect(Math.abs(gt)).toBeLessThanOrEqual(1.2 ** (12 - t) + 1e-12))
    const small = bptt(xs, { w: 0.5, u: 1, b: 0, act: 'tanh' })
    expect(Math.abs(small.g[0])).toBeLessThan(0.5 ** 12)
  })

  it('a silent sequence keeps tanh in its linear regime, so the gradient is w^n', () => {
    const r = bptt(new Array(8).fill(0), { w: 1.5, u: 1, b: 0, act: 'tanh' })
    close(r.g[0], 1.5 ** 8)
  })
})
