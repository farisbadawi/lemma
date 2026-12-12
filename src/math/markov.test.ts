import { describe, expect, it } from 'vitest'
import { distAfter, metropolisStep, runMetropolis, setRowEntry, stationary, stepDist, targetMean, targetPdf, targetUnnorm, tv } from './markov'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const W = [
  [0.7, 0.2, 0.1],
  [0.3, 0.4, 0.3],
  [0.2, 0.4, 0.4],
]

describe('finite Markov chains', () => {
  it('two steps from Sunny: hand-worked (0.57, 0.26, 0.17)', () => {
    const p2 = distAfter([1, 0, 0], W, 2)
    ;[0.57, 0.26, 0.17].forEach((v, i) => close(p2[i], v, 1e-12))
  })
  it('two-state chain has stationary distribution (5/6, 1/6)', () => {
    const pi = stationary([[0.9, 0.1], [0.5, 0.5]])!
    close(pi[0], 5 / 6)
    close(pi[1], 1 / 6)
  })
  it('stationary distribution is unchanged by a step, and every start converges to it', () => {
    const pi = stationary(W)!
    close(pi.reduce((a, b) => a + b, 0), 1, 1e-12)
    stepDist(pi, W).forEach((v, i) => close(v, pi[i], 1e-12))
    for (const p0 of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) expect(tv(distAfter(p0, W, 40), pi)).toBeLessThan(1e-9)
  })
  it('editing one entry keeps the row a probability distribution', () => {
    const P = setRowEntry(W, 0, 1, 0.5)
    close(P[0][1], 0.5)
    close(P[0].reduce((a, b) => a + b, 0), 1, 1e-12)
    close(P[0][0] / P[0][2], 7, 1e-9) // the other two keep their ratio
    const Q = setRowEntry([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0, 0, 0.4)
    expect(Q[0]).toEqual([0.4, 0.3, 0.3])
    expect(P[1]).toBe(W[1])
  })
})

describe('Metropolis', () => {
  it('target density integrates to 1; mean is 0.7', () => {
    let s = 0
    for (let x = -10; x < 10; x += 0.001) s += targetPdf(x + 0.0005) * 0.001
    close(s, 1, 1e-6)
    close(targetMean, 0.7)
  })
  it('a move uphill is always accepted; downhill with probability equal to the ratio', () => {
    const r = mulberry32(1)
    for (let i = 0; i < 50; i++) {
      const st = metropolisStep(-2, 1, r)
      close(st.alpha, Math.min(1, targetUnnorm(st.proposal) / targetUnnorm(-2)))
      expect(st.accepted).toBe(st.u < st.alpha)
      expect(st.x).toBe(st.accepted ? st.proposal : -2)
    }
  })
  it('a well-tuned chain matches the target mean and bump weights', () => {
    const { xs, rate } = runMetropolis(0, 2.5, 200000, mulberry32(9))
    const m = xs.reduce((a, b) => a + b, 0) / xs.length
    close(m, 0.7, 0.08)
    close(xs.filter((x) => x > 0).length / xs.length, 0.6, 0.02)
    expect(rate).toBeGreaterThan(0.2)
    expect(rate).toBeLessThan(0.7)
  })
  it('acceptance falls as the proposal width grows', () => {
    const rates = [0.1, 1, 10].map((w) => runMetropolis(2.5, w, 20000, mulberry32(4)).rate)
    expect(rates[0]).toBeGreaterThan(rates[1])
    expect(rates[1]).toBeGreaterThan(rates[2])
    expect(rates[0]).toBeGreaterThan(0.9)
    expect(rates[2]).toBeLessThan(0.2)
  })
})
