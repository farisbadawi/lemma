import { describe, expect, it } from 'vitest'
import { bernLik, bernLogLik, bernMAP, bernMLE, bernScore, betaMode, betaPdf, gaussLogLik, gaussMLE, logGamma, posteriorMean, sse } from './mle'
import { normalPdf } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('gamma and beta', () => {
  it('logGamma matches factorials and Γ(1/2) = √π', () => {
    close(logGamma(5), Math.log(24), 1e-12)
    close(logGamma(1), 0, 1e-12)
    close(logGamma(0.5), Math.log(Math.sqrt(Math.PI)), 1e-12)
    close(logGamma(30), Math.log(8.841761993739702e30), 1e-9)
  })
  it('Beta(2, 2) at 0.5 is 1.5; Beta(1, 1) is uniform; densities integrate to 1', () => {
    close(betaPdf(0.5, 2, 2), 1.5, 1e-12)
    close(betaPdf(0.3, 1, 1), 1, 1e-12)
    for (const [a, b] of [[3, 5], [8, 4], [20, 20]]) {
      let s = 0
      for (let i = 0; i < 10000; i++) s += betaPdf((i + 0.5) / 10000, a, b) / 10000
      close(s, 1, 1e-6)
    }
  })
  it('mode of Beta', () => {
    close(betaMode(3, 3), 0.5)
    close(betaMode(8, 4), 0.7)
    expect(betaMode(1, 3)).toBe(0)
    expect(betaMode(1, 1)).toBeNaN()
  })
})

describe('coin likelihood', () => {
  it('7 heads in 10: hand-worked values', () => {
    close(bernLogLik(7, 10, 0.7), 7 * Math.log(0.7) + 3 * Math.log(0.3))
    close(bernLogLik(7, 10, 0.7), -6.1086, 1e-4)
    close(bernLik(7, 10, 0.7), 0.0022236, 1e-7)
    close(bernLik(7, 10, 0.5), 0.0009766, 1e-7)
  })
  it('the maximum is at k/n and the score is zero there', () => {
    let best = 0
    for (let t = 0.001; t < 1; t += 0.001) if (bernLogLik(7, 10, t) > bernLogLik(7, 10, best || 0.001)) best = t
    close(best, 0.7, 1e-3)
    close(bernMLE(7, 10), 0.7)
    close(bernScore(7, 10, 0.7), 0, 1e-12)
  })
  it('all heads: log-likelihood finite at θ = 1 (0·ln 0 = 0)', () => {
    expect(bernLogLik(3, 3, 1)).toBe(0)
    expect(bernLogLik(0, 0, 0.4)).toBe(0)
  })
  it('MAP with a Beta prior uses pseudo-counts', () => {
    close(bernMAP(7, 10, 3, 3), 9 / 14)
    close(bernMAP(7, 10, 2, 2), 8 / 12)
    close(bernMAP(7, 10, 1, 1), 0.7) // flat prior: MAP = MLE
    close(posteriorMean(7, 10, 1, 1), 8 / 12)
  })
})

describe('Gaussian likelihood', () => {
  const xs = [1, 2, 4, 5]
  it('log-likelihood equals the sum of log densities', () => {
    close(gaussLogLik(xs, 2.5, 1.3), xs.reduce((s, x) => s + Math.log(normalPdf(x, 2.5, 1.3)), 0), 1e-12)
  })
  it('MLE: μ̂ = mean, σ̂² = SSE/n, and nothing nearby is higher', () => {
    const { mu, sigma } = gaussMLE(xs)
    close(mu, 3)
    close(sse(xs, 3), 10)
    close(sigma, Math.sqrt(2.5))
    const top = gaussLogLik(xs, mu, sigma)
    for (const [dm, ds] of [[0.01, 0], [-0.01, 0], [0, 0.01], [0, -0.01]]) expect(gaussLogLik(xs, mu + dm, sigma + ds)).toBeLessThan(top)
  })
  it('for any fixed σ, the μ maximizing likelihood minimizes squared error', () => {
    for (const sigma of [0.5, 1, 3]) {
      let best = -Infinity
      let arg = 0
      for (let m = 0; m <= 6; m += 0.01) {
        const l = gaussLogLik(xs, m, sigma)
        if (l > best) [best, arg] = [l, m]
      }
      close(arg, 3, 0.006)
    }
  })
})
