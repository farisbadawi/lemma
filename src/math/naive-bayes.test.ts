import { describe, expect, it } from 'vitest'
import { HAM_COUNTS, SPAM_COUNTS, VOCAB, classCorrelation, fitGNB, fromLogOdds, gnbLogOdds, logNormal, spamLogOdds, wordProbs, type CPt } from './naive-bayes'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const email = (...words: string[]) => VOCAB.map((w) => words.includes(w))

describe('multinomial naive Bayes spam filter', () => {
  it('α = 1 gives the round probabilities used in the lesson', () => {
    const ps = wordProbs(SPAM_COUNTS, 1)
    const ph = wordProbs(HAM_COUNTS, 1)
    close(ps[VOCAB.indexOf('free')], 0.25)
    close(ph[VOCAB.indexOf('free')], 0.03)
    close(ps[VOCAB.indexOf('lunch')], 0.01)
    close(ps.reduce((a, b) => a + b, 0), 1)
    close(ph.reduce((a, b) => a + b, 0), 1)
  })
  it('worked example: "free money meeting" has odds exactly 2, so P(spam) = 2/3', () => {
    const r = spamLogOdds(email('free', 'money', 'meeting'), 1)
    close(r.prior, Math.log(2 / 3))
    close(r.terms[0].e, Math.log(0.25 / 0.03))
    close(r.total, Math.log(2), 1e-12)
    close(r.posterior, 2 / 3, 1e-12)
    expect(r.cum).toHaveLength(4)
  })
  it('an empty email returns the prior', () => {
    const r = spamLogOdds(email(), 1)
    close(r.posterior, 0.4)
  })
  it('without smoothing one unseen word vetoes everything', () => {
    const r = spamLogOdds(email('free', 'winner', 'money', 'lunch'), 0)
    expect(r.total).toBe(-Infinity)
    expect(r.posterior).toBe(0)
    const clash = spamLogOdds([true, true], 0, [1, 0], [0, 1])
    expect(clash.total).toBeNaN()
  })
  it('heavy smoothing pulls every word toward 1/V and the evidence toward 0', () => {
    const r = spamLogOdds(email('free', 'winner'), 1e6)
    close(r.total, r.prior, 1e-4)
  })
  it('fromLogOdds is the sigmoid and safe at infinity', () => {
    close(fromLogOdds(0), 0.5)
    close(fromLogOdds(Math.log(3)), 0.75)
    expect(fromLogOdds(-Infinity)).toBe(0)
    expect(fromLogOdds(800)).toBe(1)
  })
})

describe('Gaussian naive Bayes', () => {
  const pts: CPt[] = [
    { x: -2, y: 0, c: 0 },
    { x: -1, y: 1, c: 0 },
    { x: -3, y: -1, c: 0 },
    { x: 2, y: 0, c: 1 },
    { x: 1, y: -1, c: 1 },
    { x: 3, y: 1, c: 1 },
  ]
  it('fits per-class means and variances', () => {
    const [a, b] = fitGNB(pts)
    expect(a.mu).toEqual([-2, 0])
    expect(b.mu).toEqual([2, 0])
    close(a.v[0], 2 / 3 + 0.02)
    close(a.prior, 0.5)
  })
  it('log-odds is the sum of prior and per-feature evidence; mirror-symmetric data gives 0.5 at the midpoint', () => {
    const m = fitGNB(pts)
    const r = gnbLogOdds(m, 0, 0.3)
    close(r.total, r.prior + r.f1 + r.f2)
    close(r.f1, 0)
    close(fromLogOdds(gnbLogOdds(m, 0, 0).total), 0.5)
    expect(gnbLogOdds(m, 1.5, 0).total).toBeGreaterThan(0)
  })
  it('log normal density matches the closed form', () => {
    close(logNormal(0, 0, 1), -0.5 * Math.log(2 * Math.PI))
    close(Math.exp(logNormal(1, 0, 1)), Math.exp(-0.5) / Math.sqrt(2 * Math.PI))
  })
  it('correlation detects tilted classes', () => {
    const tilted: CPt[] = [0, 1, 2, 3].map((t) => ({ x: t, y: t + (t % 2) * 0.1, c: 0 }))
    expect(classCorrelation(tilted, 0)).toBeGreaterThan(0.99)
    close(classCorrelation(pts, 0), 1)
  })
})
