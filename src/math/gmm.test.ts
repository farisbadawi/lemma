import { describe, expect, it } from 'vitest'
import { agreement2, bestEM, bestKmeans, eStep, ellipse, emRun, gauss, initComps, logLik, mStep, mahal2, resp, threeClusters, twoClusters } from './gmm'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('Gaussian density', () => {
  it('standard 2D normal at its mean is 1/(2π)', () => {
    close(gauss([0, 0], [0, 0], [[1, 0], [0, 1]]), 1 / (2 * Math.PI))
  })
  it('Mahalanobis distance with a diagonal covariance divides each axis by its variance', () => {
    close(mahal2([2, 3], [0, 0], [[4, 0], [0, 9]]), 4 / 4 + 9 / 9)
  })
  it('ellipse points sit at Mahalanobis distance c', () => {
    const S = [[2, 0.8], [0.8, 1]]
    for (const p of ellipse([1, -1], S, 2, 16)) close(mahal2(p, [1, -1], S), 4, 1e-9)
  })
})

describe('E step', () => {
  it('worked example: probe at the origin with the default start', () => {
    const C = initComps([[-2, 0], [2, 0], [0, 2.5]])
    const r = resp([0, 0], C)
    const w = [Math.exp(-2), Math.exp(-2), Math.exp(-3.125)]
    const s = w[0] + w[1] + w[2]
    r.forEach((v, k) => close(v, w[k] / s))
    close(r[0], 0.4302, 1e-4)
    close(r[2], 0.1397, 1e-4)
  })
  it('responsibilities sum to one, even far from every component', () => {
    const C = initComps([[-2, 0], [2, 0]])
    const { R } = eStep([[0, 0], [300, -400], [1, 1]], C)
    for (const r of R) close(r[0] + r[1], 1)
    expect(R[1].every(Number.isFinite)).toBe(true)
  })
})

describe('M step', () => {
  it('one-hot responsibilities reproduce each cluster’s mean and (1/N) covariance', () => {
    const X = [[0, 0], [2, 0], [0, 2], [10, 10], [12, 10]]
    const R = [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]]
    const [a, b] = mStep(X, R, initComps([[0, 0], [1, 1]]), 0)
    close(a.mu[0], 2 / 3)
    close(a.mu[1], 2 / 3)
    close(a.pi, 3 / 5)
    close(b.mu[0], 11)
    close(b.S[0][0], 1)
    close(b.S[1][1], 0)
    close(a.S[0][0], ((2 / 3) ** 2 * 2 + (4 / 3) ** 2) / 3)
  })
})

describe('EM', () => {
  it('log-likelihood never decreases', () => {
    const { X } = threeClusters()
    const { hist } = emRun(X, initComps([[-2, 0], [2, 0], [0, 2.5]]))
    for (let i = 1; i < hist.length; i++) expect(hist[i]).toBeGreaterThanOrEqual(hist[i - 1] - 1e-9)
    expect(hist.length).toBeGreaterThan(3)
  })
  it('recovers the three clusters of Figure 1', () => {
    const { X, y } = threeClusters()
    const { R, C } = emRun(X, initComps([[-2, 0], [2, 0], [0, 2.5]]))
    const lab = R.map((r) => r.indexOf(Math.max(...r)))
    const acc = lab.filter((v, i) => v === y[i]).length / y.length
    expect(acc).toBeGreaterThan(0.95)
    close(C.reduce((s, c) => s + c.pi, 0), 1, 1e-9)
  })
  it('beats k-means on stretched and unequal clusters, ties on round ones', () => {
    for (const id of ['round', 'stretched', 'unequal'] as const) {
      const { X, y } = twoClusters(id)
      const km = agreement2(bestKmeans(X, 2).a, y)
      const g = bestEM(X, 2)
      const gm = agreement2(g.R.map((r) => (r[0] > r[1] ? 0 : 1)), y)
      if (id === 'round') {
        expect(km).toBeGreaterThan(0.97)
        expect(gm).toBeGreaterThan(0.97)
      } else expect(gm).toBeGreaterThan(km + 0.05)
      expect(logLik(X, g.C)).toBeCloseTo(g.ll, 6)
    }
  })
})
