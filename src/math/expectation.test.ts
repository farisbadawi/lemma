import { describe, expect as want, it } from 'vitest'
import { covStats, diceSum, expect, msdAbout, setProb, variance, type Pt } from './expectation'

const close = (a: number, b: number, tol = 1e-9) => want(Math.abs(a - b)).toBeLessThan(tol)
const xs = [2, 3, 5, 6, 9]
const ps = [0.2, 0.2, 0.2, 0.2, 0.2]

describe('expectation and variance', () => {
  it('worked example: masses at 2, 3, 5, 6, 9 balance at 5 with variance 6', () => {
    close(expect(xs, ps), 5)
    close(variance(xs, ps), 6)
    close(expect(xs.map((x) => x * x), ps) - 25, 6) // E[X²] − μ²
  })
  it('average squared distance from c is Var + (μ − c)², smallest at the mean', () => {
    for (const c of [0, 3.5, 5, 7.2]) close(msdAbout(xs, ps, c), 6 + (5 - c) ** 2)
  })
  it('linearity: E[aX + b] = aE[X] + b and Var(aX + b) = a² Var(X)', () => {
    const ys = xs.map((x) => 3 * x - 4)
    close(expect(ys, ps), 3 * 5 - 4)
    close(variance(ys, ps), 9 * 6)
  })
  it('setProb keeps a valid distribution', () => {
    const q = setProb(ps, 1, 0.6)
    close(q[1], 0.6)
    close(q.reduce((s, v) => s + v, 0), 1)
    close(q[0], 0.1)
    close(setProb([1, 0, 0], 0, 0.4)[2], 0.3)
  })
})

describe('sums of dice and covariance', () => {
  it('E[X + Y] = 7 under every coupling; the variance depends on Cov(X, Y)', () => {
    const vd = 35 / 12
    const cases = [
      ['indep', 0],
      ['same', vd],
      ['opposite', -vd],
    ] as const
    for (const [c, cov] of cases) {
      const r = diceSum(c)
      close(r.mean, 7)
      close(r.cov, cov)
      close(r.variance, 2 * vd + 2 * cov)
      close(r.pmf.reduce((s, v) => s + v, 0), 1)
    }
  })
  it('covariance is the average signed rectangle; correlation is unit-free', () => {
    const P: Pt[] = [[1, 1], [2, 3], [3, 2], [4, 4]]
    const s = covStats(P)
    close(s.mx, 2.5)
    close(s.cov, (1.5 * 1.5 + -0.5 * 0.5 + 0.5 * -0.5 + 1.5 * 1.5) / 4)
    close(s.corr, s.cov / Math.sqrt(s.vx * s.vy))
    const t = covStats(P.map(([x, y]) => [100 * x, y] as Pt))
    close(t.cov, 100 * s.cov, 1e-9)
    close(t.corr, s.corr, 1e-12)
    close(covStats([[-1, 1], [0, 0], [1, 1]]).cov, 0) // U shape: dependent, yet zero covariance
  })
})
