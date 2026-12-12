import { describe, expect, it } from 'vitest'
import { CURVES, density, integrate, riemann, slope } from './integrals'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const sq = (x: number) => x * x

describe('Riemann sums', () => {
  it('worked example: x² on [0, 2] with 4 strips', () => {
    close(riemann(sq, 0, 2, 4, 'left').sum, 1.75)
    close(riemann(sq, 0, 2, 4, 'mid').sum, 2.625)
    close(riemann(sq, 0, 2, 4, 'right').sum, 3.75)
  })
  it('all rules converge; midpoint error falls like 1/n², left like 1/n', () => {
    for (const c of Object.values(CURVES)) close(integrate(c.f, c.a, c.b), c.exact, 1e-5)
    const eL = (n: number) => Math.abs(riemann(sq, 0, 2, n, 'left').sum - 8 / 3)
    const eM = (n: number) => Math.abs(riemann(sq, 0, 2, n, 'mid').sum - 8 / 3)
    close(eL(10) / eL(20), 2, 0.1)
    close(eM(10) / eM(20), 4, 1e-6)
  })
})

describe('densities, CDFs and the fundamental theorem', () => {
  const ds = [density('gauss', 0.5), density('expo', 1.3), density('mix', 0.6)]
  // Split at 0 so the exponential's jump sits on a strip edge.
  const area = (f: (x: number) => number, a: number, b: number) => integrate(f, a, 0, 20000) + integrate(f, 0, b, 20000)
  it('total area 1, and the area up to x is the CDF', () => {
    for (const d of ds) {
      close(area(d.f, -12, 30), 1, 1e-6)
      close(area(d.f, -12, 0.7), d.F(0.7), 1e-6)
    }
    close(density('expo', 1).F(1), 1 - Math.exp(-1))
  })
  it('the slope of the accumulated area is the curve height', () => {
    for (const d of ds) for (const x of [-1, 0.3, 1.7]) close(slope(d.F, x), d.f(x), 1e-6)
  })
  it('expectation is the integral of x p(x)', () => {
    for (const d of ds) close(area((x) => x * d.f(x), -12, 30), d.mean, 1e-5)
    close(density('mix', 0.6).mean, 0.4 * -1.5 + 0.6 * 1.4)
  })
})
