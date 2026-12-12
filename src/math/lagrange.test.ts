import { describe, expect, it } from 'vitest'
import { BOWL, CIRCLE, LINE, PRESETS, PRODUCT, constrainedOpt, lagrangeAt, quad, ridge, slopeAlong, solveL1, solveL2 } from './lagrange'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('Lagrange conditions', () => {
  it('worked example: bowl on the unit circle, min at (0.8, 0.6) with λ = −1.5, max at (−0.8, −0.6) with λ = 3.5', () => {
    const m = constrainedOpt(BOWL, CIRCLE, 1)
    close(m.p[0], 0.8)
    close(m.p[1], 0.6)
    close(m.lambda, -1.5)
    close(m.f, 2.25)
    const M = constrainedOpt(BOWL, CIRCLE, 1, 'max')
    close(M.p[0], -0.8)
    close(M.p[1], -0.6)
    close(M.lambda, 3.5)
  })
  it('bowl on the line x + y = 1: (0.75, 0.25), λ = −2.5', () => {
    const m = constrainedOpt(BOWL, LINE, 1)
    close(m.p[0], 0.75)
    close(m.p[1], 0.25)
    close(m.lambda, -2.5)
  })
  it('xy on x² + y² = 2: min −1 with λ = −½, max 1 with λ = ½', () => {
    const m = constrainedOpt(PRODUCT, CIRCLE, 2)
    close(m.f, -1)
    close(m.lambda, -0.5)
    const M = constrainedOpt(PRODUCT, CIRCLE, 2, 'max')
    close(M.f, 1)
    close(M.lambda, 0.5)
  })
  it('check question: x + y on x² + y² = 2 has minimum −2 at (−1, −1) with λ = −½', () => {
    const lin = { id: 'sum', tex: 'x+y', f: (x: number, y: number) => x + y, grad: () => [1, 1] }
    const m = constrainedOpt(lin, CIRCLE, 2)
    close(m.f, -2)
    close(m.p[0], -1)
    close(m.lambda, -0.5)
  })
  it('at the optimum ∇f is parallel to ∇g and the slope along the curve vanishes', () => {
    for (const P of PRESETS) {
      const m = constrainedOpt(P.obj, P.con, P.c)
      const L = lagrangeAt(P.obj, P.con, m.p)
      close(L.along, 0, 1e-6)
      expect(Math.min(L.angle, 180 - L.angle)).toBeLessThan(1e-3)
      close(slopeAlong(P.obj, P.con, m.s, P.c), 0, 1e-6)
    }
  })
  it('λ is the sensitivity of the best value to the constraint level: df*/dc = λ', () => {
    for (const P of PRESETS)
      for (const c of [P.c, (P.cRange[0] + P.cRange[1]) / 2]) {
        const h = 1e-4
        const d = (constrainedOpt(P.obj, P.con, c + h).f - constrainedOpt(P.obj, P.con, c - h).f) / (2 * h)
        close(d, constrainedOpt(P.obj, P.con, c).lambda, 1e-4)
      }
  })
  it('curve parameterizations stay on the curve and invert', () => {
    for (const con of [CIRCLE, LINE])
      for (const s of [-1.2, 0.4, 2.0]) {
        const p = con.at(s, 1.7)
        close(con.g(p[0], p[1]), 1.7, 1e-12)
        close(con.param(p[0], p[1], 1.7), s, 1e-12)
      }
  })
})

describe('regularization as a constraint', () => {
  const A = [
    [1, 0.45],
    [0.45, 0.7],
  ]
  const c = [2.2, 0.9]
  it('L2: the constrained solution equals the ridge solution with the reported μ, on the circle', () => {
    const s = solveL2(A, c, 1.2)
    expect(s.active).toBe(true)
    close(Math.hypot(s.w[0], s.w[1]), 1.2, 1e-9)
    const w = ridge(A, c, s.mu)
    close(w[0], s.w[0], 1e-9)
    close(w[1], s.w[1], 1e-9)
    expect(s.mu).toBeGreaterThan(0)
  })
  it('inactive constraint: the unconstrained optimum is inside, μ = 0', () => {
    const s = solveL2(A, c, 5)
    expect(s.active).toBe(false)
    expect(s.mu).toBe(0)
    expect(s.w).toEqual(c)
  })
  it('L1: small budgets land on a corner with an exact zero; the result beats a fine scan of the diamond', () => {
    const s = solveL1(A, c, 1)
    expect(s.zero[1]).toBe(true)
    expect(s.w[1]).toBe(0)
    let best = Infinity
    for (let i = 0; i < 40000; i++) {
      const t = (i / 40000) * 4
      const k = Math.floor(t)
      const u = t - k
      const C = [[1, 0], [0, 1], [-1, 0], [0, -1]]
      const P = C[k]
      const Q = C[(k + 1) % 4]
      best = Math.min(best, quad(A, c, [P[0] + u * (Q[0] - P[0]), P[1] + u * (Q[1] - P[1])]))
    }
    expect(quad(A, c, s.w)).toBeLessThanOrEqual(best + 1e-12)
    expect(s.mu).toBeGreaterThan(0)
  })
  it('L1 with a large enough budget keeps both weights', () => {
    const s = solveL1(A, c, 2.6)
    expect(s.zero).toEqual([false, false])
    close(Math.abs(s.w[0]) + Math.abs(s.w[1]), 2.6, 1e-9)
  })
})
