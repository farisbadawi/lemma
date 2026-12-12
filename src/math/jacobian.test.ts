import { describe, expect, it } from 'vitest'
import { jacNum } from './chain'
import { HSURFS, WARPS, blend, cellScales, classify, detJ, hessNum, mismatch, polyArea, quadModel, squareBoundary } from './jacobian'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('Jacobians of warps', () => {
  it('analytic Jacobians match central differences', () => {
    for (const w of WARPS)
      for (const p of [w.p0, [1.1, -0.7], [0.4, 1.2]]) {
        const A = w.J(p)
        const N = jacNum(w.F, p)
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) close(A[i][j], N[i][j], 1e-6)
      }
  })
  it('polar: det J = x; worked example at (2, 0.5)', () => {
    const P = WARPS[0]
    close(detJ(P.J([2, 0.5])), 2, 1e-12)
    close(detJ(P.J([0.7, -1.2])), 0.7, 1e-12)
    const J = P.J([2, 0.5])
    close(J[0][0], Math.cos(0.5), 1e-12)
    close(J[0][1], -2 * Math.sin(0.5), 1e-12)
  })
  it('swirl preserves area: det J = 1 everywhere', () => {
    for (const p of [
      [0.3, 0.2],
      [1, -1],
      [-1.7, 0.4],
    ])
      close(detJ(WARPS[1].J(p)), 1, 1e-9)
  })
  it('image area of a small square approaches det J × h²', () => {
    for (const w of WARPS) {
      const h = 0.01
      const img = squareBoundary(w.p0, h, 24).map(w.F)
      close(polyArea(img) / (h * h), detJ(w.J(w.p0)), 0.02 * Math.abs(detJ(w.J(w.p0))) + 1e-3)
    }
  })
  it('the mismatch with the parallelogram shrinks roughly in proportion to h', () => {
    const w = WARPS[0]
    const J = w.J(w.p0)
    const a = mismatch(w.F, J, w.p0, 0.4)
    const b = mismatch(w.F, J, w.p0, 0.04)
    expect(a).toBeGreaterThan(0.05)
    expect(b / a).toBeLessThan(0.15)
  })
  it('blend runs from identity to the full warp', () => {
    const w = WARPS[2]
    expect(blend(w, 0).F([0.3, -0.2])).toEqual([0.3, -0.2])
    const full = blend(w, 1)
    close(full.F([0.3, -0.2])[0], w.F([0.3, -0.2])[0], 1e-12)
    const J = jacNum(blend(w, 0.4).F, [0.5, 0.5])
    const A = blend(w, 0.4).J([0.5, 0.5])
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) close(A[i][j], J[i][j], 1e-6)
  })
  it('cell scales of the identity are all 1', () => {
    for (const c of cellScales([0, 1, 0, 1], [0.25, 0.25], (p) => p)) close(c.ratio, 1, 1e-12)
  })
})

describe('Hessians', () => {
  it('analytic Hessians match finite differences', () => {
    for (const S of HSURFS)
      for (const p of [S.p0, [0.7, -0.4], [-1.1, 1.3]]) {
        const A = S.hess(p)
        const N = hessNum(S.f, p)
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) close(A[i][j], N[i][j], 1e-4)
      }
  })
  it('x² + 3xy + y² is a saddle although both diagonal entries are positive', () => {
    const c = classify(HSURFS[2].hess([0, 0]))
    close(c.l1, 5, 1e-12)
    close(c.l2, -1, 1e-12)
    expect(c.kind).toBe('saddle')
  })
  it('egg crate: minimum at (−π/2, 0), maximum at (π/2, 0), saddle at (0, π/2)', () => {
    const S = HSURFS[0]
    expect(classify(S.hess([-Math.PI / 2, 0])).kind).toBe('bowl')
    expect(classify(S.hess([Math.PI / 2, 0])).kind).toBe('cap')
    expect(classify(S.hess([0, Math.PI / 2])).kind).toBe('saddle')
  })
  it('the quadratic model matches f to second order', () => {
    const S = HSURFS[0]
    const p = [0.4, -0.3]
    const q = quadModel(S, p)
    for (const d of [0.1, 0.05]) {
      const err = Math.abs(q([p[0] + d, p[1] + d]) - S.f([p[0] + d, p[1] + d]))
      expect(err).toBeLessThan(d ** 3 * 2)
    }
    expect(quadModel(HSURFS[2], [1, 1])([-2, 0.5])).toBeCloseTo(HSURFS[2].f([-2, 0.5]), 12)
  })
})
