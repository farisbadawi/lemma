import { describe, expect, it } from 'vitest'
import { constrainedL1, constrainedL2, ellipse, lambdaMax, lasso, makeRegression, paths, quad, ridge, softThreshold } from './l1l2'
import { logGrid } from './regularization'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const I = [[1, 0], [0, 1]]
const TILT = [[1, 0.6], [0.6, 1]]

/** Brute force: minimize q along the boundary of a region traced by `pt(φ)`. */
function brute(A: number[][], c: number[], pt: (phi: number) => number[]) {
  let best = pt(0)
  for (let i = 1; i < 200000; i++) {
    const w = pt((2 * Math.PI * i) / 200000)
    if (quad(A, c, w) < quad(A, c, best)) best = w
  }
  return best
}
const diamond = (t: number) => (phi: number) => {
  const x = Math.cos(phi)
  const y = Math.sin(phi)
  const k = t / (Math.abs(x) + Math.abs(y))
  return [k * x, k * y]
}
const circle = (t: number) => (phi: number) => [t * Math.cos(phi), t * Math.sin(phi)]

describe('L1 and L2 geometry', () => {
  it('ellipse points all sit on the requested loss level', () => {
    for (const w of ellipse(TILT, [1, -0.5], 0.7, 24)) close(quad(TILT, [1, -0.5], w), 0.7, 1e-9)
  })

  it('worked example: round bowl at (3, 0.5) with budget 2 gives (2, 0) for L1 and a radial shrink for L2', () => {
    expect(constrainedL1(I, [3, 0.5], 2)).toEqual([2, 0])
    const w2 = constrainedL2(I, [3, 0.5], 2)
    const k = 2 / Math.hypot(3, 0.5)
    close(w2[0], 3 * k, 1e-9)
    close(w2[1], 0.5 * k, 1e-9)
  })

  it('inside the budget, both return the least-squares point unchanged', () => {
    expect(constrainedL1(TILT, [0.5, 0.3], 2)).toEqual([0.5, 0.3])
    expect(constrainedL2(TILT, [0.5, 0.3], 2)).toEqual([0.5, 0.3])
  })

  it('matches a brute-force search along the boundary', () => {
    for (const [A, c, t] of [[TILT, [2.2, 1], 1.5], [[[1, 0], [0, 0.3]], [-1.5, 2.4], 1.2], [I, [0.4, -2.5], 1]] as [number[][], number[], number][]) {
      const l1 = constrainedL1(A, c, t)
      const l2 = constrainedL2(A, c, t)
      close(quad(A, c, l1), quad(A, c, brute(A, c, diamond(t))), 1e-6)
      close(quad(A, c, l2), quad(A, c, brute(A, c, circle(t))), 1e-6)
      close(Math.abs(l1[0]) + Math.abs(l1[1]), t, 1e-9)
      close(Math.hypot(l2[0], l2[1]), t, 1e-9)
    }
  })
})

describe('ridge and lasso', () => {
  it('softThreshold moves toward zero by λ and stops at zero', () => {
    expect(softThreshold(1.8, 0.5)).toBeCloseTo(1.3, 12)
    expect(softThreshold(-1.2, 0.5)).toBeCloseTo(-0.7, 12)
    expect(softThreshold(0.3, 0.5)).toBe(0)
    expect(softThreshold(-0.5, 0.5)).toBe(0)
  })

  it('orthonormal features: lasso is soft-thresholding and ridge divides by 1 + λ', () => {
    // Columns with xᵀx/n = 1 and zero cross-products.
    const X = [[1, 1], [1, -1], [-1, 1], [-1, -1]]
    const y = [4, 2, -1, -3]
    const ols = [(4 + 2 + 1 + 3) / 4, (4 - 2 - 1 + 3) / 4] // Xᵀy/n = (2.5, 1)
    const lam = 0.7
    const l = lasso(X, y, lam).w
    close(l[0], softThreshold(ols[0], lam), 1e-9)
    close(l[1], softThreshold(ols[1], lam), 1e-9)
    const r = ridge(X, y, lam)
    close(r[0], ols[0] / (1 + lam), 1e-9)
    close(r[1], ols[1] / (1 + lam), 1e-9)
  })

  it('lasso satisfies its optimality conditions on correlated data', () => {
    const { X, y } = makeRegression()
    const n = X.length
    for (const lam of [0.02, 0.2, 0.6]) {
      const { w } = lasso(X, y, lam)
      const res = y.map((yi, i) => yi - X[i].reduce((s, x, j) => s + x * w[j], 0))
      w.forEach((wj, j) => {
        const g = X.reduce((s, row, i) => s + row[j] * res[i], 0) / n // (1/n) x_jᵀ r
        if (wj !== 0) close(g, lam * Math.sign(wj), 1e-7)
        else expect(Math.abs(g)).toBeLessThanOrEqual(lam + 1e-9)
      })
    }
  })

  it('ridge solves its normal equations', () => {
    const { X, y } = makeRegression()
    const lam = 0.3
    const w = ridge(X, y, lam)
    const n = X.length
    const res = y.map((yi, i) => yi - X[i].reduce((s, x, j) => s + x * w[j], 0))
    w.forEach((wj, j) => close(X.reduce((s, row, i) => s + row[j] * res[i], 0) / n, lam * wj, 1e-9))
  })

  it('paths: lasso is all zero from λ_max on and drops weights to exactly 0; ridge never does', () => {
    const { X, y } = makeRegression()
    const lmax = lambdaMax(X, y)
    expect(lasso(X, y, lmax * 1.0001).w.every((v) => v === 0)).toBe(true)
    expect(lasso(X, y, lmax * 0.98).w.some((v) => v !== 0)).toBe(true)
    const lams = logGrid(1e-3, 100, 50)
    const P = paths(X, y, lams)
    const zeros = P.lasso.map((w) => w.filter((v) => v === 0).length)
    for (let i = 1; i < zeros.length; i++) expect(zeros[i]).toBeGreaterThanOrEqual(zeros[i - 1] - 1) // mostly monotone
    expect(zeros[0]).toBe(0)
    expect(zeros[zeros.length - 1]).toBe(5)
    P.ridge.forEach((w) => w.forEach((v) => expect(v).not.toBe(0)))
  })

  it('the two irrelevant features leave the lasso before the three real ones', () => {
    const { X, y } = makeRegression()
    const lams = logGrid(1e-3, 10, 200)
    const P = paths(X, y, lams)
    const exit = [0, 1, 2, 3, 4].map((j) => lams[P.lasso.findIndex((_, i) => i > 0 && P.lasso.slice(i).every((v) => v[j] === 0))])
    expect(Math.max(exit[3], exit[4])).toBeLessThan(Math.min(exit[0], exit[2]))
  })
})
