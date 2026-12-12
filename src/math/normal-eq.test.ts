import { describe, expect, it } from 'vitest'
import { dot, transpose } from './linalg'
import { fitLine, fitPoly } from './ml'
import { condXtX, design, gdPath, maxStableLR, mse, mseGrad, normalEq, residual } from './normal-eq'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('normal equation (hand-worked)', () => {
  it('points (0,1), (1,3), (2,2) give θ = (1.5, 0.5) and a residual orthogonal to both columns', () => {
    const X = design([0, 1, 2], 1)
    const y = [1, 3, 2]
    const { XtX, Xty, theta } = normalEq(X, y)
    expect(XtX).toEqual([[3, 3], [3, 5]])
    expect(Xty).toEqual([6, 7])
    close(theta![0], 1.5)
    close(theta![1], 0.5)
    const r = residual(X, y, theta!)
    close(r[0], -0.5)
    close(r[1], 1)
    close(r[2], -0.5)
    for (const c of transpose(X)) close(dot(c, r), 0)
    close(mse(X, y, theta!), 0.5)
  })
  it('agrees with the closed-form line fit and with fitPoly for a parabola', () => {
    const xs = [0.5, 1.2, 2.8, 3.1, 4.4, 5.9]
    const ys = [1.1, 2.0, 2.2, 3.9, 3.7, 6.1]
    const pts = xs.map((x, i) => ({ x, y: ys[i] }))
    const t1 = normalEq(design(xs, 1), ys).theta!
    const ref = fitLine(pts)!
    close(t1[0], ref.b)
    close(t1[1], ref.w)
    const t2 = normalEq(design(xs, 2), ys).theta!
    const p2 = fitPoly(pts, 2)!
    t2.forEach((t, i) => close(t, p2[i], 1e-8))
    close(Math.hypot(...mseGrad(design(xs, 2), ys, t2)), 0, 1e-9)
  })
  it('duplicate features make XᵀX singular', () => {
    expect(normalEq([[1, 2, 2], [1, 3, 3], [1, 5, 5]], [1, 2, 3]).theta).toBeNull()
  })
})

describe('gradient descent reaches the same θ', () => {
  it('converges below the stable learning rate and diverges above it', () => {
    const X = design([0, 1, 2], 1)
    const y = [1, 3, 2]
    const lr = maxStableLR(X)
    const good = gdPath(X, y, [0, 0], 0.9 * lr, 4000).at(-1)!
    close(good[0], 1.5, 1e-6)
    close(good[1], 0.5, 1e-6)
    const bad = gdPath(X, y, [0, 0], 1.1 * lr, 400).at(-1)!
    expect(Math.abs(bad[0]) + Math.abs(bad[1])).toBeGreaterThan(100)
  })
  it('centring x shrinks the condition number of XᵀX', () => {
    const raw = [1, 1.5, 2, 2.5, 3, 3.5, 4]
    const cen = raw.map((x) => x - 2.5)
    close(condXtX(design(cen, 1)), 1, 1e-9)
    expect(condXtX(design(raw, 1))).toBeGreaterThan(50)
  })
})
