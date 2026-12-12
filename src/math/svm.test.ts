import { describe, expect, it } from 'vitest'
import { decision, dual, hinge, lift, linearSVM, primal, quadRoots, smo, weights, type Kernel } from './svm'
import { mulberry32, randn } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('SMO solver', () => {
  it('two points (1,1)+ and (−1,−1)−: w = (½, ½), b = 0, margin 2√2, α = ¼ each', () => {
    const X = [[1, 1], [-1, -1]]
    const y = [1, -1]
    const m = linearSVM(X, y, 1e4)
    close(m.w[0], 0.5)
    close(m.w[1], 0.5)
    close(m.b, 0)
    close(m.margin, 2 * Math.SQRT2)
    close(m.alpha[0], 0.25)
    close(m.alpha[1], 0.25)
    expect(m.sv).toEqual([0, 1])
  })
  it('1D hand case: points at 1 (+) and −1 (−) give w = 1, b = 0', () => {
    const m = smo([[1], [-1]], [1, -1], 10)
    close(weights([[1], [-1]], [1, -1], m.alpha)[0], 1)
    close(m.b, 0)
  })
  const r = mulberry32(5)
  const X: number[][] = []
  const y: number[] = []
  for (let i = 0; i < 24; i++) {
    const c = i % 2 ? 1 : -1
    X.push([c * 1.2 + randn(r) * 0.8, c * 0.8 + randn(r) * 0.8])
    y.push(c)
  }
  for (const C of [0.05, 1, 100]) {
    it(`C = ${C}: constraints hold, duality gap closes, KKT conditions hold`, () => {
      const m = linearSVM(X, y, C)
      expect(m.converged).toBe(true)
      close(m.alpha.reduce((s, a, i) => s + a * y[i], 0), 0, 1e-9)
      m.alpha.forEach((a) => expect(a >= -1e-12 && a <= C + 1e-12).toBe(true))
      const P = primal(m.w, m.b, X, y, C)
      const D = dual(m.alpha, X, y)
      expect(Math.abs(P - D) / Math.max(1, P)).toBeLessThan(1e-3)
      X.forEach((x, i) => {
        const yf = y[i] * (m.w[0] * x[0] + m.w[1] * x[1] + m.b)
        if (m.alpha[i] < 1e-9) expect(yf).toBeGreaterThan(1 - 1e-3) // outside the margin
        if (m.alpha[i] > C - 1e-9) expect(yf).toBeLessThan(1 + 1e-3) // on or inside it
      })
    })
  }
  it('the solution beats random perturbations of (w, b) on the primal objective', () => {
    const C = 1
    const m = linearSVM(X, y, C)
    const best = primal(m.w, m.b, X, y, C)
    const q = mulberry32(9)
    for (let k = 0; k < 200; k++) {
      const d = [randn(q) * 0.05, randn(q) * 0.05, randn(q) * 0.05]
      expect(primal([m.w[0] + d[0], m.w[1] + d[1]], m.b + d[2], X, y, C)).toBeGreaterThanOrEqual(best - 1e-6)
    }
  })
  it('removing a non-support vector leaves the solution unchanged', () => {
    const m = linearSVM(X, y, 100)
    const k = m.alpha.findIndex((a) => a === 0)
    const X2 = X.filter((_, i) => i !== k)
    const y2 = y.filter((_, i) => i !== k)
    const m2 = linearSVM(X2, y2, 100)
    close(m2.w[0], m.w[0], 1e-4)
    close(m2.w[1], m.w[1], 1e-4)
    close(m2.b, m.b, 1e-4)
  })
  it('smaller C widens the margin', () => {
    expect(linearSVM(X, y, 0.05).margin).toBeGreaterThan(linearSVM(X, y, 100).margin)
  })
})

describe('kernel trick', () => {
  const xs = [-2.8, -2.3, -1.9, -1.2, -0.7, -0.2, 0.4, 0.9, 1.3, 1.9, 2.4, 2.9]
  const y = xs.map((x) => (Math.abs(x) > 1.6 ? 1 : -1))
  it('1D data is not separable by one threshold, but is after lifting to (x, x²)', () => {
    const flat = linearSVM(xs.map((x) => lift(x, 0)), y, 10)
    expect(flat.errors).toBeGreaterThan(0)
    const up = linearSVM(xs.map((x) => lift(x, 1)), y, 10)
    expect(up.errors).toBe(0)
    const g = (x: number) => up.w[0] * x + up.w[1] * x * x + up.b
    const roots = quadRoots(up.w[1], up.w[0], up.b)
    expect(roots).toHaveLength(2)
    expect(roots[0]).toBeGreaterThan(-1.9)
    expect(roots[0]).toBeLessThan(-1.2)
    expect(roots[1]).toBeGreaterThan(1.3)
    expect(roots[1]).toBeLessThan(1.9)
    close(g(roots[0]), 0, 1e-9)
  })
  it('kernel K(x, z) = xz + x²z² on raw 1D inputs gives the same decisions as the lifted linear SVM', () => {
    const K: Kernel = (a, b) => a[0] * b[0] + a[0] * a[0] * b[0] * b[0]
    const X1 = xs.map((x) => [x])
    const mk = smo(X1, y, 10, K)
    const up = linearSVM(xs.map((x) => lift(x, 1)), y, 10)
    for (const x of [-3, -1.5, 0, 0.7, 2.2]) close(decision(X1, y, mk, [x], K), up.w[0] * x + up.w[1] * x * x + up.b, 1e-4)
  })
})

describe('helpers', () => {
  it('hinge and quadratic roots', () => {
    expect(hinge(0.3)).toBeCloseTo(0.7, 12)
    expect(hinge(2)).toBe(0)
    expect(quadRoots(1, 0, -4)).toEqual([-2, 2])
    expect(quadRoots(0, 2, -4)).toEqual([2])
    expect(quadRoots(1, 0, 4)).toEqual([])
  })
})
