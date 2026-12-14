import { describe, expect, it } from 'vitest'
import {
  WORKED_X,
  coalitionValue,
  colMeans,
  column,
  correlation,
  fitRidge,
  flatModel,
  iceCurves,
  linear,
  linearContribs,
  linspace,
  makeFlats,
  mean,
  mse,
  orthoNormals,
  partialDependence,
  permImportance,
  permLoss,
  permutations,
  permuteColumn,
  shapley,
  shuffleOrder,
  slopes,
  variance,
} from './explain'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('data generator', () => {
  it('orthoNormals: mean 0, variance 1, pairwise uncorrelated', () => {
    const Z = orthoNormals(12, 4, 5)
    for (let a = 0; a < 4; a++) {
      close(mean(Z[a]), 0)
      close(variance(Z[a]), 1)
      for (let b = a + 1; b < 4; b++) close(correlation(Z[a], Z[b]), 0)
    }
  })
  it('makeFlats is reproducible and hits the requested correlation', () => {
    expect(makeFlats(7, 0.5)).toEqual(makeFlats(7, 0.5))
    expect(makeFlats(7, 0.5).y).not.toEqual(makeFlats(8, 0.5).y)
    for (const rho of [0, 0.5, 0.9, 1]) {
      const { X } = makeFlats(7, rho)
      close(correlation(column(X, 0), column(X, 1)), rho, 0.02)
    }
    // Distance and age stay put while rho moves; only the commute column changes.
    expect(column(makeFlats(7, 0).X, 0)).toEqual(column(makeFlats(7, 0.9).X, 0))
    expect(column(makeFlats(7, 0).X, 2)).toEqual(column(makeFlats(7, 0.9).X, 2))
  })
})

describe('ridge fit', () => {
  it('lambda = 0 recovers an exact line', () => {
    const X = [[1, 0], [2, 1], [3, 5], [4, 2], [0, 3]]
    const y = X.map(([a, b]) => 3 + 2 * a - b)
    const m = fitRidge(X, y, 0)
    close(m.b, 3)
    close(m.w[0], 2)
    close(m.w[1], -1)
    close(mse(linear(m), X, y), 0)
  })
  it('two identical columns share the weight equally: 4 / (2 + lambda) each', () => {
    const X = [1, 2, 3, 4].map((v) => [v, v])
    const y = [4, 8, 12, 16]
    const m = fitRidge(X, y, 0.1)
    close(m.w[0], 4 / 2.1)
    close(m.w[1], 4 / 2.1)
    // One column alone would get 4 / (1 + lambda).
    close(fitRidge(X.map((r) => [r[0]]), y, 0.1).w[0], 4 / 1.1)
  })
})

describe('permutation importance', () => {
  // f(x) = 2x on two rows x = 1 and x = 4 with exact targets 2 and 8.
  const f = linear({ b: 0, w: [2] })
  const X = [[1], [4]]
  const y = [2, 8]
  it('one swap by hand: errors 6 and -6, loss 36', () => {
    expect(mse(f, X, y)).toBe(0)
    expect(permuteColumn(X, 0, [1, 0])).toEqual([[4], [1]])
    expect(permLoss(f, X, y, 0, [1, 0])).toBe(36)
    expect(permLoss(f, X, y, 0, [0, 1])).toBe(0)
  })
  it('exact average over both shuffles is 18 = 2 w^2 Var(x)', () => {
    close(permImportance(f, X, y, 0), 18)
    close(2 * 2 ** 2 * variance([1, 4]), 18)
  })
  it('a feature the model ignores has importance 0', () => {
    const g = linear({ b: 1, w: [3, 0] })
    const X2 = [[1, 9], [2, 4], [5, 7]]
    close(permImportance(g, X2, [4, 7, 15], 1), 0)
  })
  it('permuteColumn touches only column j and keeps the same values', () => {
    const { X: F } = makeFlats(3, 0.4)
    const p = shuffleOrder(12, 99)
    expect([...p].sort((a, b) => a - b)).toEqual([...Array(12).keys()])
    expect(shuffleOrder(12, 99)).toEqual(p)
    const P = permuteColumn(F, 1, p)
    expect(column(P, 0)).toEqual(column(F, 0))
    expect(column(P, 2)).toEqual(column(F, 2))
    expect(column(P, 1).sort()).toEqual(column(F, 1).sort())
    expect(P[0][1]).toBe(F[p[0]][1])
  })
  it('for a ridge fit the exact importance is 2 (1 + lambda) wStd^2', () => {
    const { X: F, y: t } = makeFlats(7, 0.8)
    const m = fitRidge(F, t, 0.1)
    for (let j = 0; j < 3; j++) close(permImportance(linear(m), F, t, j), 2 * 1.1 * m.wStd[j] ** 2, 1e-6)
  })
  it('a near copy of distance takes importance away from distance', () => {
    const imp = (rho: number) => {
      const { X: F, y: t } = makeFlats(7, rho)
      const f2 = linear(fitRidge(F, t, 0.1))
      return [0, 1, 2].map((j) => permImportance(f2, F, t, j))
    }
    const a = imp(0)
    const b = imp(1)
    expect(a[1]).toBeLessThan(0.02 * a[0])
    expect(b[0]).toBeLessThan(0.4 * a[0])
    expect(b[1]).toBeGreaterThan(0.2 * a[0])
    expect(b[0] + b[1]).toBeLessThan(0.65 * a[0])
  })
})

describe('partial dependence', () => {
  const grid = linspace(0, 80, 5)
  it('linspace by hand', () => expect(grid).toEqual([0, 20, 40, 60, 80]))
  it('worked flats, gamma = 0.25: opposite individual slopes, flat average at 300', () => {
    const f = flatModel(0.25)
    const c = iceCurves(f, WORKED_X, 2, grid)
    // One more year adds -0.5 + 0.25 (8 - distance): +0.5 at 4 km, -0.5 at 8 km.
    slopes(c, grid).forEach((s, i) => close(s, i < 2 ? 0.5 : -0.5))
    close(c[1][3], 330)
    partialDependence(f, WORKED_X, 2, grid).forEach((v) => close(v, 300))
  })
  it('without the interaction every curve has the same slope, the weight -0.5', () => {
    const c = iceCurves(flatModel(0), WORKED_X, 2, grid)
    slopes(c, grid).forEach((s) => close(s, -0.5))
    const pd = partialDependence(flatModel(0), WORKED_X, 2, grid)
    close(pd[0], 320)
    close(pd[4], 280)
  })
})

describe('explaining one prediction', () => {
  it('permutations: 6 distinct orders of 3 features', () => {
    const P = permutations(3)
    expect(P.length).toBe(6)
    expect(new Set(P.map((p) => p.join(''))).size).toBe(6)
    expect(P[0]).toEqual([0, 1, 2])
    expect(permutations(2)).toEqual([[0, 1], [1, 0]])
  })
  it('worked example predictions and coalition values by hand', () => {
    const f = flatModel(0.25)
    expect(WORKED_X.map(f)).toEqual([310, 330, 290, 270])
    const x = WORKED_X[1]
    close(coalitionValue(f, x, WORKED_X, 0b000), 300)
    close(coalitionValue(f, x, WORKED_X, 0b001), 320) // distance known
    close(coalitionValue(f, x, WORKED_X, 0b100), 300) // age known
    close(coalitionValue(f, x, WORKED_X, 0b101), 330)
  })
  it('worked example Shapley values: distance 25, commute 0, age 5', () => {
    const s = shapley(flatModel(0.25), WORKED_X[1], WORKED_X)
    close(s.base, 300)
    close(s.fx, 330)
    close(s.phi[0], 25)
    close(s.phi[1], 0)
    close(s.phi[2], 5)
    const first = s.orders.find((o) => o.order.join('') === '012')!
    close(first.add[0], 20)
    close(first.add[2], 10)
    const last = s.orders.find((o) => o.order.join('') === '210')!
    close(last.add[2], 0)
    close(last.add[0], 30)
  })
  it('linear model: Shapley equals weight times (value minus average), in every order', () => {
    const { X } = makeFlats(11, 0.6)
    const f = flatModel(0)
    const s = shapley(f, X[4], X)
    const lin = linearContribs([-10, -0.8, -0.5], X[4], X)
    s.phi.forEach((p, j) => close(p, lin[j], 1e-8))
    for (const o of s.orders) o.add.forEach((a, j) => close(a, lin[j], 1e-8))
    close(linearContribs([2, 3], [5, 1], [[1, 1], [3, 5]])[0], 6)
  })
  it('contributions always sum to prediction minus average prediction', () => {
    const { X } = makeFlats(11, 0.6)
    const mu = colMeans(X)
    expect(mu.length).toBe(3)
    for (const gamma of [0, 0.25, 0.5]) {
      const f = flatModel(gamma)
      const avg = mean(X.map(f))
      for (const x of X) {
        const s = shapley(f, x, X)
        close(s.base, avg, 1e-8)
        close(s.phi.reduce((a, b) => a + b, 0), f(x) - avg, 1e-8)
      }
    }
  })
})
