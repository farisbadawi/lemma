import { describe, expect, it } from 'vitest'
import { concentration, errorCurve, mdist, nearest, predict, spreadTheory, vote, type LPt } from './knn'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

// The worked example from the lesson: query at the origin, three labelled points.
const W: LPt[] = [
  { x: 2, y: 0, c: 0 },
  { x: 1.2, y: 1.2, c: 1 },
  { x: -0.5, y: -1.8, c: 0 },
]

describe('k-nearest neighbours', () => {
  it('three norms by hand', () => {
    expect(mdist([1, 4], [3, 1], 'L1')).toBe(5)
    close(mdist([1, 4], [3, 1], 'L2'), Math.sqrt(13))
    expect(mdist([1, 4], [3, 1], 'Linf')).toBe(3)
    close(mdist([0, 0, 0], [1, 2, 2], 'L2'), 3)
  })
  it('worked example: the metric changes the 1-NN label', () => {
    expect(predict(W, [0, 0], 1, 'L2').pred).toBe(1) // (1.2,1.2) is 1.697 away, (2,0) is 2
    expect(predict(W, [0, 0], 1, 'L1').pred).toBe(0) // L1: 2 vs 2.4 vs 2.3
    expect(predict(W, [0, 0], 1, 'Linf').pred).toBe(1) // L∞: 1.2 is smallest
    const v = predict(W, [0, 0], 3, 'L2')
    expect([v.n0, v.n1, v.pred]).toEqual([2, 1, 0])
    close(nearest(W, [0, 0], 3, 'L2')[1].d, Math.sqrt(3.49))
  })
  it('ties go to the nearest neighbour', () => {
    const nb = nearest(W, [0, 0], 2, 'L2') // red at 1.697, blue at 1.868
    const v = vote(W, nb)
    expect(v.tie).toBe(true)
    expect(v.pred).toBe(1)
    close(v.frac, 0.5)
  })
  it('training error at k = 1 is zero, leave-one-out is not', () => {
    const pts: LPt[] = [
      { x: 0, y: 0, c: 0 },
      { x: 0.1, y: 0, c: 0 },
      { x: 0.05, y: 0.1, c: 1 }, // an isolated red point among blues
      { x: 3, y: 3, c: 1 },
      { x: 3.1, y: 3, c: 1 },
    ]
    const e = errorCurve(pts, 3, 'L2')
    expect(e[0].train).toBe(0)
    expect(e[0].loo).toBeGreaterThan(0)
    expect(e[0].loo).toBeCloseTo(0.2, 9) // only the isolated red point is misread: its nearest other point is blue
  })
  it('distances concentrate as dimension grows', () => {
    const lo = concentration(2, 400, 7)
    const hi = concentration(1000, 400, 7)
    expect(hi.ratio).toBeGreaterThan(lo.ratio)
    expect(hi.ratio).toBeGreaterThan(0.75)
    expect(lo.ratio).toBeLessThan(0.1)
    // spread of squared distance shrinks like 1/sqrt(d)
    expect(Math.abs(hi.spread - spreadTheory(1000)) / spreadTheory(1000)).toBeLessThan(0.35)
    close(hi.mean2 / 1000, 1 / 6, 0.03)
  })
})
