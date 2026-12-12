import { describe, expect, it } from 'vitest'
import { fitPoly } from './ml'
import { earlyStop, features, fitScaler, gdRun, lambdaSweep, logGrid, makeSplit, polyEval, polyMSE } from './regularization'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('regularization helpers', () => {
  it('polyEval is Horner: 1 + 2x + 3x² at x = 2 is 17', () => {
    expect(polyEval([1, 2, 3], 2)).toBe(17)
    expect(polyMSE([{ x: 2, y: 15 }], [1, 2, 3])).toBe(4)
  })

  it('logGrid spans the ends geometrically', () => {
    const g = logGrid(1e-3, 10, 5)
    close(g[0], 1e-3)
    close(g[4], 10, 1e-12)
    close(g[1] / g[0], g[3] / g[2], 1e-9)
  })

  it('ridge: one weight, no intercept, matches Σxy/(Σx²+λ) (the hand formula in the lesson)', () => {
    // fitPoly with degree 1 has an unpenalized intercept, so compare with an explicit solve of the 2×2 system instead.
    const pts = [{ x: 1, y: 2 }, { x: 2, y: 3 }, { x: 4, y: 3 }]
    const lam = 3
    const th = fitPoly(pts, 1, lam)!
    // Normal equations: [n, Σx; Σx, Σx²+λ] θ = [Σy, Σxy] with n=3, Σx=7, Σx²=21, Σy=8, Σxy=20
    close(3 * th[0] + 7 * th[1], 8, 1e-9)
    close(7 * th[0] + (21 + lam) * th[1], 20, 1e-9)
  })

  it('training error never decreases as λ grows, and a huge λ flattens the fit to the mean', () => {
    const { train, val } = makeSplit(10)
    const sw = lambdaSweep(train, val, 9, logGrid(1e-8, 1e6, 40))
    for (let i = 1; i < sw.length; i++) expect(sw[i].train).toBeGreaterThanOrEqual(sw[i - 1].train - 1e-9)
    const ybar = train.reduce((s, p) => s + p.y, 0) / train.length
    const flat = sw[sw.length - 1].theta
    close(flat[0], ybar, 1e-3)
    flat.slice(1).forEach((c) => expect(Math.abs(c)).toBeLessThan(1e-3))
  })

  it('validation error is U-shaped on the default data: the best λ is interior', () => {
    const { train, val } = makeSplit(10)
    const sw = lambdaSweep(train, val, 9, logGrid(1e-8, 100, 41))
    const best = sw.reduce((b, s, i) => (s.val < sw[b].val ? i : b), 0)
    expect(best).toBeGreaterThan(5)
    expect(best).toBeLessThan(35)
    expect(sw[0].val).toBeGreaterThan(3 * sw[best].val)
    expect(sw[40].val).toBeGreaterThan(2 * sw[best].val)
  })

  it('scaled features have mean 0 and spread 1 on the training set', () => {
    const { train } = makeSplit(3)
    const sc = fitScaler(train, 5)
    const Z = train.map((p) => features(p.x, sc))
    for (let k = 0; k < 5; k++) {
      const col = Z.map((z) => z[k])
      const m = col.reduce((a, b) => a + b, 0) / col.length
      const v = col.reduce((a, b) => a + (b - m) ** 2, 0) / col.length
      close(m, 0, 1e-9)
      close(v, 1, 1e-9)
    }
  })

  it('gradient descent: first step matches a numerical gradient, and training loss only falls', () => {
    const { train, val } = makeSplit(10)
    const lr = 0.1
    const run = gdRun(train, val, 9, lr, 400)
    // w1 = w0 − lr ∇L(w0) with w0 = 0, so ∇L(0) = −w1/lr. Check against central differences of the training MSE.
    const sc = run.sc
    const L = (w: number[]) => train.reduce((s, p) => s + ([1, ...features(p.x, sc)].reduce((a, z, k) => a + z * w[k], 0) - p.y) ** 2, 0) / train.length
    const h = 1e-6
    for (let k = 0; k < 10; k++) {
      const e = Array(10).fill(0)
      e[k] = h
      const num = (L(e) - L(e.map((v) => -v))) / (2 * h)
      close(-run.ws[1][k] / lr, num, 1e-5)
    }
    for (let t = 1; t < run.train.length; t++) expect(run.train[t]).toBeLessThanOrEqual(run.train[t - 1] + 1e-12)
  })

  it('default data: validation loss dips then climbs, so early stopping beats training to the end', () => {
    const { train, val } = makeSplit(10)
    const run = gdRun(train, val, 9, 0.1, 20000)
    const { best, stop } = earlyStop(run.val, 300)
    expect(best).toBeGreaterThan(100)
    expect(best).toBeLessThan(10000)
    expect(stop).toBe(best + 300)
    expect(run.val[20000]).toBeGreaterThan(2 * run.val[best])
    expect(run.train[20000]).toBeLessThan(run.train[best])
  })

  it('earlyStop: patience counts epochs without a new best', () => {
    expect(earlyStop([5, 4, 3, 3.5, 3.6, 3.7, 2], 3)).toEqual({ best: 2, stop: 5 })
    expect(earlyStop([5, 4, 3, 2, 1], 3)).toEqual({ best: 4, stop: 4 })
  })
})
