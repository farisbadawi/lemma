import { describe, expect, it } from 'vitest'
import { boost, fitStump, lossCurve, mse, predict, stumpAt, waveData } from './boosting'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('stumps', () => {
  it('fits a clean step exactly at the midpoint', () => {
    const s = fitStump([1, 2, 3, 4], [0, 0, 5, 5])
    close(s.t, 2.5)
    close(s.a, 0)
    close(s.b, 5)
    close(s.sse, 0)
  })
  it('worked example: residuals (−1.5, −1.5, 0.5, 2.5) split at 2.5 into −1.5 and 1.5', () => {
    const s = fitStump([1, 2, 3, 4], [-1.5, -1.5, 0.5, 2.5])
    close(s.t, 2.5)
    close(s.a, -1.5)
    close(s.b, 1.5)
    close(s.sse, 2)
  })
  it('falls back to the mean when inputs are all equal', () => {
    const s = fitStump([1, 1, 1], [1, 2, 6])
    expect(stumpAt(s, 1)).toBe(3)
  })
})

describe('boosting', () => {
  const xs = [1, 2, 3, 4]
  const ys = [1, 1, 3, 5]
  it('worked example with η = 0.5: F₀ = 2.5, then 1.75 / 3.25, MSE 2.75 → 1.0625', () => {
    const { model, loss } = boost(xs, ys, 1, 0.5)
    close(model.f0, 2.5)
    close(predict(model, 1.5), 1.75)
    close(predict(model, 3.5), 3.25)
    close(loss[0], 2.75)
    close(loss[1], 1.0625)
  })
  it('training loss never increases for 0 < η ≤ 1', () => {
    const d = waveData(30, 4)
    for (const lr of [1, 0.3, 0.05]) {
      const { loss } = boost(d.map((p) => p.x), d.map((p) => p.y), 80, lr)
      for (let m = 1; m < loss.length; m++) expect(loss[m]).toBeLessThanOrEqual(loss[m - 1] + 1e-12)
    }
  })
  it('residual = negative gradient of ½(y − F)²', () => {
    const y = 2.3
    const F = 0.8
    const h = 1e-6
    const l = (f: number) => 0.5 * (y - f) ** 2
    close(-(l(F + h) - l(F - h)) / (2 * h), y - F, 1e-6)
  })
  it('lossCurve on the training data reproduces the training loss', () => {
    const d = waveData(30, 4)
    const xs2 = d.map((p) => p.x)
    const ys2 = d.map((p) => p.y)
    const { model, loss } = boost(xs2, ys2, 20, 0.3)
    lossCurve(model, xs2, ys2).forEach((v, i) => close(v, loss[i], 1e-9))
    close(mse(ys2, xs2.map((x) => predict(model, x))), loss[20], 1e-9)
  })
  it('shrinkage reaches a lower best test loss than η = 1 (but needs more rounds)', () => {
    const tr = waveData(30, 4)
    const te = waveData(200, 77)
    const best = (lr: number) => {
      const { model } = boost(tr.map((p) => p.x), tr.map((p) => p.y), 200, lr)
      const c = lossCurve(model, te.map((p) => p.x), te.map((p) => p.y))
      const m = c.indexOf(Math.min(...c))
      return { v: c[m], m }
    }
    const fast = best(1)
    const slow = best(0.1)
    expect(slow.v).toBeLessThan(fast.v)
    expect(slow.m).toBeGreaterThan(fast.m)
  })
})
