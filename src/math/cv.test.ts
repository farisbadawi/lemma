import { describe, expect, it } from 'vitest'
import { cvCurve, cvFold, cvScores, fitOn, foldsOf, learnPrep, leakTrial, makeData, mseOn, pickDegree, pipelineCV, shuffled, splitIdx } from './cv'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length

describe('splits and folds', () => {
  it('shuffled is a permutation and is reproducible', () => {
    const p = shuffled(30, 5)
    expect([...p].sort((a, b) => a - b)).toEqual(Array.from({ length: 30 }, (_, i) => i))
    expect(shuffled(30, 5)).toEqual(p)
    expect(shuffled(30, 6)).not.toEqual(p)
  })

  it('splitIdx gives disjoint sets of the requested sizes covering everything', () => {
    const s = splitIdx(40, 0.6, 0.2, 3)
    expect([s.train.length, s.val.length, s.test.length]).toEqual([24, 8, 8])
    expect(new Set([...s.train, ...s.val, ...s.test]).size).toBe(40)
  })

  it('foldsOf: every index in exactly one fold, sizes differ by at most one', () => {
    for (const [n, k] of [[40, 5], [41, 5], [10, 10], [37, 4]]) {
      const f = foldsOf(n, k, 1)
      expect(f.flat().sort((a, b) => a - b)).toEqual(Array.from({ length: n }, (_, i) => i))
      const sizes = f.map((x) => x.length)
      expect(Math.max(...sizes) - Math.min(...sizes)).toBeLessThanOrEqual(1)
    }
  })
})

describe('cross-validation', () => {
  it('worked example: fold scores 0.12, 0.20, 0.09, 0.15 give mean 0.14 and standard error about 0.0235', () => {
    const s = [0.12, 0.2, 0.09, 0.15]
    const m = mean(s)
    close(m, 0.14, 1e-12)
    const sd = Math.sqrt(s.reduce((a, v) => a + (v - m) ** 2, 0) / 3)
    close(sd / 2, Math.sqrt(0.0022) / 2, 1e-12)
  })

  it('cvScores is the mean of per-fold validation errors, each from a model that never saw its fold', () => {
    const pts = makeData(3, 40)
    const folds = foldsOf(40, 5, 3)
    const cv = cvScores(pts, 3, folds)
    folds.forEach((f, i) => {
      const r = cvFold(pts, 3, folds, i)
      expect(r.trainIdx.some((j) => f.includes(j))).toBe(false)
      close(cv.scores[i], mseOn(pts, f, fitOn(pts, r.trainIdx, 3)), 1e-12)
    })
    close(cv.mean, mean(cv.scores), 1e-12)
  })

  it('noise-free data from a cubic: CV error of a cubic fit is essentially zero', () => {
    const pts = Array.from({ length: 20 }, (_, i) => {
      const x = -1 + i / 10
      return { x, y: 1 - 2 * x + 0.5 * x ** 3 }
    })
    expect(cvScores(pts, 3, foldsOf(20, 5, 1)).mean).toBeLessThan(1e-12)
  })

  it('default data: CV picks a middle degree, and tracks fresh test error at that degree', () => {
    const pts = makeData(3, 40)
    const fresh = makeData(3 + 999, 2000)
    const curve = cvCurve(pts, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], foldsOf(40, 5, 3), fresh)
    const pick = pickDegree(curve)
    expect(pick.best).toBeGreaterThanOrEqual(3)
    expect(pick.best).toBeLessThanOrEqual(7)
    expect(pick.oneSE).toBeLessThanOrEqual(pick.best)
    const r = curve[pick.best]
    expect(Math.abs(r.cv - r.test) / r.test).toBeLessThan(0.6)
    expect(curve[0].cv).toBeGreaterThan(3 * r.cv) // a flat line is clearly worse
    for (let i = 1; i < curve.length; i++) expect(curve[i].train).toBeLessThanOrEqual(curve[i - 1].train + 1e-12)
  })
})

describe('leakage through preprocessing', () => {
  it('feature selection keeps the feature that equals the target', () => {
    const X = Array.from({ length: 30 }, (_, i) => [Math.sin(i), Math.cos(3 * i), i % 7, Math.sin(i * 1.3)])
    const y = X.map((r) => r[2])
    const pr = learnPrep(X, y, X.map((_, i) => i), { select: 1, lambda: 0 })
    expect(pr.keep).toEqual([2])
  })

  it('selecting features with all the labels makes CV claim skill on pure noise; doing it inside the folds does not', () => {
    const T = Array.from({ length: 25 }, (_, i) => leakTrial('select', i + 1))
    const leaky = mean(T.map((t) => t.leaky))
    const clean = mean(T.map((t) => t.clean))
    const actual = mean(T.map((t) => t.actual))
    const base = mean(T.map((t) => t.baseline))
    expect(leaky).toBeLessThan(base) // looks better than guessing
    expect(actual).toBeGreaterThan(base) // but is worse than guessing on new data
    expect(Math.abs(clean - actual) / actual).toBeLessThan(0.15) // the clean estimate is honest
    expect(leaky).toBeLessThan(0.7 * clean)
  })

  it('standardizing with all the data barely changes the estimate', () => {
    const T = Array.from({ length: 25 }, (_, i) => leakTrial('scale', i + 1))
    const leaky = mean(T.map((t) => t.leaky))
    const clean = mean(T.map((t) => t.clean))
    expect(Math.abs(leaky - clean) / clean).toBeLessThan(0.05)
    expect(Math.abs(clean - mean(T.map((t) => t.actual))) / clean).toBeLessThan(0.1)
  })

  it('with no preprocessing to learn, leaky and clean CV are identical', () => {
    // Unpenalized least squares with an intercept gives the same predictions however a feature is shifted or
    // rescaled, so where the standardization statistics come from cannot matter here.
    const X = Array.from({ length: 20 }, (_, i) => [i / 19])
    const y = X.map((r) => 2 * r[0] + 1)
    const f = foldsOf(20, 4, 2)
    close(pipelineCV(X, y, f, { select: 0, lambda: 0 }, true), pipelineCV(X, y, f, { select: 0, lambda: 0 }, false), 1e-12)
  })
})
