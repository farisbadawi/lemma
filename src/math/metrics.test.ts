import { describe, expect, it } from 'vitest'
import { Phi, aucNormal, aucRank, averagePrecision, calibrationSample, counts, ece, fitTemperature, fprAt, prPoints, rates, reliability, rocFromSample, rocPoints, scoreDensity, sig, tprAt, trapz } from './metrics'
import { mulberry32, randn } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('normal CDF', () => {
  it('known values', () => {
    close(Phi(0), 0.5, 1e-7)
    close(Phi(1.96), 0.975, 1e-4)
    close(Phi(-1), 0.158655, 1e-6)
  })
})

describe('confusion matrix and rates', () => {
  it('hand-worked: TP 80, FP 45, FN 20, TN 855', () => {
    const r = rates({ tp: 80, fp: 45, fn: 20, tn: 855 })
    close(r.precision, 0.64)
    close(r.recall, 0.8)
    close(r.f1, (2 * 0.64 * 0.8) / 1.44)
    close(r.accuracy, 0.935)
    close(r.fpr, 0.05)
  })
  it('precision is undefined when nothing is predicted positive', () => {
    expect(rates({ tp: 0, fp: 0, fn: 10, tn: 90 }).precision).toBeNaN()
  })
  it('counts sum to N, and each class keeps its size', () => {
    const c = counts(0.5, 2, 0.1, 1000)
    expect(c.tp + c.fp + c.fn + c.tn).toBe(1000)
    expect(c.tp + c.fn).toBe(100)
  })
  it('threshold at the midpoint with d = 0 flags half of each class', () => {
    close(tprAt(0.5, 0), 0.5, 1e-7)
    close(fprAt(0.5, 0), 0.5, 1e-7)
  })
  it('score density integrates to 1', () => {
    let s = 0
    const n = 20000
    for (let i = 0; i < n; i++) s += scoreDensity((i + 0.5) / n, 1.3) / n
    close(s, 1, 1e-3)
  })
})

describe('ROC and AUC', () => {
  it('area under the analytic ROC equals Φ(d/√2)', () => {
    for (const d of [0, 1, 2.5]) close(trapz(rocPoints(d)), aucNormal(d), 2e-4)
    close(aucNormal(0), 0.5, 1e-7)
  })
  it('rank AUC: perfect separation 1, identical scores 0.5, hand example 0.75', () => {
    expect(aucRank([3, 4], [1, 2])).toBe(1)
    expect(aucRank([1, 1], [1, 1])).toBe(0.5)
    expect(aucRank([2, 4], [1, 3])).toBe(0.75)
  })
  it('sampled AUC and empirical ROC area agree with the formula', () => {
    const r = mulberry32(3)
    const d = 1.8
    const pos = Array.from({ length: 1500 }, () => sig(d / 2 + randn(r)))
    const neg = Array.from({ length: 1500 }, () => sig(-d / 2 + randn(r)))
    close(aucRank(pos, neg), aucNormal(d), 0.02)
    close(trapz(rocFromSample(pos, neg)), aucRank(pos, neg), 1e-9)
  })
  it('PR: baseline precision equals the prevalence; AP falls when positives are rare', () => {
    const pr = prPoints(0, 0.2).filter(([r]) => r > 1e-6)
    expect(pr.length).toBeGreaterThan(100)
    pr.forEach(([, p]) => close(p, 0.2, 1e-6))
    expect(averagePrecision(prPoints(2.5, 0.02))).toBeLessThan(averagePrecision(prPoints(2.5, 0.5)))
  })
})

describe('calibration', () => {
  const { z, y } = calibrationSample(20000, 11)
  it('a model reporting the true probability is calibrated (small ECE)', () => {
    expect(ece(reliability(z.map(sig), y))).toBeLessThan(0.02)
  })
  it('an over-confident model (logits × 2.5) has a large ECE', () => {
    expect(ece(reliability(z.map((v) => sig(2.5 * v)), y))).toBeGreaterThan(0.08)
  })
  it('temperature scaling recovers T ≈ the over-confidence factor and restores calibration', () => {
    const l = z.map((v) => 2.5 * v)
    const T = fitTemperature(l, y)
    close(T, 2.5, 0.15)
    expect(ece(reliability(l.map((v) => sig(v / T)), y))).toBeLessThan(0.02)
  })
})
