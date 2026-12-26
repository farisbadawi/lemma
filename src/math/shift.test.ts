import { describe, expect, it } from 'vitest'
import { normalPdf } from './prob'
import {
  N_TRAIN,
  Phi,
  TRAIN,
  avgSqError,
  calibrationGap,
  classRates,
  densityRatio,
  effectiveSize,
  fitLineW,
  gaussAvg,
  importanceWeights,
  massOutside,
  mixCounts,
  mixRates,
  mixtureError,
  priorCorrect,
  sampleTraining,
  scoreAt,
  statedProb,
  truth,
  weightShares,
  weightedMean,
} from './shift'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('normal CDF', () => {
  it('known values', () => {
    close(Phi(0), 0.5, 1e-7)
    close(Phi(1.96), 0.975002, 1e-6)
    close(Phi(-1), 0.158655, 1e-6)
  })
})

describe('weighted least squares', () => {
  it('recovers an exact line when unweighted', () => {
    const l = fitLineW([0, 1, 2], [1, 3, 5])
    close(l.slope, 2)
    close(l.intercept, 1)
  })
  it('hand-worked weights 1, 2, 1 on (0,0), (1,1), (2,4)', () => {
    // weighted means: x = 1, y = 1.5. Sxy = 1.5 + 0 + 2.5 = 4, Sxx = 1 + 0 + 1 = 2.
    const l = fitLineW([0, 1, 2], [0, 1, 4], [1, 2, 1])
    close(l.slope, 2)
    close(l.intercept, -0.5)
  })
  it('a zero weight removes the example: the fit follows the points that still count', () => {
    const left = fitLineW([0, 1, 2], [0, 1, 4], [1, 1, 0])
    close(left.slope, 1)
    close(left.intercept, 0)
    const right = fitLineW([0, 1, 2], [0, 1, 4], [0, 1, 1])
    close(right.slope, 3)
    close(right.intercept, -2)
  })
  it('all the weight on one example gives a flat line through it', () => {
    const l = fitLineW([0, 1, 2], [0, 1, 4], [0, 1, 0])
    close(l.slope, 0)
    close(l.intercept, 1)
  })
})

describe('averages under a Normal input density', () => {
  it('matches known moments of Normal(2, 0.5)', () => {
    const g = { mu: 2, sigma: 0.5 }
    close(gaussAvg(() => 1, g), 1, 1e-9)
    close(gaussAvg((x) => x, g), 2, 1e-9)
    close(gaussAvg((x) => x * x, g), 4.25, 1e-9)
  })
  it('a line that equals the rule has zero error everywhere', () => {
    close(avgSqError({ slope: 2, intercept: 1 }, { mu: 7, sigma: 2 }, (x) => 2 * x + 1), 0, 1e-12)
  })
  it('error of the best training line, on training and on shifted inputs (closed form)', () => {
    // Rule 0.5 + 0.12 x^2, training Normal(4, 1.3). Best line: slope 2(0.12)(4), intercept 0.5 + 0.12(1.69 - 16).
    const best = { slope: 0.96, intercept: -1.2172 }
    // Its gap to the rule is 0.12((x - 4)^2 - 1.69). On training inputs the mean square is 2(0.12^2)(1.3^4).
    close(avgSqError(best, TRAIN), 0.08225568, 1e-7)
    // On Normal(6, 0.8): 0.0144 (16 + 15.36 + 1.2288 - 2(1.69)(4.64) + 2.8561) = 0.0144 (19.7617).
    close(avgSqError(best, { mu: 6, sigma: 0.8 }), 0.28456848, 1e-7)
  })
})

describe('importance weights', () => {
  it('equal densities give weight 1 everywhere', () => {
    for (const x of [-3, 0, 2.5, 9]) close(densityRatio(x, TRAIN, TRAIN), 1)
  })
  it('hand-worked ratios', () => {
    const train = { mu: 0, sigma: 1 }
    // Same width, centre moved to 1: ratio = exp(x - 0.5).
    close(densityRatio(0.5, { mu: 1, sigma: 1 }, train), 1)
    close(densityRatio(1, { mu: 1, sigma: 1 }, train), Math.exp(0.5))
    close(densityRatio(0, { mu: 1, sigma: 1 }, train), Math.exp(-0.5))
    // Same centre, twice the width: ratio = 0.5 exp(3 x^2 / 8).
    close(densityRatio(0, { mu: 0, sigma: 2 }, train), 0.5)
    close(densityRatio(2, { mu: 0, sigma: 2 }, train), 0.5 * Math.exp(1.5))
  })
  it('agrees with dividing the two densities directly', () => {
    const dep = { mu: 6, sigma: 0.8 }
    for (const x of [3, 5.2, 7]) close(densityRatio(x, dep, TRAIN), normalPdf(x, 6, 0.8) / normalPdf(x, 4, 1.3), 1e-12)
  })
  it('the day and night example: a weighted training average equals the deployment average', () => {
    // 8 day photos (loss 5) and 2 night photos (loss 25). Deployment is 40% day, 60% night.
    const loss = [5, 5, 5, 5, 5, 5, 5, 5, 25, 25]
    const w = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 3, 3] // 0.4 / 0.8 and 0.6 / 0.2
    close(weightedMean(loss, w), 17)
    close(mixtureError([0.4, 0.6], [5, 25]), 17)
    close(mixtureError([0.8, 0.2], [5, 25]), 9)
    close(effectiveSize(w), 5)
  })
  it('a weighted average over many training inputs matches the deployment average', () => {
    const { x } = sampleTraining(20000, 5)
    const dep = { mu: 5, sigma: 1 }
    const w = importanceWeights(x, dep, TRAIN)
    close(weightedMean(x, w), 5, 0.08)
    // Under Normal(5, 1) the rule 0.5 + 0.12 x^2 averages 0.5 + 0.12 (25 + 1) = 3.62.
    close(weightedMean(x.map(truth), w), 3.62, 0.1)
  })
})

describe('effective sample size', () => {
  it('equals n for equal weights and 1 when one example holds everything', () => {
    close(effectiveSize([1, 1, 1, 1]), 4)
    close(effectiveSize([0.2, 0.2, 0.2, 0.2]), 4)
    close(effectiveSize([5, 0, 0, 0]), 1)
  })
  it('hand-worked: weights 3, 1, 1, 1 give 36 / 12 = 3', () => {
    close(effectiveSize([3, 1, 1, 1]), 3)
  })
  it('shares sum to 1 and keep proportions', () => {
    const s = weightShares([1, 3])
    close(s[0], 0.25)
    close(s[1], 0.75)
  })
  it('falls as the deployment inputs move away from the training inputs', () => {
    const { x } = sampleTraining(N_TRAIN, 12)
    const ess = [4, 5, 6, 7, 8].map((mu) => effectiveSize(importanceWeights(x, { mu, sigma: 0.8 }, TRAIN)))
    for (let i = 1; i < ess.length; i++) expect(ess[i]).toBeLessThan(ess[i - 1])
    expect(ess[4]).toBeLessThan(4)
    expect(ess[4]).toBeGreaterThanOrEqual(1)
  })
})

describe('training sample and coverage', () => {
  it('is reproducible from its seed', () => {
    const a = sampleTraining(30, 7)
    const b = sampleTraining(30, 7)
    const c = sampleTraining(30, 8)
    expect(a).toEqual(b)
    expect(a.x[0]).not.toBe(c.x[0])
    expect(a.x.length).toBe(30)
  })
  it('without noise every output sits on the rule', () => {
    const d = sampleTraining(20, 3, TRAIN, 0)
    d.x.forEach((x, i) => close(d.y[i], truth(x)))
  })
  it('share of inputs outside an interval', () => {
    close(massOutside({ mu: 0, sigma: 1 }, -1.96, 1.96), 0.05, 1e-5)
    close(massOutside({ mu: 6, sigma: 0.8 }, -100, 6), 0.5, 1e-7)
    close(massOutside({ mu: 6, sigma: 0.8 }, -100, 100), 0, 1e-9)
  })
  it('in the lesson scenario the error grows with distance and reweighting lowers it', () => {
    const d = sampleTraining(N_TRAIN, 12)
    const plain = fitLineW(d.x, d.y)
    const at = (mu: number) => avgSqError(plain, { mu, sigma: 0.8 })
    expect(at(6)).toBeGreaterThan(avgSqError(plain, TRAIN))
    expect(at(8)).toBeGreaterThan(10 * at(6))
    const dep = { mu: 6, sigma: 0.8 }
    const refit = fitLineW(d.x, d.y, importanceWeights(d.x, dep, TRAIN))
    expect(avgSqError(refit, dep)).toBeLessThan(at(6))
  })
})

describe('label shift', () => {
  it('within-class rates at threshold 0 with separation 2', () => {
    const r = classRates(0, 2)
    close(r.recall, 0.841345, 1e-6)
    close(r.fpr, 0.158655, 1e-6)
  })
  it('stated probability and its inverse', () => {
    close(statedProb(0, 2, 0.3), 0.3)
    close(scoreAt(0.5, 2, 0.3), Math.log(7 / 3) / 2)
    close(statedProb(scoreAt(0.8, 2, 0.3), 2, 0.3), 0.8)
  })
  it('hand-worked counts: share 10%, recall 0.8, false positive rate 0.05', () => {
    const c = mixCounts(0.1, 0.8, 0.05, 1000)
    expect(c).toEqual({ tp: 80, fp: 45, fn: 20, tn: 855 })
    const r = mixRates(c)
    close(r.precision, 0.64)
    close(r.accuracy, 0.935)
    close(1 - mixtureError([0.1, 0.9], [0.2, 0.05]), 0.935)
  })
  it('changing the mix moves precision and accuracy but not recall or false positive rate', () => {
    const a = mixRates(mixCounts(0.1, 0.8, 0.05, 1000))
    const b = mixRates(mixCounts(0.5, 0.8, 0.05, 1000))
    close(a.recall, 0.8)
    close(b.recall, 0.8)
    close(a.fpr, 0.05)
    close(b.fpr, 0.05)
    close(b.precision, 400 / 425)
    close(b.accuracy, 0.875)
  })
  it('precision is undefined when nothing is flagged', () => {
    expect(mixRates({ tp: 0, fp: 0, fn: 10, tn: 90 }).precision).toBeNaN()
  })
})

describe('prior correction', () => {
  it('hand-worked: 0.8 stated, trained at 50%, deployed at 10%', () => {
    // odds 4, times (0.1 / 0.9) / 1 = 4 / 9, probability 4 / 13.
    close(priorCorrect(0.8, 0.5, 0.1), 4 / 13)
  })
  it('hand-worked: 0.6 stated, trained at 30%, deployed at 10%', () => {
    // odds 1.5, times (1 / 9) / (3 / 7) = 7 / 27, giving 7 / 18, probability 7 / 25.
    close(priorCorrect(0.6, 0.3, 0.1), 0.28)
  })
  it('does nothing without a shift and can be undone', () => {
    close(priorCorrect(0.37, 0.3, 0.3), 0.37)
    close(priorCorrect(priorCorrect(0.37, 0.3, 0.1), 0.1, 0.3), 0.37)
  })
  it("equals Bayes' rule worked from the two score piles", () => {
    const z = 0.7
    const pos = 0.1 * normalPdf(z, 1)
    const neg = 0.9 * normalPdf(z, -1)
    close(priorCorrect(statedProb(z, 2, 0.3), 0.3, 0.1), pos / (pos + neg))
  })
  it('calibration gap: zero without shift, zero after correction, and |difference of shares| when scores carry no information', () => {
    close(calibrationGap(2, 0.3, 0.3), 0, 1e-12)
    expect(calibrationGap(2, 0.3, 0.1)).toBeGreaterThan(0.05)
    close(calibrationGap(2, 0.3, 0.1, true), 0, 1e-12)
    close(calibrationGap(0, 0.3, 0.1), 0.2, 1e-9)
  })
  it('moving deployment twice as far away makes the average error more than ten times larger, as the prediction says', () => {
    const { x, y } = sampleTraining(N_TRAIN, 12)
    const err = (mu: number) => avgSqError(fitLineW(x, y), { mu, sigma: 0.8 })
    expect(err(8) / err(6)).toBeGreaterThan(10)
  })
})
