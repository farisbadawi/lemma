import { describe, expect, it } from 'vitest'
import {
  accuracyDiffs,
  allResamples,
  bootstrapStat,
  cellCounts,
  correlation,
  gridBins,
  histogram,
  leftOutShare,
  makeTestSet,
  meanOf,
  medianOf,
  normalInterval,
  percentileInterval,
  pickCounts,
  probLeftOut,
  quantile,
  resampleIndices,
  sdOf,
  statistic,
  studyData,
  waitTimes,
  zFor,
} from './bootstrap'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const popSd = (xs: number[]) => Math.sqrt(meanOf(xs.map((v) => (v - meanOf(xs)) ** 2)))

describe('summary statistics', () => {
  it('mean, median and sd of 1, 2, 6', () => {
    expect(meanOf([1, 2, 6])).toBe(3)
    expect(medianOf([6, 1, 2])).toBe(2)
    close(sdOf([1, 2, 6]), Math.sqrt(7)) // squared distances 4 + 1 + 9 = 14, divided by n − 1 = 2
  })
  it('median of an even count averages the two middle values', () => {
    expect(medianOf([9, 1, 6, 2])).toBe(4)
  })
  it('correlation worked by hand', () => {
    // x = 1, 2, 3 and y = 1, 3, 2: Sxy = 1, Sxx = 2, Syy = 2, so r = 1 / 2.
    close(correlation([1, 2, 3], [1, 3, 2]), 0.5)
    close(correlation([1, 2, 3], [2, 4, 6]), 1)
    close(correlation([1, 2, 3], [9, 5, 1]), -1)
    expect(correlation([2, 2, 2], [1, 3, 2])).toBeNaN()
  })
  it('statistic picks the right column', () => {
    expect(statistic('mean', [0, 0, 0], [1, 2, 6])).toBe(3)
    expect(statistic('median', [0, 0, 0], [1, 2, 6])).toBe(2)
    close(statistic('corr', [1, 2, 3], [1, 3, 2]), 0.5)
  })
})

describe('resampling with replacement', () => {
  it('a resample has n picks, all valid positions, and is reproducible from the seed', () => {
    const a = resampleIndices(10, mulberry32(1))
    expect(a).toHaveLength(10)
    expect(a.every((i) => Number.isInteger(i) && i >= 0 && i < 10)).toBe(true)
    expect(resampleIndices(10, mulberry32(1))).toEqual(a)
    expect(pickCounts(a, 10).reduce((s, v) => s + v, 0)).toBe(10)
  })
  it('counts repeats and left-out points', () => {
    expect(pickCounts([2, 0, 0, 2, 4], 5)).toEqual([2, 0, 2, 0, 1])
    expect(leftOutShare([2, 0, 0, 2, 4], 5)).toBe(0.4) // positions 1 and 3 never picked
    close(leftOutShare([0, 0, 2], 3), 1 / 3)
    expect(leftOutShare([0, 1, 2], 3)).toBe(0)
  })
  it('chance of being left out: (1 − 1/n)^n, heading to 1/e', () => {
    close(probLeftOut(3), 8 / 27)
    close(probLeftOut(4), 81 / 256)
    close(probLeftOut(10), 0.3486784401)
    close(probLeftOut(1000), Math.exp(-1), 2e-4)
    expect(probLeftOut(1000)).toBeLessThan(Math.exp(-1))
  })
  it('all 27 resamples of three points, checked by hand', () => {
    const all = allResamples(3)
    expect(all).toHaveLength(27)
    const data = [1, 2, 6]
    const means = all.map((idx) => meanOf(idx.map((i) => data[i])))
    close(meanOf(means), 3) // centred on the sample mean
    close(popSd(means) ** 2, 14 / 9) // (14/3) / 3
    expect(means.filter((m) => Math.abs(m - 6) < 1e-12)).toHaveLength(1) // only 6, 6, 6
    expect(means.filter((m) => Math.abs(m - 3) < 1e-12)).toHaveLength(6) // 1, 2, 6 in any order
    expect(means.filter((m) => Math.abs(m - 8 / 3) < 1e-12)).toHaveLength(3) // two 1s and a 6
    // Point 2 (position 1) is missing from exactly 2³ = 8 of the 27.
    expect(all.filter((idx) => !idx.includes(1))).toHaveLength(8)
    close(meanOf(all.map((idx) => leftOutShare(idx, 3))), 8 / 27)
  })
  it('random resampling agrees with the full enumeration', () => {
    const r = mulberry32(5)
    const means = bootstrapStat('mean', [0, 0, 0], [1, 2, 6], 20000, r)
    close(meanOf(means), 3, 0.03)
    close(sdOf(means), Math.sqrt(14 / 9), 0.02)
    const r2 = mulberry32(6)
    const out = Array.from({ length: 20000 }, () => leftOutShare(resampleIndices(30, r2), 30))
    close(meanOf(out), probLeftOut(30), 0.003)
  })
  it('rows stay together: perfectly correlated columns stay perfectly correlated', () => {
    const vals = bootstrapStat('corr', [1, 2, 3, 4, 5], [3, 5, 7, 9, 11], 300, mulberry32(2))
    expect(vals).toHaveLength(300)
    for (const v of vals) close(v, 1, 1e-9)
  })
})

describe('intervals', () => {
  it('quantile interpolates between sorted values', () => {
    expect(quantile([1, 2, 3, 4, 5], 0.5)).toBe(3)
    close(quantile([1, 2, 3, 4], 0.25), 1.75) // position 3 × 0.25 = 0.75 of the way from 1 to 2
    expect(quantile([1, 2, 3, 4], 0)).toBe(1)
    expect(quantile([1, 2, 3, 4], 1)).toBe(4)
  })
  it('percentile interval of 11 values at 80% runs from the 2nd smallest to the 2nd largest', () => {
    const pile = [3.0, 2.1, 4.2, 2.4, 3.8, 2.6, 3.4, 2.7, 3.3, 2.9, 3.1]
    const { lo, hi, tail } = percentileInterval(pile, 0.8)
    close(tail, 0.1)
    close(lo, 2.4)
    close(hi, 3.8)
  })
  it('percentile interval of 1..101 at 90% is [6, 96]', () => {
    const { lo, hi } = percentileInterval(Array.from({ length: 101 }, (_, i) => 101 - i), 0.9)
    close(lo, 6)
    close(hi, 96)
  })
  it('z for the usual confidence levels', () => {
    close(zFor(0.95), 1.959964, 1e-5)
    close(zFor(0.9), 1.644854, 1e-5)
    close(zFor(0.99), 2.575829, 1e-5)
    close(zFor(0.8), 1.281552, 1e-5)
  })
  it('textbook interval for 1, 2, 6', () => {
    const t = normalInterval([1, 2, 6], 0.95)
    close(t.se, Math.sqrt(7 / 3)) // s / √n = √7 / √3
    close(t.lo, 3 - 1.959964 * 1.527525, 1e-4)
    close(t.hi, 3 + 1.959964 * 1.527525, 1e-4)
  })
  it('for a mean the bootstrap and the textbook interval agree', () => {
    const { hours, score } = studyData(25, mulberry32(11))
    const pile = bootstrapStat('mean', hours, score, 4000, mulberry32(3))
    const p = percentileInterval(pile, 0.95)
    const t = normalInterval(score, 0.95)
    close(p.lo, t.lo, 0.12 * (t.hi - t.lo))
    close(p.hi, t.hi, 0.12 * (t.hi - t.lo))
    // sd of the pile is s/√n shrunk by √((n − 1)/n).
    close(sdOf(pile), t.se * Math.sqrt(24 / 25), 0.04 * t.se)
  })
})

describe('histogram bins', () => {
  it('means of 1, 2, 6 move in thirds: one bar per possible mean', () => {
    const b = gridBins(0.7, 6.3, 36, 1 / 3)
    close(b.bw, 1 / 3)
    const means = allResamples(3).map((idx) => meanOf(idx.map((i) => [1, 2, 6][i])))
    const h = histogram(means, b)
    expect(h.reduce((s, v) => s + v, 0)).toBe(27)
    expect(Math.max(...h)).toBe(6) // the mean 3 is the most common, six ways
    expect(h.filter((c) => c > 0)).toHaveLength(10) // sums 3, 4, 5, 6, 8, 9, 10, 13, 14, 18
  })
  it('grid points never sit on a bin edge', () => {
    for (const step of [0.1, 1 / 3, 1 / 500]) {
      const b = gridBins(-0.123, 0.377, 40, step)
      close(b.bw / step, Math.round(b.bw / step), 1e-9)
      expect(b.e0).toBeLessThanOrEqual(-0.123)
      expect(b.e0 + b.k * b.bw).toBeGreaterThanOrEqual(0.377 - 1e-9)
      for (let k = -3; k <= 3; k++) {
        const pos = (k * step - b.e0) / step
        close(Math.abs(pos - Math.round(pos)), 0.5, 1e-6)
      }
    }
  })
  it('plain bins split the range evenly and ignore values outside', () => {
    const b = gridBins(0, 10, 5)
    expect(b).toEqual({ e0: 0, bw: 2, k: 5 })
    expect(histogram([-1, 0.5, 1.5, 2.5, 9.9, 10.5], b)).toEqual([2, 1, 0, 0, 1])
  })
})

describe('datasets', () => {
  it('waiting times are whole minutes between 1 and 30 and reproducible', () => {
    const w = waitTimes(30, mulberry32(4))
    expect(w.every((v) => Number.isInteger(v) && v >= 1 && v <= 30)).toBe(true)
    expect(waitTimes(30, mulberry32(4))).toEqual(w)
  })
  it('study data: more hours go with higher scores', () => {
    const { hours, score } = studyData(25, mulberry32(11))
    expect(hours).toHaveLength(25)
    expect(hours.every((h) => h >= 1 && h <= 10 && Number.isInteger(h * 2))).toBe(true)
    expect(correlation(hours, score)).toBeGreaterThan(0.5)
  })
})

describe('two models on one test set', () => {
  const ts = makeTestSet(500, 0.8, 0.04, 0.1, mulberry32(9))
  it('cell counts match the hand calculation', () => {
    // 50 disagreements split 35 / 15, so B is right on 385 + 15 = 400 and A on 385 + 35 = 420.
    expect(cellCounts(ts)).toEqual({ both: 385, onlyA: 35, onlyB: 15, neither: 65 })
    close(meanOf(ts.a), 0.84)
    close(meanOf(ts.b), 0.8)
    close(meanOf(ts.a) - meanOf(ts.b), (35 - 15) / 500)
  })
  it('smallest disagreement: every disagreement favours A', () => {
    const c = cellCounts(makeTestSet(200, 0.8, 0.04, 0.04, mulberry32(1)))
    expect(c).toEqual({ both: 160, onlyA: 8, onlyB: 0, neither: 32 })
  })
  it('paired spread is √((d − gap²)/n); unpaired is √((pA qA + pB qB)/n)', () => {
    const paired = accuracyDiffs(ts, 6000, true, mulberry32(21))
    const unpaired = accuracyDiffs(ts, 6000, false, mulberry32(22))
    close(meanOf(paired), 0.04, 0.001)
    close(meanOf(unpaired), 0.04, 0.0015)
    close(sdOf(paired), Math.sqrt((0.1 - 0.04 ** 2) / 500), 0.0006) // 0.01403
    close(sdOf(unpaired), Math.sqrt((0.84 * 0.16 + 0.8 * 0.2) / 500), 0.001) // 0.02427
  })
  it('the conclusion flips when the pairing is broken', () => {
    const p = percentileInterval(accuracyDiffs(ts, 4000, true, mulberry32(31)), 0.95)
    const u = percentileInterval(accuracyDiffs(ts, 4000, false, mulberry32(32)), 0.95)
    expect(p.lo).toBeGreaterThan(0) // excludes zero: A is ahead
    expect(u.lo).toBeLessThan(0) // includes zero: cannot tell
    expect(u.hi - u.lo).toBeGreaterThan(1.5 * (p.hi - p.lo))
  })
  it('every bootstrap difference is a whole number of examples over n', () => {
    for (const d of accuracyDiffs(ts, 50, true, mulberry32(2))) close(d * 500, Math.round(d * 500), 1e-9)
  })
})
