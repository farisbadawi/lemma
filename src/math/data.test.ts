import { describe as suite, expect, it } from 'vitest'
import {
  applyScaler,
  catMeans,
  centredOffsets,
  clipAbove,
  corr,
  describe,
  equalSpacingGap,
  fillGaps,
  histogram,
  indicatorFit,
  integerFit,
  iqr,
  leastSquares,
  lineFit,
  makeSkewed,
  makeSurvey,
  mean,
  median,
  missingMask,
  oneHot,
  prepare,
  quantile,
  robustScaler,
  rowsFrom,
  standardScaler,
  std,
  summarise,
  variance,
} from './data'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const closeAll = (a: number[], b: number[], tol = 1e-9) => (expect(a.length).toBe(b.length), a.forEach((v, i) => close(v, b[i], tol)))

suite('summaries', () => {
  it('mean, variance and standard deviation of 2, 4, 12', () => {
    close(mean([2, 4, 12]), 6)
    close(variance([2, 4, 12]), 56 / 3) // (16 + 4 + 36) / 3
    close(std([2, 4, 12]), Math.sqrt(56 / 3))
  })

  it('quantiles interpolate between sorted values, whatever the input order', () => {
    const v = [80, 2, 8, 4, 6]
    close(median(v), 6)
    close(quantile(v, 0.25), 4)
    close(quantile(v, 0.75), 8)
    close(iqr(v), 4)
    close(median([4, 1, 3, 2]), 2.5)
    close(quantile([1, 2, 3, 4], 0.25), 1.75) // position 0.75 between 1 and 2
    close(quantile([1, 2, 3, 4], 1), 4)
  })

  it('line and correlation for codes 1, 2, 3 against 10, 4, 7', () => {
    const l = lineFit([1, 2, 3], [10, 4, 7])
    close(l.slope, -1.5) // (7 - 10) / 2
    close(l.intercept, 10) // through the mean point (2, 7)
    close(corr([1, 2, 3], [10, 4, 7]), -0.5) // -3 / sqrt(2 * 18)
    close(corr([1, 2, 3], [5, 5, 5]), 0)
    close(lineFit([2, 2, 2], [1, 2, 3]).slope, 0)
  })
})

suite('missing values', () => {
  const x = [1, 2, 3, 4, 5]
  const miss = [false, false, false, true, true]

  it('mean fill: 2, 4, 12 and two blanks become 2, 4, 12, 6, 6 and the variance falls by 3/5', () => {
    const f = fillGaps(x, [2, 4, 12, 99, 99], miss, 'mean')
    expect(f.y).toEqual([2, 4, 12, 6, 6])
    expect(f.filled).toEqual(miss)
    close(variance(f.y), 11.2) // 56 / 5
    close(variance(f.y) / variance([2, 4, 12]), 3 / 5)
    close(mean(f.y), 6) // the mean does not move
  })

  it('median fill uses 4, and dropping keeps only the three complete rows', () => {
    expect(fillGaps(x, [2, 4, 12, 99, 99], miss, 'median').y).toEqual([2, 4, 12, 4, 4])
    const d = fillGaps(x, [2, 4, 12, 99, 99], miss, 'drop')
    expect(d.x).toEqual([1, 2, 3])
    expect(d.y).toEqual([2, 4, 12])
    expect(d.filled).toEqual([false, false, false])
  })

  it('line fill reads the blanks off the line through the complete rows', () => {
    const f = fillGaps(x, [2, 4, 6, 99, 99], miss, 'line') // complete rows lie on y = 2x
    closeAll(f.y, [2, 4, 6, 8, 10])
  })

  it('on a real sample: mean fill scales variance by the share observed, line fill keeps the slope', () => {
    const s = makeSurvey(7)
    for (const share of [0.1, 0.3, 0.55]) {
      for (const nar of [false, true]) {
        const m = missingMask(s.y, share, nar, 7)
        const seen = s.y.filter((_, i) => !m[i])
        close(variance(fillGaps(s.x, s.y, m, 'mean').y) / variance(seen), seen.length / s.y.length)
        const kept = fillGaps(s.x, s.y, m, 'drop')
        const lined = fillGaps(s.x, s.y, m, 'line')
        close(describe(lined.x, lined.y).slope, describe(kept.x, kept.y).slope, 1e-9)
        expect(describe(lined.x, lined.y).corr).toBeGreaterThan(describe(kept.x, kept.y).corr)
      }
    }
  })

  it('the mask hides exactly the requested share, reproducibly, and only ever grows with the share', () => {
    const s = makeSurvey(3)
    expect(missingMask(s.y, 0, false, 3).filter(Boolean).length).toBe(0)
    expect(missingMask(s.y, 0.3, false, 3).filter(Boolean).length).toBe(12)
    expect(missingMask(s.y, 0.3, true, 3).filter(Boolean).length).toBe(12)
    expect(missingMask(s.y, 0.3, true, 3)).toEqual(missingMask(s.y, 0.3, true, 3))
    const [small, big] = [missingMask(s.y, 0.2, true, 3), missingMask(s.y, 0.5, true, 3)]
    small.forEach((b, i) => b && expect(big[i]).toBe(true))
  })

  it('not at random: the hidden values are larger, so the values left over average too low', () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const s = makeSurvey(seed)
      const m = missingMask(s.y, 0.3, true, seed)
      const hidden = mean(s.y.filter((_, i) => m[i]))
      const seen = mean(s.y.filter((_, i) => !m[i]))
      expect(hidden).toBeGreaterThan(seen + 10)
      expect(seen).toBeLessThan(mean(s.y))
    }
  })
})

suite('encoding categories', () => {
  const single = rowsFrom([10, 4, 7], [[0], [0], [0]])

  it('one-hot rows and least squares on a tiny table', () => {
    expect(oneHot(1, 3)).toEqual([0, 1, 0])
    closeAll(leastSquares([[1, 1], [2, 1], [3, 1]], [10, 4, 7])!, [-1.5, 10])
  })

  it('integer codes 1, 2, 3 on averages 10, 4, 7: predictions 8.5, 7, 5.5 and error 4.5', () => {
    const f = integerFit(single, [1, 2, 3])
    closeAll(f.weights, [-1.5, 10])
    closeAll(f.preds, [8.5, 7, 5.5])
    close(f.gapMse, 4.5) // (2.25 + 9 + 2.25) / 3
    close(f.preds[1], (f.preds[0] + f.preds[2]) / 2) // the middle is forced halfway
  })

  it('swapping two codes changes the integer fit: 10, 7, 4 in code order is a perfect line', () => {
    const f = integerFit(single, [1, 3, 2])
    close(f.gapMse, 0)
    closeAll(f.preds, [10, 4, 7])
  })

  it('indicators recover every category average, in any order and with unequal group sizes', () => {
    const f = indicatorFit(single, 3)
    closeAll(f.preds, [10, 4, 7])
    close(f.gapMse, 0)
    closeAll(indicatorFit({ cats: [0, 0, 1], ys: [1, 3, 10] }, 2).weights, [2, 10])
  })

  it('scatter around the averages does not move either fit, and the shortcut (2/9)d² matches', () => {
    const off = centredOffsets(11, 3, 6, 0.7)
    off.forEach((o) => close(o.reduce((a, b) => a + b, 0), 0, 1e-12))
    const rows = rowsFrom([10, 4, 7], off)
    expect(rows.ys.length).toBe(18)
    closeAll(catMeans(rows, 3), [10, 4, 7])
    close(integerFit(rows, [1, 2, 3]).gapMse, 4.5)
    close(indicatorFit(rows, 3).gapMse, 0)
    close(equalSpacingGap(10, 4, 7), 4.5) // d = 4 - 8.5
    close(equalSpacingGap(10, 7, 4), 0)
    close(integerFit(rowsFrom([3, 12, 6], off), [1, 2, 3]).gapMse, equalSpacingGap(3, 12, 6)) // d = 7.5, error 12.5
    close(equalSpacingGap(3, 12, 6), 12.5)
  })
})

suite('skew, clipping and scaling', () => {
  const v = [2, 4, 6, 8, 80]

  it('clipping pulls values above the percentile down to it', () => {
    expect(clipAbove(v, 75)).toEqual([2, 4, 6, 8, 8])
    expect(clipAbove(v, 50)).toEqual([2, 4, 6, 6, 6])
    expect(clipAbove(v, 100)).toEqual(v)
    closeAll(prepare([10, 100, 1000], { clipPct: 100, log: true }), [1, 2, 3])
    closeAll(prepare([10, 100, 1000], { clipPct: 50, log: true }), [1, 2, 2])
  })

  it('standard scaling of 2, 4, 6, 8, 80: mean 20, std sqrt(904), ordinary points squeezed together', () => {
    const s = standardScaler(v)
    close(s.centre, 20)
    close(s.scale, Math.sqrt(904))
    const z = applyScaler(v, s)
    closeAll(z, [-0.5987, -0.5322, -0.4656, -0.3991, 1.9956], 1e-4)
    expect(z[3] - z[0]).toBeLessThan(0.2)
  })

  it('robust scaling of the same values: median 6, IQR 4, spacing kept', () => {
    const s = robustScaler(v)
    close(s.centre, 6)
    close(s.scale, 4)
    closeAll(applyScaler(v, s), [-1, -0.5, 0, 0.5, 18.5])
  })

  it('a scaler fitted on training rows is applied unchanged to a test value', () => {
    const s = standardScaler([10, 20, 30]) // mean 20, variance 200/3
    closeAll(applyScaler([40], s), [Math.sqrt(6)])
    expect(applyScaler([5, 5], { centre: 5, scale: 0 })).toEqual([0, 0])
  })

  it('moving the outlier: mean moves by distance/n, median and IQR stay, scaled outlier stays under sqrt(n)', () => {
    const base = makeSkewed(5, 40)
    expect(Math.max(...base)).toBeLessThan(100)
    expect(Math.min(...base)).toBeGreaterThan(0)
    const [a, b] = [summarise([...base, 200]), summarise([...base, 400])]
    close(b.mean - a.mean, 200 / 41)
    close(b.median, a.median)
    close(b.iqr, a.iqr)
    expect(b.sd).toBeGreaterThan(a.sd)
    for (const out of [100, 400, 4000, 4e6]) {
      const all = [...base, out]
      const z = applyScaler(all, standardScaler(all))
      expect(z[40]).toBeLessThan(Math.sqrt(41))
      expect(z[40]).toBeGreaterThan(3)
    }
    const span = (out: number, robust: boolean) => {
      const all = [...base, out]
      const z = applyScaler(all, robust ? robustScaler(all) : standardScaler(all)).slice(0, 40)
      return Math.max(...z) - Math.min(...z)
    }
    expect(span(400, false)).toBeLessThan(span(100, false) / 2)
    close(span(400, true), span(100, true))
  })

  it('histogram counts with the top edge in the last bin and outside values ignored', () => {
    expect(histogram([1, 2, 2, 3, 9, 10, 11, -1], 0, 10, 5)).toEqual([1, 3, 0, 0, 2])
    expect(histogram(makeSkewed(5, 40), 0, 420, 42).reduce((a, b) => a + b, 0)).toBe(40)
  })
})
