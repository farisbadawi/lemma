import { describe, expect, it } from 'vitest'
import { RULES, anyFalseAlarm, bhCutoff, drawPValues, histogram, latticeBins, normalCdf, normalInv, pTwoSided, pValue, power, powerParts, reject, sampleSizeApprox, sampleSizeFor, scoreRuns, seDiff, shareBeyond, simulateDiff, tally, threshold, zCrit } from './testing'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('the bell curve', () => {
  it('normalCdf matches table values', () => {
    close(normalCdf(0), 0.5)
    close(normalCdf(1), 0.8413447461, 1e-9)
    close(normalCdf(1.96), 0.9750021049, 1e-9)
    close(normalCdf(-3), 0.0013498980, 1e-9)
    close(normalCdf(-1.5) + normalCdf(1.5), 1, 1e-12)
  })
  it('normalInv matches table values and undoes normalCdf', () => {
    close(normalInv(0.975), 1.959963985, 1e-8)
    close(normalInv(0.8), 0.841621234, 1e-8)
    close(normalInv(0.5), 0, 1e-12)
    for (const p of [0.0005, 0.01, 0.3, 0.77, 0.999]) close(normalCdf(normalInv(p)), p, 1e-11)
    expect(normalInv(0)).toBe(-Infinity)
    expect(normalInv(1.2)).toBeNaN()
  })
})

describe('one test', () => {
  it('standard error of a difference: sigma * sqrt(2 / n)', () => {
    close(seDiff(40, 800), 2) // 40 * sqrt(1/400)
    close(seDiff(40, 1000), 1.7888543820, 1e-9)
    close(seDiff(40, 4000), seDiff(40, 1000) / 2) // four times the data, half the wobble
  })
  it('p-values of the worked example: a 2-point gain at n = 1000 and n = 4000', () => {
    close(pTwoSided(1.96), 0.05, 1e-5)
    close(pTwoSided(-1.96), pTwoSided(1.96))
    close(pValue(2, 40, 1000), 0.2636, 5e-4) // z = 1.118, table: 2 * (1 - 0.8682)
    close(pValue(2, 40, 4000), 0.0253, 5e-4) // z = 2.236, table: 2 * (1 - 0.98733)
    close(pValue(0, 40, 1000), 1)
    close(pValue(0.2, 40, 1e6), 0.0004, 1e-4) // tiny gain, huge sample
  })
  it('critical values', () => {
    close(zCrit(0.05), 1.959964, 1e-6)
    close(zCrit(0.01), 2.575829, 1e-6)
    close(zCrit(0.05 / 20), 3.023341, 1e-5) // Bonferroni bar for 20 tests
  })
})

describe('power and sample size', () => {
  it('power of the worked example is about 20%', () => {
    const q = powerParts(2, 40, 1000, 0.05)
    close(q.cutoff, 1.959964 * 1.7888544, 1e-5)
    close(q.upper, normalCdf(2 / 1.7888544 - 1.959964), 1e-6) // Phi(-0.842) = 0.1999
    close(q.upper, 0.1999, 2e-4)
    close(q.lower, 0.00104, 2e-5) // Phi(-3.078)
    close(q.power + q.miss, 1)
    close(power(2, 40, 1000, 0.05), 0.201, 5e-4)
  })
  it('with no real effect the test fires at exactly alpha', () => {
    for (const a of [0.001, 0.05, 0.2]) close(power(0, 40, 2000, a), a, 1e-9)
  })
  it('power grows with effect size, sample size and alpha', () => {
    expect(power(3, 40, 1000, 0.05)).toBeGreaterThan(power(2, 40, 1000, 0.05))
    expect(power(2, 40, 4000, 0.05)).toBeGreaterThan(power(2, 40, 1000, 0.05))
    expect(power(2, 40, 1000, 0.1)).toBeGreaterThan(power(2, 40, 1000, 0.05))
    close(power(-2, 40, 1000, 0.05), power(2, 40, 1000, 0.05)) // two-sided: direction does not matter
  })
  it('sample size for 80% power', () => {
    close(sampleSizeApprox(2, 40, 0.05), 800 * (1.959964 + 0.841621) ** 2, 0.01) // 6279.1
    expect(sampleSizeFor(2, 40, 0.05)).toBe(6280)
    expect(sampleSizeFor(4, 40, 0.05)).toBe(1570) // double the effect, a quarter of the data
    expect(sampleSizeFor(0.5, 1, 0.05)).toBe(63) // textbook: half a standard deviation needs 63 per group
    expect(sampleSizeFor(0, 40, 0.05)).toBe(Infinity)
    const n = sampleSizeFor(1.3, 40, 0.01, 0.9)
    expect(power(1.3, 40, n, 0.01)).toBeGreaterThanOrEqual(0.9)
    expect(power(1.3, 40, n - 1, 0.01)).toBeLessThan(0.9)
  })
})

describe('simulated experiments', () => {
  it('equal models: gaps centre on zero with the predicted standard error', () => {
    const r = mulberry32(3)
    const xs = Array.from({ length: 4000 }, () => simulateDiff(500, 0.8, 0.8, r))
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length
    const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length)
    close(mean, 0, 0.002)
    close(sd, seDiff(0.4, 500), 0.001) // 0.4 * sqrt(2/500) = 0.0253
    close(shareBeyond(xs, 0.05), pValue(0.05, 0.4, 500), 0.02)
  })
  it('a better model shifts the gap by its true gain', () => {
    const r = mulberry32(5)
    const xs = Array.from({ length: 2000 }, () => simulateDiff(500, 0.8, 0.85, r))
    close(xs.reduce((a, b) => a + b, 0) / xs.length, 0.05, 0.003)
  })
  it('lattice bins hold an odd number of lattice points and never put one on an edge', () => {
    const b = latticeBins(0.1, 0.6, -8, 8) // 0.6 / 0.1 = 6 points, bumped to 7
    close(b.bw, 0.7)
    expect(b.e0).toBeLessThanOrEqual(-8)
    expect(b.e0 + b.count * b.bw).toBeGreaterThanOrEqual(8)
    const h = histogram([-0.3, 0, 0.3, 0.4, 0.7, 99], b)
    const j0 = Math.floor((0 - b.e0) / b.bw)
    expect(h[j0]).toBe(3) // -0.3, 0 and 0.3 share the bin centred on zero
    expect(h[j0 + 1]).toBe(2) // 0.4 and 0.7 fall in the next one
    expect(h.reduce((a, c) => a + c, 0)).toBe(5) // 99 is out of range
    expect(latticeBins(0.1, 0.02, -1, 1).bw).toBeCloseTo(0.1) // never narrower than one step
  })
  it('shareBeyond counts both tails, and exact ties as half', () => {
    close(shareBeyond([-3, -1, 0, 1.5, 2.5], 2), 0.4)
    close(shareBeyond([-2, 0, 3], 2), 0.5) // (0.5 + 0 + 1) / 3
    close(shareBeyond([1, 2, 3], 0.5), 1)
    expect(shareBeyond([], 1)).toBeNaN()
  })
})

describe('many tests at once', () => {
  it('chance of at least one false alarm', () => {
    close(anyFalseAlarm(0.05, 1), 0.05)
    close(anyFalseAlarm(0.05, 2), 0.0975) // 1 - 0.9025
    close(anyFalseAlarm(0.05, 20), 0.6415, 1e-4)
    close(anyFalseAlarm(0.05, 0), 0)
    expect(anyFalseAlarm(0.05 / 20, 20)).toBeLessThan(0.05) // Bonferroni keeps it under alpha
  })
  it('the three rules on the worked example: 4, 1 and 3 discoveries', () => {
    const p = [0.61, 0.027, 0.004, 0.045, 0.015] // deliberately unsorted
    expect(reject(p, 0.05, 'none')).toEqual([false, true, true, true, true])
    expect(reject(p, 0.05, 'bonferroni')).toEqual([false, false, true, false, false])
    expect(reject(p, 0.05, 'bh')).toEqual([false, true, true, false, true])
    close(threshold(p, 0.05, 'bonferroni'), 0.01)
    close(bhCutoff(p, 0.05), 0.027)
  })
  it('Benjamini-Hochberg is a step-up rule: a later pass rescues earlier failures', () => {
    // bars for m = 4: 0.0125, 0.025, 0.0375, 0.05. The smallest p misses its own bar, the third clears its bar.
    const p = [0.02, 0.021, 0.022, 0.9]
    expect(reject(p, 0.05, 'bh')).toEqual([true, true, true, false])
    expect(reject(p, 0.05, 'bonferroni')).toEqual([false, false, false, false])
    expect(bhCutoff([0.3, 0.4, 0.9], 0.05)).toBe(0)
    expect(reject([0.3, 0.4, 0.9], 0.05, 'bh')).toEqual([false, false, false])
  })
  it('tally scores decisions against the truth', () => {
    expect(tally([true, false, true, true, false], 2)).toEqual({ hits: 1, falseAlarms: 2, misses: 1 })
    expect(tally([false, false, false], 0)).toEqual({ hits: 0, falseAlarms: 0, misses: 0 })
  })
  it('null p-values are uniform and planted effects are caught at the predicted power', () => {
    const p0 = drawPValues(40000, 0, 3, mulberry32(11))
    close(p0.reduce((a, b) => a + b, 0) / p0.length, 0.5, 0.01)
    close(p0.filter((v) => v <= 0.05).length / p0.length, 0.05, 0.004)
    const p1 = drawPValues(40000, 40000, 3, mulberry32(12))
    close(p1.filter((v) => v <= 0.05).length / p1.length, normalCdf(3 - 1.959964) + normalCdf(-3 - 1.959964), 0.006) // 0.851
  })
  it('long-run scorecard: who controls what', () => {
    const nullRuns = Array.from({ length: 3000 }, (_, i) => drawPValues(20, 0, 3, mulberry32(100 + i)))
    const [none, bonf, bh] = RULES.map((r) => scoreRuns(nullRuns, 0, 0.05, r))
    close(none.anyFalse, anyFalseAlarm(0.05, 20), 0.03) // about 64%
    close(none.falseAlarms, 1, 0.06) // m * alpha = 1 per run
    expect(bonf.anyFalse).toBeLessThan(0.07)
    expect(bh.anyFalse).toBeLessThan(0.07)
    const runs = Array.from({ length: 3000 }, (_, i) => drawPValues(40, 8, 3, mulberry32(100 + i)))
    const [n2, b2, h2] = RULES.map((r) => scoreRuns(runs, 8, 0.05, r))
    close(n2.hits, 8 * 0.851, 0.1)
    close(n2.hits + n2.misses, 8)
    expect(b2.hits).toBeLessThan(h2.hits) // BH finds more than Bonferroni
    expect(h2.hits).toBeLessThan(n2.hits) // and fewer than no correction
    expect(h2.wrongShare).toBeLessThan(0.05) // BH keeps the false share of discoveries under alpha
    expect(n2.wrongShare).toBeGreaterThan(0.1) // no correction does not
    expect(b2.anyFalse).toBeLessThan(0.06)
  })
})
