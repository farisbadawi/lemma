import { describe, expect, it } from 'vitest'
import { growth, logb, longProduct, probabilities, sciFromLog10 } from './explog'

describe('exponent and log rules', () => {
  it('logs undo exponents and turn products into sums', () => {
    expect(logb(2, 32)).toBeCloseTo(5, 12)
    expect(logb(10, 1000)).toBeCloseTo(3, 12)
    expect(logb(2, 2 ** 3 * 2 ** 2)).toBeCloseTo(3 + 2, 12)
    expect(logb(10, 0.01 * 0.001)).toBeCloseTo(-5, 12)
    expect(logb(3, 81)).toBeCloseTo(Math.log10(81) / Math.log10(3), 12)
    expect(logb(2, 0)).toBeNaN()
    expect(logb(1, 5)).toBeNaN()
  })
  it('mantissa and exponent from a log, beyond float range', () => {
    const [m, e] = sciFromLog10(-500 + Math.log10(3.2))
    expect(m).toBeCloseTo(3.2, 9)
    expect(e).toBe(-500)
    expect(sciFromLog10(2)).toEqual([1, 2])
  })
})

describe('long products underflow; log sums do not', () => {
  it('constant 0.1: float64 dies after about 324 factors, float32 after about 45', () => {
    const p = Array(400).fill(0.1)
    const d = longProduct(p)
    expect(d.firstZero).toBeGreaterThan(320)
    expect(d.firstZero).toBeLessThan(330)
    expect(d.prod[400]).toBe(0)
    expect(d.logSum[400]).toBeCloseTo(400 * Math.log(0.1), 8)
    const s = longProduct(p, true)
    expect(s.firstZero).toBeGreaterThan(40)
    expect(s.firstZero).toBeLessThan(50)
  })
  it('before underflow the product and exp(log sum) agree', () => {
    const p = probabilities(0.3, 200)
    expect(p.every((v) => v > 0 && v < 1)).toBe(true)
    const d = longProduct(p)
    expect(Math.log(d.prod[50])).toBeCloseTo(d.logSum[50], 8)
    expect(probabilities(0.3, 5)).toEqual(probabilities(0.3, 5))
  })
  it('growth data', () => {
    const g = growth(2, 10)
    expect(g[10].exp).toBe(1024)
    expect(g[3].lin).toBe(6100)
  })
})
