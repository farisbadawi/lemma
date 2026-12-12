import { describe, expect, it } from 'vitest'
import { DATA, argmax, doubleSum, prod, range, running, sum, term } from './notation'

describe('sums and products', () => {
  it('closed forms match the loop', () => {
    for (let n = 1; n <= 12; n++) {
      expect(sum((i) => i, 1, n)).toBe((n * (n + 1)) / 2)
      expect(sum((i) => i * i, 1, n)).toBe((n * (n + 1) * (2 * n + 1)) / 6)
      expect(sum((i) => 2 ** i, 0, n)).toBe(2 ** (n + 1) - 1)
    }
    expect(prod((i) => i, 1, 5)).toBe(120)
  })
  it('empty sum is 0, empty product is 1', () => {
    expect(range(3, 2)).toEqual([])
    expect(sum((i) => i, 3, 2)).toBe(0)
    expect(prod((i) => i, 3, 2)).toBe(1)
  })
  it('running totals and terms', () => {
    expect(running('sum', (i) => term('sq', i), 1, 4)).toEqual([1, 5, 14, 30])
    expect(running('prod', (i) => term('i', i), 1, 4)).toEqual([1, 2, 6, 24])
    expect(term('recip', 0)).toBeNaN()
    expect(term('data', 1)).toBe(3)
    expect(term('data', 9)).toBeNaN()
    expect(sum((i) => term('data', i), 1, 8)).toBe(31)
  })
  it('argmax returns a 1-based index', () => {
    expect(argmax([0.1, 0.7, 0.2])).toBe(2)
    expect(argmax(DATA)).toBe(6)
  })
  it('double sums agree in either order and respect j ≤ i', () => {
    const A = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ]
    const d = doubleSum(A, 3, 3)
    expect(d.total).toBe(45)
    expect(d.rowSums).toEqual([6, 15, 24])
    expect(d.colSums.reduce((a, b) => a + b, 0)).toBe(45)
    const L = doubleSum(A, 3, 3, true)
    expect(L.total).toBe(1 + 4 + 5 + 7 + 8 + 9)
    expect(doubleSum(A, 2, 2).total).toBe(12)
  })
})
