import { describe, expect, it } from 'vitest'
import { BASES, lineThrough, mapPoint, slope, staged, transform, type BaseKey, type Pt } from './graphs'

describe('slope and lines', () => {
  it('rise over run, in either order', () => {
    expect(slope([1, 1], [3, 5])).toBe(2)
    expect(slope([3, 5], [1, 1])).toBe(2)
    expect(slope([-2, 5], [2, -3])).toBe(-2)
    expect(slope([2, 1], [2, 4])).toBeNaN()
  })
  it('the line passes through both points', () => {
    const p: Pt = [1, 1]
    const q: Pt = [3, 5]
    const L = lineThrough(p, q)!
    expect(L).toEqual({ m: 2, c: -1 })
    expect(L.m * q[0] + L.c).toBe(q[1])
    expect(lineThrough([2, 1], [2, 4])).toBeNull()
  })
})

describe('transformations', () => {
  const T = { a: -2, b: 0.5, h: 1, k: 3 }
  it('every original point maps onto the transformed curve', () => {
    for (const key of Object.keys(BASES) as BaseKey[]) {
      const { f } = BASES[key]
      const g = transform(f, T)
      for (const x0 of [0.25, 1, 2, 3.5]) {
        const [x1, y1] = mapPoint([x0, f(x0)], T)
        expect(g(x1)).toBeCloseTo(y1, 10)
      }
    }
  })
  it('vertex of (x − 3)² + 1 is (3, 1); x − h moves right for positive h', () => {
    const g = transform(BASES.sq.f, { a: 1, b: 1, h: 3, k: 1 })
    expect(g(3)).toBe(1)
    expect(mapPoint([0, 0], { a: 1, b: 1, h: 3, k: 1 })).toEqual([3, 1])
    expect(mapPoint([2, 4], { a: 1, b: 2, h: 0, k: 0 })).toEqual([1, 4]) // b = 2 squeezes toward the axis
  })
  it('stages run from identity to the full transform', () => {
    expect(staged(0, T)).toEqual({ a: 1, b: 1, h: 0, k: 0 })
    expect(staged(4, T)).toEqual(T)
    expect(staged(2, T)).toEqual({ a: 1, b: 0.5, h: 1, k: 0 })
    expect(staged(1.5, T).h).toBe(0.5)
  })
})
