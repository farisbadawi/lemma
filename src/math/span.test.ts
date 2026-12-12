import { describe, expect, it } from 'vitest'
import { matvec, norm } from './linalg'
import { blend, closestInSpan, colDir, coords, nullDir, rank, spanKind } from './span'

describe('rank', () => {
  it('counts independent columns for square and rectangular matrices', () => {
    expect(rank([[1, 0], [0, 1]])).toBe(2)
    expect(rank([[1, 2], [2, 4]])).toBe(1)
    expect(rank([[0, 0], [0, 0]])).toBe(0)
    expect(rank([[1, 2, 3], [2, 4, 6]])).toBe(1)
    expect(rank([[1, 0, 2], [0, 1, 3], [1, 1, 5]])).toBe(2)
    expect(rank([[1, 1, 1], [2, 1, -1], [1, -1, 2]])).toBe(3)
  })
  it('treats rounding noise as zero', () => {
    expect(rank([[0.1 * 3, 0.3], [1, 1]])).toBe(1)
  })
})

describe('span and coordinates', () => {
  it('classifies spans of two vectors', () => {
    expect(spanKind([1, 0], [0, 1])).toBe('plane')
    expect(spanKind([2, 1], [-4, -2])).toBe('line')
    expect(spanKind([0, 0], [0, 0])).toBe('point')
  })
  it('finds coordinates in a new basis (worked example)', () => {
    const c = coords([1, 1], [-1, 1], [3, 1])!
    expect(c[0]).toBeCloseTo(2, 12)
    expect(c[1]).toBeCloseTo(-1, 12)
    expect(coords([1, 2], [2, 4], [1, 1])).toBeNull()
  })
  it('closest reachable point', () => {
    expect(closestInSpan([1, 0], [0, 1], [3, 4])).toEqual([3, 4])
    const q = closestInSpan([1, 1], [2, 2], [2, 0])
    expect(q[0]).toBeCloseTo(1, 12)
    expect(q[1]).toBeCloseTo(1, 12)
  })
})

describe('null space and column space', () => {
  it('the null direction of a rank-1 matrix is sent to zero', () => {
    const A = [[2, 1], [1, 0.5]]
    const n = nullDir(A)!
    expect(norm(matvec(A, n))).toBeLessThan(1e-12)
    expect(Math.abs(n[1] / n[0])).toBeCloseTo(2, 12) // direction (−1, 2)
    const c = colDir(A)!
    expect(Math.abs(c[1] / c[0])).toBeCloseTo(0.5, 12) // outputs lie along (2, 1)
  })
  it('no single null direction for invertible or zero matrices', () => {
    expect(nullDir([[2, -1], [1, 1]])).toBeNull()
    expect(nullDir([[0, 0], [0, 0]])).toBeNull()
  })
  it('blending the second column onto a multiple of the first reaches rank 1 exactly at t = 1', () => {
    const A0 = [[2, -1], [1, 1]]
    const A1 = [[2, 1], [1, 0.5]]
    expect(rank(blend(A0, A1, 0.99))).toBe(2)
    expect(rank(blend(A0, A1, 1))).toBe(1)
  })
})
