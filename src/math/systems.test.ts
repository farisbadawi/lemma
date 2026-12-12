import { describe, expect, it } from 'vitest'
import { matmul } from './linalg'
import { gaussJordan, inv2, lineThrough, solve2 } from './systems'

describe('lines and 2×2 systems', () => {
  it('writes the line through two points in lowest whole numbers', () => {
    expect(lineThrough([-3, -1], [3, 2])).toEqual({ a: 1, b: -2, c: -1 })
    expect(lineThrough([-1, 3], [3, -1])).toEqual({ a: 1, b: 1, c: 2 })
    expect(lineThrough([0, 2], [4, 2])).toEqual({ a: 0, b: 1, c: 2 }) // horizontal line y = 2
  })
  it('classifies unique, none and infinitely many', () => {
    const u = solve2([[1, -2], [1, 1]], [-1, 2])
    expect(u.kind).toBe('unique')
    if (u.kind === 'unique') {
      expect(u.x[0]).toBeCloseTo(1, 12)
      expect(u.x[1]).toBeCloseTo(1, 12)
    }
    expect(solve2([[1, -2], [1, -2]], [-1, -5]).kind).toBe('none')
    expect(solve2([[1, -2], [2, -4]], [-1, -2]).kind).toBe('infinite')
  })
  it('inverts a 2×2 matrix (worked example) and refuses a singular one', () => {
    const Ai = inv2([[3, 1], [1, 2]])!
    expect(Ai[0][0]).toBeCloseTo(0.4, 12)
    expect(Ai[0][1]).toBeCloseTo(-0.2, 12)
    const I = matmul(Ai, [[3, 1], [1, 2]])
    expect(I[0][0]).toBeCloseTo(1, 12)
    expect(I[0][1]).toBeCloseTo(0, 12)
    expect(inv2([[2, 1], [1, 0.5]])).toBeNull()
  })
})

describe('Gauss–Jordan elimination', () => {
  it('solves the worked example in eight integer steps', () => {
    const e = gaussJordan([[1, 1, 1, 6], [2, 1, -1, 1], [1, -1, 2, 5]])
    expect(e.kind).toBe('unique')
    expect(e.solution).toEqual([1, 2, 3])
    expect(e.steps.length).toBe(8)
    expect(e.steps[0].op).toEqual({ kind: 'add', i: 1, j: 0, f: -2 })
    expect(e.steps[2].after[2]).toEqual([0, 0, 7, 21])
    expect(e.steps[3].op).toEqual({ kind: 'scale', i: 2, p: 7 })
    expect(e.final).toEqual([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]])
  })
  it('detects a contradiction (no solution)', () => {
    const e = gaussJordan([[1, 1, 1, 6], [2, 1, -1, 1], [3, 2, 0, 5]])
    expect(e.kind).toBe('none')
    expect(e.contradiction).toBe(2)
    expect(e.final[2]).toEqual([0, 0, 0, -2])
  })
  it('finds a free variable (infinitely many solutions)', () => {
    const e = gaussJordan([[1, 1, 1, 6], [2, 1, -1, 1], [3, 2, 0, 7]])
    expect(e.kind).toBe('infinite')
    expect(e.free).toEqual([2])
    expect(e.final[0]).toEqual([1, 0, -2, -5])
    expect(e.final[1]).toEqual([0, 1, 3, 11])
  })
  it('swaps rows when a pivot is zero', () => {
    const e = gaussJordan([[0, 1, 2], [1, 1, 3]])
    expect(e.steps[0].op).toEqual({ kind: 'swap', i: 0, j: 1 })
    expect(e.solution).toEqual([1, 2])
  })
})
