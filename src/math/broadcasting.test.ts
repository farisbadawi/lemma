import { describe, expect, it } from 'vitest'
import { broadcastOp, broadcastShape, fmtShape, mseTrap, parseShape, size, sourceIndex } from './broadcasting'

const shapeOf = (a: number[], b: number[]) => {
  const r = broadcastShape(a, b)
  return r.ok ? r.shape : null
}

describe('broadcastShape', () => {
  it('textbook cases', () => {
    expect(shapeOf([3, 1], [1, 4])).toEqual([3, 4])
    expect(shapeOf([5, 4], [4])).toEqual([5, 4])
    expect(shapeOf([32, 128], [128])).toEqual([32, 128])
    expect(shapeOf([8, 1, 6, 1], [7, 1, 5])).toEqual([8, 7, 6, 5]) // the NumPy documentation example
    expect(shapeOf([], [3])).toEqual([3])
    expect(shapeOf([], [])).toEqual([])
    expect(shapeOf([2, 1, 4], [2, 1, 4])).toEqual([2, 1, 4])
  })
  it('the (N,) vs (N,1) trap gives (N, N)', () => {
    expect(shapeOf([6, 1], [6])).toEqual([6, 6])
    expect(shapeOf([6], [6, 1])).toEqual([6, 6])
  })
  it('is symmetric', () => {
    for (const [a, b] of [[[3, 1], [1, 4]], [[8, 1, 6, 1], [7, 1, 5]], [[5, 4], [4]]]) expect(shapeOf(a, b)).toEqual(shapeOf(b, a))
  })
  it('errors name the first bad axis', () => {
    const r = broadcastShape([5, 4], [5])
    expect(r.ok).toBe(false)
    if (!r.ok) {
      expect(r.axis).toBe(-1)
      expect(r.error).toBe('RuntimeError: The size of tensor a (4) must match the size of tensor b (5) at non-singleton dimension 1')
    }
    expect(shapeOf([2, 3], [3, 2])).toBeNull()
    expect(shapeOf([3], [3, 4])).toBeNull()
  })
  it('records what happened on each axis', () => {
    const r = broadcastShape([3, 1], [4])
    expect(r.axes.map((x) => x.kind)).toEqual(['stretchB', 'stretchA'])
    expect(r.axes[0].b).toBeNull()
  })
})

describe('values', () => {
  it('(3,1) + (1,4): tens from the column, units from the row', () => {
    const r = broadcastOp({ shape: [3, 1], data: [0, 10, 20] }, { shape: [1, 4], data: [1, 2, 3, 4] }, (x, y) => x + y)
    expect(r.shape).toEqual([3, 4])
    expect(r.data).toEqual([1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24])
  })
  it('bias add: (2,3) + (3,)', () => {
    const r = broadcastOp({ shape: [2, 3], data: [1, 2, 3, 4, 5, 6] }, { shape: [3], data: [10, 20, 30] }, (x, y) => x + y)
    expect(r.data).toEqual([11, 22, 33, 14, 25, 36])
  })
  it('source index reads position 0 along size-1 axes', () => {
    expect(sourceIndex([2, 3], [3, 1])).toBe(2)
    expect(sourceIndex([2, 3], [1, 4])).toBe(3)
    expect(sourceIndex([1, 2, 3], [4])).toBe(3)
  })
  it('mse trap: perfect predictions still give 2·Var(y)', () => {
    const y = [1, 3]
    const t = mseTrap(y, y)
    expect(t.right).toBe(0)
    expect(t.wrong).toBe(2) // Var([1, 3]) = 1
    const y2 = [2, 4, 9, 1]
    const m = y2.reduce((a, b) => a + b) / 4
    const v = y2.reduce((a, b) => a + (b - m) ** 2, 0) / 4
    expect(mseTrap(y2, y2).wrong).toBeCloseTo(2 * v)
  })
})

describe('parsing', () => {
  it('accepts common spellings', () => {
    expect(parseShape('(3, 1)')).toEqual([3, 1])
    expect(parseShape('3,1')).toEqual([3, 1])
    expect(parseShape('3 x 4')).toEqual([3, 4])
    expect(parseShape('(4,)')).toEqual([4])
    expect(parseShape('()')).toEqual([])
    expect(parseShape('[2, 3]')).toEqual([2, 3])
    expect(parseShape('(3, 0)')).toBeNull()
    expect(parseShape('(a, 2)')).toBeNull()
    expect(fmtShape([4])).toBe('(4,)')
    expect(fmtShape([3, 4])).toBe('(3, 4)')
    expect(size([8, 7, 6, 5])).toBe(1680)
  })
})
