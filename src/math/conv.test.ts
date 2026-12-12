import { describe, expect, it } from 'vitest'
import { KERNELS, conv1d, conv2d, outSize, pool2d, testImage, windowAt } from './conv'

describe('output size ⌊(n + 2p − k)/s⌋ + 1', () => {
  it('hand-worked cases', () => {
    expect(outSize(10, 3, 0, 1)).toBe(8)
    expect(outSize(10, 3, 1, 1)).toBe(10) // "same" padding
    expect(outSize(10, 3, 1, 2)).toBe(5) // ⌊9/2⌋ + 1
    expect(outSize(28, 5, 0, 1)).toBe(24)
    expect(outSize(32, 3, 1, 2)).toBe(16)
    expect(outSize(2, 3, 0, 1)).toBe(0)
  })
  it('matches the shape conv2d actually produces', () => {
    const X = testImage()
    for (const p of [0, 1, 2])
      for (const s of [1, 2, 3]) {
        const Y = conv2d(X, KERNELS['Edge x'], p, s)
        expect(Y.length).toBe(outSize(10, 3, p, s))
        expect(Y[0].length).toBe(outSize(10, 3, p, s))
      }
  })
})

describe('1D convolution', () => {
  it('difference kernel (−1, 0, 1) responds to a step', () => {
    expect(conv1d([0, 0, 1, 1, 1, 0], [-1, 0, 1])).toEqual([1, 1, 0, -1])
  })
  it('padding and stride', () => {
    expect(conv1d([1, 2, 3], [1, 1, 1], 1)).toEqual([3, 6, 5])
    expect(conv1d([1, 2, 3, 4, 5], [1, 1, 1], 0, 2)).toEqual([6, 12])
  })
})

describe('2D convolution', () => {
  const X = testImage()
  it('identity kernel copies the image', () => {
    expect(conv2d(X, KERNELS.Identity, 1, 1)).toEqual(X)
  })
  it('edge x responds on the left and right sides of the square, with opposite signs', () => {
    const Y = conv2d(X, KERNELS['Edge x'], 0, 1)
    // output (i, j) is centred on input (i + 1, j + 1)
    expect(Y[2][0]).toBe(4) // left edge of the square, centred on input (3, 1)
    expect(Y[2][5]).toBe(-4) // right edge, centred on input (3, 6)
    expect(Y[2][2]).toBe(0) // inside the square: flat
  })
  it('window products sum to the output cell (hand-worked)', () => {
    const w = windowAt(X, KERNELS['Edge x'], 0, 1, 2, 0)
    expect(w.cells.map((c) => c.x)).toEqual([0, 0, 1, 0, 0, 1, 0, 0, 1])
    expect(w.sum).toBe(1 + 2 + 1)
    const wp = windowAt(X, KERNELS.Identity, 1, 1, 0, 0)
    expect(wp.cells[0].pad).toBe(true)
  })
})

describe('pooling', () => {
  const A = [
    [1, 3, 0, 0],
    [2, 0, 5, 1],
    [0, 0, 2, 2],
    [4, 0, 2, 2],
  ]
  it('max and average over 2×2 windows', () => {
    const m = pool2d(A, 2, 2, 'max')
    expect(m.Y).toEqual([
      [3, 5],
      [4, 2],
    ])
    expect(m.arg[0][0]).toEqual([0, 1])
    expect(pool2d(A, 2, 2, 'avg').Y).toEqual([
      [1.5, 1.5],
      [1, 2],
    ])
  })
})
