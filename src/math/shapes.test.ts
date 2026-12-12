import { describe, expect, it } from 'vitest'
import { fixStack, flatIndex, linearOnLast, linearParams, matmulError, matmulShape, matmulVals, numel, shapeStr, traceStack } from './shapes'

describe('matrix product shapes', () => {
  it('inner dimensions must match; the outer ones survive', () => {
    expect(matmulShape([32, 784], [784, 128])).toEqual({ ok: true, shape: [32, 128] })
    expect(matmulShape([3, 1], [1, 4])).toEqual({ ok: true, shape: [3, 4] })
    const bad = matmulShape([32, 128], [256, 64])
    expect(bad.ok).toBe(false)
    if (!bad.ok) expect(bad.error).toBe('RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x128 and 256x64)')
  })
  it('numel and printing', () => {
    expect(numel([32, 3, 224, 224])).toBe(4816896)
    expect(numel([])).toBe(1)
    expect(shapeStr([8, 1024, 768])).toBe('(8, 1024, 768)')
    expect(matmulError([2, 3], [4, 5])).toContain('2x3 and 4x5')
  })
  it('values of a small product match a hand computation', () => {
    const A = [[1, 2], [3, 4]]
    const B = [[5, 6], [7, 8]]
    expect(matmulVals((i, k) => A[i][k], (k, j) => B[k][j], 2, 2, 2)).toEqual([[19, 22], [43, 50]])
  })
})

describe('layer stacks', () => {
  const mnist = [
    { fanIn: 784, fanOut: 128, relu: true },
    { fanIn: 128, fanOut: 64, relu: true },
    { fanIn: 64, fanOut: 10, relu: false },
  ]
  it('MNIST MLP: shapes and parameter counts', () => {
    const t = traceStack(32, 784, mnist)
    expect(t.firstError).toBe(-1)
    expect(t.rows.map((r) => r.outShape)).toEqual([[32, 128], [32, 64], [32, 10]])
    expect(t.rows.map((r) => r.params)).toEqual([100480, 8256, 650])
    expect(t.total).toBe(109386)
    expect(linearParams(3, 2, false)).toBe(6)
  })
  it('a mismatch stops the trace and later layers are unreached', () => {
    const broken = [mnist[0], { fanIn: 256, fanOut: 64, relu: true }, mnist[2]]
    const t = traceStack(32, 784, broken)
    expect(t.firstError).toBe(1)
    expect(t.rows[1].error).toContain('32x128 and 256x64')
    expect(t.rows[2].reached).toBe(false)
    expect(traceStack(32, 784, fixStack(784, broken)).firstError).toBe(-1)
  })
})

describe('higher-rank tensors', () => {
  it('flatten order is channel, then row, then column', () => {
    expect(flatIndex(0, 0, 0, 4, 4)).toBe(0)
    expect(flatIndex(0, 1, 0, 4, 4)).toBe(4)
    expect(flatIndex(2, 3, 3, 4, 4)).toBe(47)
  })
  it('a dense layer on (B, T, d) keeps B and T', () => {
    expect(linearOnLast([8, 1024, 768], 768, 3072)).toEqual({ ok: true, shape: [8, 1024, 3072] })
    const bad = linearOnLast([8, 16, 32], 64, 10)
    expect(bad.ok).toBe(false)
    if (!bad.ok) expect(bad.error).toContain('128x32 and 64x10')
  })
})
