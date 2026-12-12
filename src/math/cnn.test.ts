import { describe, expect, it } from 'vitest'
import { conv2d, convParams, cornerDemo, denseParams, dependencies, layerSizes, maxPool, pathCounts, receptiveField, type ConvLayer } from './cnn'

const V = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
const H = [[-1, -1, -1], [0, 0, 0], [1, 1, 1]]
const square = (n = 12, a = 3, b = 8) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i >= a && i <= b && j >= a && j <= b ? 1 : 0)))

describe('receptive fields', () => {
  it('three 3×3 stride-1 layers see 7 pixels; sizes shrink by 2 each', () => {
    const L: ConvLayer[] = [{ k: 3, s: 1, d: 1 }, { k: 3, s: 1, d: 1 }, { k: 3, s: 1, d: 1 }]
    expect(receptiveField(L).r).toEqual([1, 3, 5, 7])
    expect(layerSizes(40, L)).toEqual([40, 38, 36, 34])
  })
  it('worked example: (3,1,1), (3,2,1), (3,1,2) gives r = 13 and sizes 40, 38, 18, 14', () => {
    const L: ConvLayer[] = [{ k: 3, s: 1, d: 1 }, { k: 3, s: 2, d: 1 }, { k: 3, s: 1, d: 2 }]
    expect(receptiveField(L)).toEqual({ r: [1, 3, 5, 13], J: [1, 1, 2, 2] })
    expect(layerSizes(40, L)).toEqual([40, 38, 18, 14])
  })
  it('strided and dilated stacks reach the same field, but dilation keeps resolution', () => {
    const strided: ConvLayer[] = [1, 2, 3].map(() => ({ k: 3, s: 2, d: 1 }))
    const dilated: ConvLayer[] = [1, 2, 4].map((d) => ({ k: 3, s: 1, d }))
    expect(receptiveField(strided).r[3]).toBe(15)
    expect(receptiveField(dilated).r[3]).toBe(15)
    expect(layerSizes(40, strided)[3]).toBe(4)
    expect(layerSizes(40, dilated)[3]).toBe(26)
  })
  it('the formula equals the brute-force span of the dependency set, for every setting', () => {
    for (const k1 of [1, 2, 3, 5]) for (const s1 of [1, 2, 3]) for (const d1 of [1, 2, 3])
      for (const k2 of [1, 3, 4]) for (const s2 of [1, 2]) for (const d2 of [1, 2, 4]) {
        const L: ConvLayer[] = [{ k: k1, s: s1, d: d1 }, { k: k2, s: s2, d: d2 }, { k: 3, s: 1, d: 2 }]
        const sets = dependencies(L, 3, 1)
        const span = sets[0][sets[0].length - 1] - sets[0][0] + 1
        expect(span).toBe(receptiveField(L).r[3])
        expect(sets[0][0]).toBe(receptiveField(L).J[3]) // cell j starts at input pixel j·J
      }
  })
  it('dilation without a dense layer below leaves holes', () => {
    const sets = dependencies([{ k: 3, s: 1, d: 2 }], 1, 0)
    expect(sets[0]).toEqual([0, 2, 4])
  })
  it('kernels too large for the image give empty layers', () => {
    expect(layerSizes(10, [{ k: 5, s: 1, d: 3 }])).toEqual([10, 0])
  })
})

describe('parameters', () => {
  it('3×3 conv, 3 → 64 channels: 1,792 parameters, whatever the image size', () => {
    expect(convParams(3, 3, 64)).toBe(1792)
    expect(denseParams(2, 1, 1)).toBe(4 * 4 + 4)
    expect(denseParams(224, 3, 64)).toBe(224 * 224 * 3 * 224 * 224 * 64 + 224 * 224 * 64)
  })
})

describe('edge then corner detector', () => {
  it('conv2d and maxPool by hand', () => {
    expect(conv2d([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 0], [0, -1]])).toEqual([[-4, -4], [-4, -4]])
    expect(maxPool([[1, 2, 3, 0], [4, 5, 6, 0], [7, 8, 9, 1], [0, 0, 0, 0]])).toEqual([[9, 9], [9, 9]])
  })
  it('vertical edges give full strength along the sides of a square and nothing inside', () => {
    const d = cornerDemo(square(), V, H)
    expect(d.e1[5][1]).toBe(1) // map (5,1) is centred on image pixel (6,2): left side of the square
    expect(d.e1[5][5]).toBe(0) // centred on (6,6): inside
    expect(d.e2[5][5]).toBe(0)
  })
  it('the corner unit fires at the four corners and stays silent along the edges', () => {
    const { c } = cornerDemo(square(), V, H)
    // c[i][j] is centred on image pixel (i+2, j+2)
    expect(c[1][1]).toBeGreaterThan(0.9) // (3,3) top-left corner
    expect(c[1][6]).toBeGreaterThan(0.9) // (3,8)
    expect(c[6][1]).toBeGreaterThan(0.9) // (8,3)
    expect(c[6][6]).toBeGreaterThan(0.9) // (8,8)
    expect(c[4][1]).toBe(0) // (6,3) middle of the left edge
    expect(c[1][4]).toBe(0) // (3,6) middle of the top edge
    expect(c[4][4]).toBe(0) // centre
  })
})

describe('path counts', () => {
  it('three 3×3 layers: 1, 3, 6, 7, 6, 3, 1 paths (27 in total = 3³)', () => {
    const L: ConvLayer[] = [1, 2, 3].map(() => ({ k: 3, s: 1, d: 1 }))
    expect(pathCounts(L, 3, 0, 9)).toEqual([1, 3, 6, 7, 6, 3, 1, 0, 0])
  })
})
