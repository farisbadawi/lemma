import { describe, expect, it } from 'vitest'
import { adjacency, history, hops, meanAdj, propagate, spread, symAdj, toggleEdge, type Edge } from './gnn'

// Default lesson graph: A–B, A–C, B–D, C–D, D–E, D–F, E–G  (A = 0 … G = 6)
const E: Edge[] = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6]]
const n = 7
const oneHot = (i: number) => Array.from({ length: n }, (_, j) => [j === i ? 1 : 0])

describe('normalized adjacency', () => {
  it('rows of the mean adjacency sum to 1; symmetric version is symmetric', () => {
    const A = adjacency(n, E)
    meanAdj(A).forEach((r) => expect(r.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12))
    const S = symAdj(A)
    S.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(S[j][i], 12)))
  })
  it('worked example: one-hot at A, w = 1', () => {
    const Ah = meanAdj(adjacency(n, E))
    const [, h1, h2] = history(Ah, oneHot(0), [[1]], 2)
    expect(h1.map((r) => +r[0].toFixed(4))).toEqual([0.3333, 0.3333, 0.3333, 0, 0, 0, 0])
    expect(h2[0][0]).toBeCloseTo(1 / 3, 10) // A: (1/3 + 1/3 + 1/3) / 3
    expect(h2[1][0]).toBeCloseTo(2 / 9, 10) // B: (A + B + D) / 3 = (1/3 + 1/3 + 0) / 3
    expect(h2[3][0]).toBeCloseTo(2 / 15, 10) // D: (B + C) / 5
  })
  it('propagate is Â H W with optional ReLU', () => {
    const Ah = [[0.5, 0.5], [0.5, 0.5]]
    expect(propagate(Ah, [[1, 0], [0, 1]], [[0, 1], [1, 0]])).toEqual([[0.5, 0.5], [0.5, 0.5]])
    expect(propagate(Ah, [[1], [-3]], [[1]], true)).toEqual([[0], [0]])
  })
})

describe('information spreads one hop per layer', () => {
  it('after k steps exactly the nodes within k hops are non-zero', () => {
    const Ah = meanAdj(adjacency(n, E))
    for (let src = 0; src < n; src++) {
      const d = hops(n, E, src)
      const H = history(Ah, oneHot(src), [[1]], 5)
      H.forEach((Hk, k) => Hk.forEach((r, i) => expect(r[0] > 1e-12).toBe(d[i] <= k)))
    }
  })
  it('hop distances from A', () => {
    expect(hops(n, E, 0)).toEqual([0, 1, 1, 2, 3, 3, 4])
    expect(hops(3, [[0, 1]], 0)).toEqual([0, 1, Infinity])
  })
})

describe('over-smoothing', () => {
  it('many steps make every node equal: (deg_A + 1) / Σ(deg + 1) = 3/21', () => {
    const Ah = meanAdj(adjacency(n, E))
    const H = history(Ah, oneHot(0), [[1]], 300)
    H[300].forEach((r) => expect(r[0]).toBeCloseTo(1 / 7, 8))
    expect(spread(H[0])).toBeCloseTo(Math.sqrt(6 / 7), 12)
    expect(spread(H[300])).toBeLessThan(1e-6)
  })
  it('spread ignores scale', () => {
    expect(spread([[1], [3]])).toBeCloseTo(spread([[2], [6]]), 12)
    expect(spread([[2], [2]])).toBe(0)
  })
  it('toggleEdge adds and removes', () => {
    expect(toggleEdge(E, 1, 0).length).toBe(6)
    expect(toggleEdge(E, 0, 6).length).toBe(8)
  })
})
