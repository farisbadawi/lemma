import { describe, expect, it } from 'vitest'
import { G2, H2, accuracy, bestSplit, candidates, gainCurve, grow, leaves, nSplits, predict, prune, split, type CPt } from './trees'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

// Worked example: x₁ < 0 holds 4 blue + 1 red, x₁ ≥ 0 holds 1 blue + 4 red.
const W: CPt[] = [
  { x: -2, y: 1, c: 0 },
  { x: -1.5, y: -1, c: 0 },
  { x: -1, y: 2, c: 0 },
  { x: -0.5, y: -2, c: 0 },
  { x: -1, y: 0, c: 1 },
  { x: 0.5, y: 1, c: 1 },
  { x: 1, y: -1, c: 1 },
  { x: 1.5, y: 2, c: 1 },
  { x: 2, y: -0.5, c: 1 },
  { x: 1, y: 0.5, c: 0 },
]

describe('impurity', () => {
  it('entropy and Gini by hand', () => {
    close(H2(0.5), 1)
    close(H2(0.2), 0.7219280948873623)
    expect(H2(0)).toBe(0)
    close(G2(0.5), 0.5)
    close(G2(0.2), 0.32)
  })
})

describe('splits', () => {
  it('worked example gains: entropy 0.278, Gini 0.18', () => {
    const e = split(W, 0, 0, 'entropy')
    expect([e.l.n0, e.l.n1, e.r.n0, e.r.n1]).toEqual([4, 1, 1, 4])
    close(e.gain, 1 - H2(0.2))
    close(e.gain, 0.2780719051126377)
    close(split(W, 0, 0, 'gini').gain, 0.18)
  })
  it('gain is never negative and an empty side gives zero gain', () => {
    for (const a of [0, 1] as const) for (const { gain } of gainCurve(W, a, 'entropy')) expect(gain).toBeGreaterThanOrEqual(-1e-12)
    close(split(W, 0, -5, 'entropy').gain, 0)
  })
  it('candidates are midpoints between distinct sorted values', () => {
    expect(candidates([{ x: 0, y: 0, c: 0 }, { x: 2, y: 0, c: 1 }, { x: 2, y: 1, c: 1 }], 0)).toEqual([1])
  })
  it('best split finds a perfect separator', () => {
    const P: CPt[] = [
      { x: -1, y: 0, c: 0 },
      { x: -2, y: 1, c: 0 },
      { x: 1, y: 0, c: 1 },
      { x: 2, y: -1, c: 1 },
    ]
    const b = bestSplit(P, 'entropy')!
    expect(b.a).toBe(0)
    close(b.t, 0)
    close(b.gain, 1)
  })
})

describe('greedy growth', () => {
  it('grows until pure, numbers splits breadth first, and fits the training data', () => {
    const t = grow(W, 10, 'entropy')
    expect(accuracy(t, W)).toBe(1)
    expect(t.split!.order).toBe(0)
    const orders = leaves(t).length - 1
    expect(nSplits(t)).toBe(orders)
    expect(leaves(t).every((l) => l.n0 === 0 || l.n1 === 0)).toBe(true)
  })
  it('depth limit and pruning', () => {
    const stump = grow(W, 1, 'entropy')
    expect(nSplits(stump)).toBe(1)
    expect(leaves(stump)).toHaveLength(2)
    const t = grow(W, 10, 'entropy')
    expect(nSplits(prune(t, 1))).toBe(1)
    expect(nSplits(prune(t, 0))).toBe(0)
    expect(predict(prune(t, 0), 0, 0)).toBe(0) // 5 v 5 tie → blue
  })
  it('child boxes tile the parent box', () => {
    const t = grow(W, 3, 'gini')
    const area = leaves(t).reduce((s, l) => s + (l.box[1] - l.box[0]) * (l.box[3] - l.box[2]), 0)
    close(area, 36)
  })
})
