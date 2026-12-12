import { describe, expect, it } from 'vitest'
import { analogy, neighbours, oneHot, omega, peSim, peSimOffset, posEnc, rowTimes } from './embeddings'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

// Same toy table as the lesson: king, queen, man, woman, prince, princess, apple, banana, cherry.
const E = [
  [1.0, 3.0],
  [2.6, 2.4],
  [0.8, 1.0],
  [2.4, 0.4],
  [0.6, 2.2],
  [2.2, 1.6],
  [-2.5, 0.8],
  [-2.8, -0.4],
  [-2.0, 1.6],
]

describe('embedding lookup', () => {
  it('one-hot times E is the row lookup', () => {
    expect(oneHot(2, 4)).toEqual([0, 0, 1, 0])
    expect(rowTimes(oneHot(3, E.length), E)).toEqual(E[3])
    expect(rowTimes([0, 1, 0], [[1, 2], [3, 4], [5, 6]])).toEqual([3, 4])
  })
})

describe('cosine neighbours and analogies', () => {
  it('fruit neighbours fruit; scaling a vector does not change its neighbours', () => {
    const r = neighbours(E, E[6], [6])
    expect([r[0].i, r[1].i].sort()).toEqual([7, 8])
    const r2 = neighbours(E, E[6].map((x) => 5 * x), [6])
    expect(r2.map((x) => x.i)).toEqual(r.map((x) => x.i))
  })
  it('king − man + woman = queen (hand-worked target (2.6, 2.4))', () => {
    const a = analogy(E, 2, 0, 3)
    close(a.t[0], 2.6)
    close(a.t[1], 2.4)
    expect(a.best).toBe(1)
    close(a.cos, 1)
  })
  it('the input words are excluded', () => {
    const a = analogy(E, 2, 0, 3)
    expect(a.ranked.some((r) => [0, 2, 3].includes(r.i))).toBe(false)
  })
})

describe('sinusoidal positional encoding', () => {
  it('hand-worked d = 4: ω = (1, 0.01)', () => {
    close(omega(0, 4), 1)
    close(omega(1, 4), 0.01)
    const pe = posEnc(1, 4)
    close(pe[0], Math.sin(1))
    close(pe[1], Math.cos(1))
    close(pe[2], Math.sin(0.01))
    close(pe[3], Math.cos(0.01))
  })
  it('PE(p)·PE(q) depends only on p − q', () => {
    for (const d of [4, 16, 64]) {
      close(peSim(3, 8, d), peSimOffset(-5, d), 1e-9)
      close(peSim(20, 25, d), peSim(3, 8, d), 1e-9)
      close(peSim(7, 7, d), 1, 1e-12)
    }
    // d = 2: PE(pos) = (sin pos, cos pos), so PE(3)·PE(5) = cos 2.
    close(peSim(3, 5, 2), Math.cos(2))
  })
  it('nearby positions are more similar than far ones (on average)', () => {
    expect(peSimOffset(1, 64)).toBeGreaterThan(peSimOffset(10, 64))
    expect(peSimOffset(10, 64)).toBeGreaterThan(peSimOffset(60, 64))
  })
})
