import { describe, expect, it } from 'vitest'
import { investigate } from './depth'
import { challenge } from './practice'
const lessons = Object.keys(import.meta.glob('../lessons/*.meta.ts')).map((f) => f.split('/').pop()!.split('.')[0])
describe('independent practice', () => {
  it('has finite answers for all variants and varying targets for both deeper problems', () => {
    for (const id of lessons) {
      const answers = [new Set<number>(), new Set<number>()]
      for (let seed = 0; seed < 56; seed++) {
        const [, first, second] = investigate(id, seed)
        const values = [first[1], second[1], challenge(id, seed)[1]]
        if (!values.every(Number.isFinite)) throw Error(id + ' seed ' + seed)
        answers.forEach((s, i) => s.add(values[i]))
      }
      for (const s of answers) expect(s.size, id).toBeGreaterThan(1)
    }
  })
  it('checks a projection and its residual using an orthogonal decomposition', () => {
    const [, first, last] = investigate('vectors', 0)
    expect(first[1]).toBe(2)
    expect(last[1]).toBe((2 - 3) ** 2 + (4 - 3) ** 2)
  })
  it('agrees with a numerical gradient for the logistic loss', () => {
    const [, , last] = investigate('logistic-regression', 0)
    const loss = (w: number) => Math.log1p(Math.exp(-2 * w))
    const w = Math.log(0.2 / 0.8) / 2,
      h = 1e-5
    expect(last[1]).toBeCloseTo((loss(w + h) - loss(w - h)) / (2 * h), 7)
  })
})
