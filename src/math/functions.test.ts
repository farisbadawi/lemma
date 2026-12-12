import { describe, expect, it } from 'vitest'
import { PIECES, RULES, apply, compose, holds, plan, sides, solution, solveIneq, type Eq, type Rel } from './functions'

describe('function rules', () => {
  it('evaluate by substitution', () => {
    expect(RULES.lin(3)).toBe(7)
    expect(RULES.sq(-2)).toBe(RULES.sq(2))
    expect(RULES.relu(-1.5)).toBe(0)
    expect(RULES.recip(0)).toBeNaN()
  })
  it('composition depends on order', () => {
    const fg = compose(PIECES.sq, PIECES.add1)
    const gf = compose(PIECES.add1, PIECES.sq)
    expect(fg(2)).toBe(9)
    expect(gf(2)).toBe(5)
    expect(compose(PIECES.add1, PIECES.sub3)(5)).toBe(compose(PIECES.sub3, PIECES.add1)(5))
  })
})

describe('balance moves', () => {
  const eqs: Eq[] = [
    { a: 3, b: 4, c: 1, d: 10 },
    { a: 2, b: 7, c: 0, d: 15 },
    { a: 1, b: 9, c: 4, d: 0 },
    { a: -2, b: 5, c: 3, d: -10 },
  ]
  it('every move keeps the solution, and the plan ends at x = solution', () => {
    for (const e of eqs) {
      const x = solution(e)
      let q = e
      for (const m of plan(e)) {
        q = apply(q, m)
        expect(solution(q)).toBeCloseTo(x, 12)
        const [l, r] = sides(q, x)
        expect(l).toBeCloseTo(r, 12)
      }
      const [coefL, coefR] = [q.a, q.c]
      expect(coefL * coefR).toBe(0)
      expect(Math.abs(coefL + coefR)).toBeCloseTo(1, 12)
      expect(q.a ? q.d : q.b).toBeCloseTo(x, 12)
    }
    expect(solution(eqs[0])).toBe(3)
    expect(plan(eqs[0]).map((m) => m.kind)).toEqual(['subx', 'subc', 'div'])
    expect(plan(eqs[2]).map((m) => m.kind)).toEqual(['subx', 'div'])
  })
  it('a = c has no unique solution', () => {
    expect(solution({ a: 2, b: 1, c: 2, d: 3 })).toBeNaN()
    expect(plan({ a: 2, b: 1, c: 2, d: 3 })).toEqual([])
  })
})

describe('inequalities', () => {
  it('the solved form agrees with the original at every test point', () => {
    const rels: Rel[] = ['<', '<=', '>', '>=']
    for (const a of [-3, -0.5, 0.5, 2])
      for (const rel of rels) {
        const s = solveIneq(a, 1, 5, rel)
        if (s.kind !== 'bound') throw new Error('expected a bound')
        for (let x = -10; x <= 10; x += 0.25) expect(holds(x, s.x, s.rel)).toBe(holds(a * x + 1, 5, rel))
      }
  })
  it('dividing by a negative flips; a = 0 is all or nothing', () => {
    expect(solveIneq(-3, 0, 6, '>')).toEqual({ kind: 'bound', x: -2, rel: '<', flipped: true })
    expect(solveIneq(0, 1, 5, '<').kind).toBe('all')
    expect(solveIneq(0, 7, 5, '<').kind).toBe('none')
  })
})
