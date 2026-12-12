import { describe, expect, it } from 'vitest'
import { matmul, matvec, norm } from './linalg'
import { columnPicture, columns, productTerms, projection, reflection, rotation, sameMat, scaling, shear } from './matrices'

const I = [[1, 0], [0, 1]]

describe('matrix presets', () => {
  it('rotation by 90° sends e1 to e2 and preserves length', () => {
    expect(rotation(90)).toEqual([[0, -1], [1, 0]])
    const v = [3, -2]
    expect(Math.abs(norm(matvec(rotation(37), v)) - norm(v))).toBeLessThan(1e-12)
  })
  it('reflecting twice is the identity; reflecting in the x-axis flips x2', () => {
    expect(reflection(0)).toEqual([[1, 0], [0, -1]])
    expect(sameMat(matmul(reflection(30), reflection(30)), I)).toBe(true)
  })
  it('projection is idempotent and kills the perpendicular direction', () => {
    const P = projection(30)
    expect(sameMat(matmul(P, P), P)).toBe(true)
    const perp = [-Math.sin(Math.PI / 6), Math.cos(Math.PI / 6)]
    expect(norm(matvec(P, perp))).toBeLessThan(1e-12)
    expect(projection(0)).toEqual([[1, 0], [0, 0]])
  })
  it('scaling and shear', () => {
    expect(matvec(scaling(2, 3), [1, 1])).toEqual([2, 3])
    expect(matvec(shear(1), [0, 1])).toEqual([1, 1])
  })
})

describe('column picture and products', () => {
  it('columns are the images of e1 and e2', () => {
    const A = [[2, -1], [1, 1]]
    expect(columns(A)).toEqual([[2, 1], [-1, 1]])
    expect(matvec(A, [1, 0])).toEqual(columns(A)[0])
  })
  it('x1·a1 + x2·a2 equals Ax (worked example: (0, 3))', () => {
    const A = [[2, -1], [1, 1]]
    const c = columnPicture(A, [1, 2])
    expect(c.end).toEqual([0, 3])
    expect(c.end).toEqual(matvec(A, [1, 2]))
    expect(c.mid).toEqual([2, 1])
  })
  it('product entries are row·column sums', () => {
    const A = [[1, 2, 0], [-1, 3, 1]]
    const B = [[2, 1], [0, -1], [4, 2]]
    const C = matmul(A, B)
    expect(C).toEqual([[2, -1], [2, -2]])
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) expect(productTerms(A, B, i, j).reduce((s, t) => s + t, 0)).toBe(C[i][j])
  })
  it('composition order matters: rotate-then-shear differs from shear-then-rotate', () => {
    const R = rotation(90)
    const S = shear(1)
    expect(matmul(S, R)).toEqual([[1, -1], [1, 0]])
    expect(matmul(R, S)).toEqual([[0, -1], [1, 1]])
    expect(sameMat(matmul(S, R), matmul(R, S))).toBe(false)
    // (BA)x = B(Ax)
    const x = [0.7, -1.3]
    const lhs = matvec(matmul(S, R), x)
    const rhs = matvec(S, matvec(R, x))
    expect(Math.abs(lhs[0] - rhs[0]) + Math.abs(lhs[1] - rhs[1])).toBeLessThan(1e-12)
  })
})
