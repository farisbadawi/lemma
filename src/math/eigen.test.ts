import { describe, expect, it } from 'vitest'
import { dot, eigSym2, matvec, norm } from './linalg'
import { canon, definiteness, eig2, lineAngle, powerIteration, probe, quadForm, rayleigh, symFromEig } from './eigen'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const isEigen = (A: number[][], l: number, v: number[]) => {
  const Av = matvec(A, v)
  close(Av[0], l * v[0], 1e-9)
  close(Av[1], l * v[1], 1e-9)
}

describe('eig2 (any real 2×2)', () => {
  it('symmetric [[2,1],[1,2]] → 3 and 1 with perpendicular eigenvectors', () => {
    const e = eig2([[2, 1], [1, 2]])
    expect(e.real).toBe(true)
    close(e.values[0], 3)
    close(e.values[1], 1)
    close(e.vectors[0][0], Math.SQRT1_2)
    close(e.vectors[0][1], Math.SQRT1_2)
    close(dot(e.vectors[0], e.vectors[1]), 0)
    e.values.forEach((l, i) => isEigen([[2, 1], [1, 2]], l, e.vectors[i]))
  })
  it('non-symmetric matrices have eigenvectors that need not be perpendicular', () => {
    const A = [[1.5, 1], [0.25, 1]]
    const e = eig2(A)
    e.values.forEach((l, i) => isEigen(A, l, e.vectors[i]))
    expect(Math.abs(dot(e.vectors[0], e.vectors[1]))).toBeGreaterThan(0.1)
    const T = [[2, 1], [0, 3]]
    const t = eig2(T)
    close(t.values[0], 3)
    close(t.values[1], 2)
    t.values.forEach((l, i) => isEigen(T, l, t.vectors[i]))
  })
  it('a negative eigenvalue flips its eigenvector', () => {
    const e = eig2([[1, 2], [2, 1]])
    close(e.values[1], -1)
    isEigen([[1, 2], [2, 1]], -1, e.vectors[1])
  })
  it('rotations have complex eigenvalues; shears are defective; λI accepts every vector', () => {
    const r = eig2([[0, -1], [1, 0]])
    expect(r.real).toBe(false)
    close(r.im, 1)
    close(r.values[0], 0)
    expect(eig2([[1, 1], [0, 1]]).defective).toBe(true)
    expect(eig2([[2, 0], [0, 2]]).vectors).toEqual([[1, 0], [0, 1]])
  })
  it('agrees with the closed-form symmetric solver', () => {
    const A = [[1.3, -0.7], [-0.7, 0.4]]
    const a = eig2(A)
    const b = eigSym2(A)
    close(a.values[0], b.values[0])
    close(a.values[1], b.values[1])
    close(lineAngle(a.vectors[0], b.vectors[0]), 0, 1e-6)
  })
  it('canon puts directions in the upper half-plane', () => {
    expect(canon([1, -1])).toEqual([-1, 1])
    expect(canon([-1, 0])).toEqual([1, -0])
  })
})

describe('probe: sideways push vanishes exactly on eigen-directions', () => {
  it('side = 0 and along = λ at 45° for [[2,1],[1,2]]', () => {
    const p = probe([[2, 1], [1, 2]], Math.PI / 4)
    close(p.side, 0)
    close(p.along, 3)
    const q = probe([[2, 1], [1, 2]], 0)
    close(q.side, 1)
    close(q.along, 2)
  })
})

describe('power iteration', () => {
  it('converges to the top eigenvector; error shrinks by |λ2/λ1| per step', () => {
    const A = [[2, 1], [1, 2]]
    const xs = powerIteration(A, [1, 0], 30)
    const last = xs[30]
    close(lineAngle(last, [1, 1]), 0, 1e-6)
    close(rayleigh(A, last), 3, 1e-9)
    // tan of the angle to v1 shrinks by exactly λ2/λ1 = 1/3 each step
    const tanErr = (x: number[]) => Math.abs(dot(x, [-Math.SQRT1_2, Math.SQRT1_2])) / Math.abs(dot(x, [Math.SQRT1_2, Math.SQRT1_2]))
    close(tanErr(xs[5]) / tanErr(xs[4]), 1 / 3, 1e-9)
    xs.forEach((x) => close(norm(x), 1))
  })
  it('does not settle when |λ1| = |λ2| with opposite signs', () => {
    const A = symFromEig(2, -2, 30)
    const xs = powerIteration(A, [1, 0], 20)
    expect(lineAngle(xs[19], xs[20])).toBeGreaterThan(1)
  })
})

describe('quadratic forms and definiteness', () => {
  it('xᵀAx equals λ1 y1² + λ2 y2² in the eigenbasis', () => {
    const A = symFromEig(3, -1, 25)
    const e = eigSym2(A)
    close(e.values[0], 3)
    close(e.values[1], -1)
    const x = [0.7, -1.2]
    const y = e.vectors.map((v) => dot(v, x))
    close(quadForm(A, x), e.values[0] * y[0] ** 2 + e.values[1] * y[1] ** 2)
    close(quadForm([[2, 1], [1, 2]], [1, -2]), 6)
  })
  it('classifies by eigenvalue signs', () => {
    expect(definiteness(3, 1)).toBe('positive definite')
    expect(definiteness(3, 0)).toBe('positive semidefinite')
    expect(definiteness(3, -1)).toBe('indefinite')
    expect(definiteness(-1, -2)).toBe('negative definite')
    expect(definiteness(0, -2)).toBe('negative semidefinite')
    expect(definiteness(0, 0)).toBe('zero')
  })
})

describe('the opening question of the eigenvector lesson', () => {
  it('meets four angles in a full turn, which are two lines', () => {
    const A = [[2, 1], [1, 2]]
    const hits = Array.from({ length: 360 }, (_, d) => d).filter((d) => Math.abs(probe(A, (d * Math.PI) / 180).side) < 1e-9)
    expect(hits).toEqual([45, 135, 225, 315])
    expect(new Set(hits.map((d) => d % 180)).size).toBe(2)
  })
})
