import { describe, expect, it } from 'vitest'
import { dot, matmul, transpose } from './linalg'
import { mulberry32 } from './prob'
import { IMG, diffFrob, frob, jacobiEig, lowRank, pattern, svd, svd2Rot, svdStage } from './svd'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const rand = (m: number, n: number, seed: number) => {
  const r = mulberry32(seed)
  return Array.from({ length: m }, () => Array.from({ length: n }, () => r() * 2 - 1))
}

describe('Jacobi eigen-decomposition', () => {
  it('[[2,1],[1,2]] → 3, 1', () => {
    const { values, vectors } = jacobiEig([[2, 1], [1, 2]])
    close(values[0], 3)
    close(values[1], 1)
    close(Math.abs(vectors[0][0]), Math.SQRT1_2)
  })
  it('reconstructs a random symmetric 6×6 matrix with orthonormal eigenvectors', () => {
    const B = rand(6, 6, 3)
    const S = matmul(transpose(B), B)
    const { values, vectors } = jacobiEig(S)
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) close(dot(vectors[i], vectors[j]), i === j ? 1 : 0, 1e-10)
    const R = S.map((_, a) => S.map((_, b) => values.reduce((s, l, k) => s + l * vectors[k][a] * vectors[k][b], 0)))
    close(diffFrob(R, S), 0, 1e-9)
    for (let k = 1; k < 6; k++) expect(values[k]).toBeLessThanOrEqual(values[k - 1])
  })
})

describe('svd', () => {
  it('hand-worked [[3,0],[4,5]]: σ = √45, √5', () => {
    const d = svd([[3, 0], [4, 5]])
    close(d.S[0], Math.sqrt(45))
    close(d.S[1], Math.sqrt(5))
    close(Math.abs(d.U[0][0]), 1 / Math.sqrt(10))
    close(Math.abs(d.U[0][1]), 3 / Math.sqrt(10))
  })
  it('reconstructs rectangular matrices; U and V are orthonormal', () => {
    for (const [m, n, seed] of [[5, 3, 1], [3, 5, 2], [4, 4, 9]]) {
      const A = rand(m, n, seed)
      const d = svd(A)
      close(diffFrob(lowRank(d, Math.min(m, n), m, n), A), 0, 1e-9)
      for (let i = 0; i < d.S.length; i++)
        for (let j = 0; j < d.S.length; j++) {
          close(dot(d.U[i], d.U[j]), i === j ? 1 : 0, 1e-8)
          close(dot(d.V[i], d.V[j]), i === j ? 1 : 0, 1e-8)
        }
    }
  })
  it('rank-deficient matrices get a zero σ and a completed U', () => {
    const d = svd([[2, 0.5], [1, 0.25]])
    close(d.S[1], 0, 1e-7)
    close(dot(d.U[0], d.U[1]), 0, 1e-9)
    close(Math.hypot(...d.U[1]), 1)
  })
  it('Eckart–Young: ‖A − A_k‖_F² equals the sum of the discarded σ²', () => {
    const A = pattern('Smiley')
    const d = svd(A)
    for (const k of [1, 3, 8]) {
      const err = diffFrob(lowRank(d, k, IMG, IMG), A)
      close(err, Math.sqrt(d.S.slice(k).reduce((s, x) => s + x * x, 0)), 1e-6)
    }
    close(frob(A), Math.sqrt(d.S.reduce((s, x) => s + x * x, 0)), 1e-8)
  })
  it('the plaid pattern is exactly rank 2', () => {
    const d = svd(pattern('Plaid'))
    expect(d.S[1]).toBeGreaterThan(0.5)
    expect(d.S[2]).toBeLessThan(1e-6)
  })
})

describe('2×2 rotate–stretch–rotate', () => {
  it('stage 3 rebuilds A, including mirrors and singular matrices; stage 0 is the identity', () => {
    for (const A of [[[3, 0], [4, 5]], [[1, 1], [0, 1]], [[0, 1], [1, 0]], [[2, 0.5], [1, 0.25]], [[-1, 2], [0.5, -0.3]]]) {
      const P = svd2Rot(A)
      const M = svdStage(P, 3)
      close(diffFrob(M, A), 0, 1e-7)
      close(diffFrob(svdStage(P, 0), [[1, 0], [0, 1]]), 0, 1e-12)
      close(P.s1 * P.s2, A[0][0] * A[1][1] - A[0][1] * A[1][0], 1e-7) // signed product = det A
    }
  })
  it('a mirror gets a negative second stretch', () => {
    expect(svd2Rot([[0, 1], [1, 0]]).s2).toBeLessThan(0)
  })
})
