// Linear systems: lines through two points, the three outcomes of a 2×2 system, Gauss–Jordan elimination
// recorded one row operation at a time, and the 2×2 inverse.
import type { Mat, Vec } from './linalg'
import { rank } from './span'

const gcd = (a: number, b: number): number => (b === 0 ? Math.abs(a) : gcd(b, a % b))

/** Line ax + by = c through two distinct integer points, in lowest whole numbers with a > 0 (or a = 0, b > 0). */
export function lineThrough(P: Vec, Q: Vec): { a: number; b: number; c: number } {
  let a = Math.round(Q[1] - P[1])
  let b = Math.round(P[0] - Q[0])
  let c = a * Math.round(P[0]) + b * Math.round(P[1])
  const g = gcd(gcd(a, b), c) || 1
  ;[a, b, c] = [a / g, b / g, c / g]
  if (a < 0 || (a === 0 && b < 0)) [a, b, c] = [-a, -b, -c]
  return { a: a || 0, b: b || 0, c: c || 0 }
}

export type Outcome = { kind: 'unique'; x: Vec } | { kind: 'none' } | { kind: 'infinite' }

/** Classify Ax = b for a 2×2 A by comparing the rank of A with the rank of [A | b]. */
export function solve2(A: Mat, b: Vec): Outcome {
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
  const scale = Math.max(1, ...A.flat().map(Math.abs)) ** 2
  if (Math.abs(det) > 1e-12 * scale) return { kind: 'unique', x: [(b[0] * A[1][1] - A[0][1] * b[1]) / det, (A[0][0] * b[1] - b[0] * A[1][0]) / det] }
  return rank(A) === rank(A.map((r, i) => [...r, b[i]])) ? { kind: 'infinite' } : { kind: 'none' }
}

/** Inverse of a 2×2 matrix, (1/det)[[d, −b], [−c, a]]; null when det = 0. */
export function inv2(A: Mat): Mat | null {
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
  if (Math.abs(det) < 1e-12) return null
  return [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
}

export type RowOp = { kind: 'swap'; i: number; j: number } | { kind: 'scale'; i: number; p: number } | { kind: 'add'; i: number; j: number; f: number }
export type ElimStep = { op: RowOp; why: 'swap' | 'below' | 'one' | 'above'; col: number; before: Mat; after: Mat }
export type Elim = { steps: ElimStep[]; kind: 'unique' | 'none' | 'infinite'; solution?: Vec; free: number[]; contradiction?: number; final: Mat }

/** Round away floating-point dust so 2.9999999999999996 shows (and compares) as 3. */
const snap = (v: number) => {
  const r = Math.round(v)
  if (Math.abs(v - r) < 1e-9) return r || 0
  return Math.abs(v) < 1e-12 ? 0 : v
}

/**
 * Gauss–Jordan elimination on an augmented matrix [A | b], recorded step by step.
 * Teaching order: forward elimination (first nonzero pivot, swap only when forced), an inconsistency check,
 * then back-substitution from the bottom pivot up (scale the pivot to 1, clear above it).
 */
export function gaussJordan(aug: Mat, tol = 1e-9): Elim {
  let M = aug.map((r) => r.map(snap))
  const rows = M.length
  const n = M[0].length - 1
  const steps: ElimStep[] = []
  const record = (op: RowOp, why: ElimStep['why'], col: number, next: Mat) => {
    steps.push({ op, why, col, before: M, after: next })
    M = next
  }
  const pivots: [number, number][] = []
  let r = 0
  for (let c = 0; c < n && r < rows; c++) {
    let p = r
    while (p < rows && Math.abs(M[p][c]) <= tol) p++
    if (p === rows) continue
    if (p !== r) {
      const next = M.map((row) => [...row])
      ;[next[r], next[p]] = [next[p], next[r]]
      record({ kind: 'swap', i: r, j: p }, 'swap', c, next)
    }
    for (let i = r + 1; i < rows; i++) {
      if (Math.abs(M[i][c]) <= tol) continue
      const f = snap(-M[i][c] / M[r][c])
      record({ kind: 'add', i, j: r, f }, 'below', c, M.map((row, k) => (k === i ? row.map((v, q) => snap(v + f * M[r][q])) : [...row])))
    }
    pivots.push([r, c])
    r++
  }
  for (let i = r; i < rows; i++) {
    if (M[i].slice(0, n).every((v) => Math.abs(v) <= tol) && Math.abs(M[i][n]) > tol) return { steps, kind: 'none', free: [], contradiction: i, final: M }
  }
  for (let k = pivots.length - 1; k >= 0; k--) {
    const [pr, pc] = pivots[k]
    const p = M[pr][pc]
    if (p !== 1) record({ kind: 'scale', i: pr, p }, 'one', pc, M.map((row, q) => (q === pr ? row.map((v) => snap(v / p)) : [...row])))
    for (let i = pr - 1; i >= 0; i--) {
      if (Math.abs(M[i][pc]) <= tol) continue
      const f = snap(-M[i][pc])
      record({ kind: 'add', i, j: pr, f }, 'above', pc, M.map((row, q) => (q === i ? row.map((v, c) => snap(v + f * M[pr][c])) : [...row])))
    }
  }
  const pc = new Set(pivots.map(([, c]) => c))
  const free = Array.from({ length: n }, (_, c) => c).filter((c) => !pc.has(c))
  if (free.length) return { steps, kind: 'infinite', free, final: M }
  return { steps, kind: 'unique', solution: pivots.map(([pr]) => M[pr][n]), free, final: M }
}
