// Span, basis coordinates, rank and null space, for the plane (and rank for any matrix).
import { project, type Mat, type Vec } from './linalg'

/** Tolerance scaled to the size of the numbers involved, so "zero" means zero relative to the data. */
const tiny = (scale: number, tol = 1e-9) => tol * Math.max(1, scale)

/** Rank by Gaussian elimination with partial pivoting: the number of pivots found. */
export function rank(A: Mat, tol = 1e-9): number {
  const M = A.map((r) => [...r])
  const rows = M.length
  const cols = M[0]?.length ?? 0
  const eps = tiny(Math.max(0, ...A.flat().map(Math.abs)), tol)
  let r = 0
  for (let c = 0; c < cols && r < rows; c++) {
    let p = r
    for (let i = r + 1; i < rows; i++) if (Math.abs(M[i][c]) > Math.abs(M[p][c])) p = i
    if (Math.abs(M[p][c]) <= eps) continue
    ;[M[r], M[p]] = [M[p], M[r]]
    for (let i = r + 1; i < rows; i++) {
      const f = M[i][c] / M[r][c]
      for (let k = c; k < cols; k++) M[i][k] -= f * M[r][k]
    }
    r++
  }
  return r
}

/** What two vectors in the plane can reach: the whole plane, a line, or only the origin. */
export function spanKind(v1: Vec, v2: Vec): 'plane' | 'line' | 'point' {
  const k = rank([[v1[0], v2[0]], [v1[1], v2[1]]])
  return k === 2 ? 'plane' : k === 1 ? 'line' : 'point'
}

/** Coordinates (c₁, c₂) with c₁b₁ + c₂b₂ = p. Null when b₁, b₂ do not form a basis. */
export function coords(b1: Vec, b2: Vec, p: Vec): Vec | null {
  const d = b1[0] * b2[1] - b2[0] * b1[1]
  if (Math.abs(d) <= tiny(Math.max(...[...b1, ...b2].map(Math.abs)) ** 2)) return null
  // Cramer's rule for the 2×2 system [b₁ b₂] c = p.
  return [(p[0] * b2[1] - b2[0] * p[1]) / d, (b1[0] * p[1] - p[0] * b1[1]) / d]
}

/** The point of span{v₁, v₂} closest to p (p itself when the span is the plane). */
export function closestInSpan(v1: Vec, v2: Vec, p: Vec): Vec {
  const kind = spanKind(v1, v2)
  if (kind === 'plane') return [...p]
  if (kind === 'point') return [0, 0]
  const dir = Math.hypot(...v1) >= Math.hypot(...v2) ? v1 : v2
  return project(p, dir)
}

/** Unit direction of the null space of a rank-1 2×2 matrix. Null when the null space is {0} (rank 2) or the whole plane (rank 0). */
export function nullDir(A: Mat): Vec | null {
  if (rank(A) !== 1) return null
  const r = Math.hypot(...A[0]) >= Math.hypot(...A[1]) ? A[0] : A[1]
  const n = Math.hypot(r[0], r[1])
  return [-r[1] / n, r[0] / n]
}

/** Unit direction of the column space of a rank-1 2×2 matrix (the line every output lands on). */
export function colDir(A: Mat): Vec | null {
  if (rank(A) !== 1) return null
  const c = Math.hypot(A[0][0], A[1][0]) >= Math.hypot(A[0][1], A[1][1]) ? [A[0][0], A[1][0]] : [A[0][1], A[1][1]]
  const n = Math.hypot(c[0], c[1])
  return [c[0] / n, c[1] / n]
}

/** (1 − t)P + tQ. */
export const blend = (P: Mat, Q: Mat, t: number): Mat => P.map((r, i) => r.map((v, j) => v + (Q[i][j] - v) * t))
