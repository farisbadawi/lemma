// Singular value decomposition for small dense matrices, computed from the eigen-decomposition of AᵀA
// (cyclic Jacobi rotations). Fine for teaching-sized matrices; production libraries avoid forming AᵀA.
import { dot, matmul, matvec, norm, transpose, type Mat, type Vec } from './linalg'
import { mulberry32 } from './prob'

const identity = (n: number): Mat => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))

/**
 * Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations: each rotation zeroes one
 * off-diagonal pair; sweeps repeat until the off-diagonal mass is negligible.
 * Returns eigenvalues in descending order with matching unit eigenvectors.
 */
export function jacobiEig(S: Mat, maxSweeps = 60): { values: number[]; vectors: Vec[] } {
  const n = S.length
  const A = S.map((r) => [...r])
  const V = identity(n)
  const scale = Math.max(1e-300, A.reduce((s, r) => s + r.reduce((t, x) => t + x * x, 0), 0))
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] ** 2
    if (off <= 1e-30 * scale) break
    for (let p = 0; p < n - 1; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q]
        if (Math.abs(apq) < 1e-300) continue
        const theta = (A[q][q] - A[p][p]) / (2 * apq)
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
        const c = 1 / Math.sqrt(t * t + 1)
        const s = t * c
        for (let k = 0; k < n; k++) {
          const akp = A[k][p]
          const akq = A[k][q]
          A[k][p] = c * akp - s * akq
          A[k][q] = s * akp + c * akq
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k]
          const aqk = A[q][k]
          A[p][k] = c * apk - s * aqk
          A[q][k] = s * apk + c * aqk
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p]
          const vkq = V[k][q]
          V[k][p] = c * vkp - s * vkq
          V[k][q] = s * vkp + c * vkq
        }
      }
  }
  const order = A.map((r, i) => [r[i], i]).sort((a, b) => b[0] - a[0])
  return { values: order.map(([l]) => l), vectors: order.map(([, i]) => V.map((r) => r[i])) }
}

export type SVD = { U: Vec[]; S: number[]; V: Vec[] } // U and V hold the singular vectors as a list (columns of the matrices U and V)

/** Thin SVD of an m×n matrix: A = Σᵢ σᵢ uᵢ vᵢᵀ with σ₁ ≥ σ₂ ≥ … ≥ 0 and r = min(m, n) terms. */
export function svd(A: Mat): SVD {
  const m = A.length
  const n = A[0].length
  const r = Math.min(m, n)
  const { values, vectors } = jacobiEig(matmul(transpose(A), A))
  const S = values.slice(0, r).map((l) => Math.sqrt(Math.max(0, l)))
  const V = vectors.slice(0, r)
  const tol = 1e-10 * Math.max(S[0] ?? 0, 1e-300)
  const U: (Vec | null)[] = V.map((v, i) => (S[i] > tol ? matvec(A, v).map((x) => x / S[i]) : null))
  // Complete any missing left singular vectors (zero σ) with an orthonormal direction.
  for (let i = 0; i < r; i++) {
    if (U[i]) continue
    let best: Vec = []
    let bn = -1
    for (let j = 0; j < m; j++) {
      let e: Vec = Array.from({ length: m }, (_, k) => (k === j ? 1 : 0))
      for (const u of U) if (u) e = e.map((x, k) => x - dot(e, u) * u[k])
      const en = norm(e)
      if (en > bn) [best, bn] = [e.map((x) => x / en), en]
    }
    U[i] = best
  }
  return { U: U as Vec[], S, V }
}

/** Best rank-k approximation Σ_{i<k} σᵢ uᵢ vᵢᵀ (Eckart–Young). */
export function lowRank(d: SVD, k: number, m: number, n: number): Mat {
  const out: Mat = Array.from({ length: m }, () => new Array(n).fill(0))
  for (let i = 0; i < Math.min(k, d.S.length); i++) {
    const u = d.U[i]
    const v = d.V[i]
    const s = d.S[i]
    for (let a = 0; a < m; a++) for (let b = 0; b < n; b++) out[a][b] += s * u[a] * v[b]
  }
  return out
}

export const frob = (A: Mat) => Math.sqrt(A.reduce((s, r) => s + r.reduce((t, x) => t + x * x, 0), 0))
export const diffFrob = (A: Mat, B: Mat) => Math.sqrt(A.reduce((s, r, i) => s + r.reduce((t, x, j) => t + (x - B[i][j]) ** 2, 0), 0))

const R = (a: number): Mat => [[Math.cos(a), -Math.sin(a)], [Math.sin(a), Math.cos(a)]]

/**
 * 2×2 SVD with both U and V proper rotations, for animation. When det A < 0 the mirror is put into
 * the second stretch: s2 = −σ₂. Angles are in radians; V's first column is chosen in the right half-plane.
 */
export function svd2Rot(A: Mat) {
  const d = svd(A)
  let v1 = d.V[0]
  let u1 = d.U[0]
  if (v1[0] < -1e-12 || (Math.abs(v1[0]) <= 1e-12 && v1[1] < 0)) {
    v1 = v1.map((x) => -x)
    u1 = u1.map((x) => -x)
  }
  const v2 = [-v1[1], v1[0]]
  const u2 = [-u1[1], u1[0]]
  const s2 = dot(matvec(A, v2), u2)
  return { s1: d.S[0], s2, sigma: [d.S[0], Math.abs(s2)], phiV: Math.atan2(v1[1], v1[0]), phiU: Math.atan2(u1[1], u1[0]), u: [u1, u2], v: [v1, v2] }
}
export type Svd2 = ReturnType<typeof svd2Rot>

/** The partial map at stage t ∈ [0, 3]: 0→1 plays Vᵀ (rotate), 1→2 plays Σ (stretch), 2→3 plays U (rotate). At t = 3 it equals A. */
export function svdStage(P: Svd2, t: number): Mat {
  const c = (x: number) => Math.max(0, Math.min(1, x))
  const tv = c(t)
  const ts = c(t - 1)
  const tu = c(t - 2)
  const Sg: Mat = [[1 + (P.s1 - 1) * ts, 0], [0, 1 + (P.s2 - 1) * ts]]
  return matmul(R(P.phiU * tu), matmul(Sg, R(-P.phiV * tv)))
}

/* ---------- 24×24 test images (values in [0, 1]) ---------- */
export const IMG = 24
export type Pattern = 'Plaid' | 'Smiley' | 'Noise' | 'Blank'

export function pattern(kind: Pattern, seed = 5): Mat {
  const N = IMG
  const c = (N - 1) / 2
  const rnd = mulberry32(seed)
  return Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (_, j) => {
      if (kind === 'Blank') return 0
      if (kind === 'Noise') return +rnd().toFixed(2)
      if (kind === 'Plaid') {
        // Exactly rank 2: two separable layers added together.
        const g1 = i >= 3 && i < 9 ? 1 : i >= 15 && i < 21 ? 0.7 : 0.1
        const h1 = j >= 5 && j < 10 ? 1 : 0.2
        const g2 = i % 6 < 2 ? 1 : 0
        const h2 = j >= 14 && j < 20 ? 1 : j % 8 < 2 ? 0.5 : 0
        return +(0.6 * g1 * h1 + 0.4 * g2 * h2).toFixed(3)
      }
      const r = Math.hypot(i - c, j - c)
      const eye = Math.hypot(i - 8, j - 8) < 1.8 || Math.hypot(i - 8, j - 15) < 1.8
      const smile = r > 5.2 && r < 6.8 && i > c + 1.5
      if (r > 9 && r < 10.8) return 0.9
      if (eye || smile) return 1
      return r <= 9 ? 0.22 : 0
    }),
  )
}
