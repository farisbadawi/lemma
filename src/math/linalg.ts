// Pure linear algebra on plain arrays. No DOM, no React: everything here is unit tested.
export type Vec = number[]
export type Mat = number[][]

export const dot = (a: Vec, b: Vec) => a.reduce((s, ai, i) => s + ai * b[i], 0)
export const add = (a: Vec, b: Vec) => a.map((ai, i) => ai + b[i])
export const sub = (a: Vec, b: Vec) => a.map((ai, i) => ai - b[i])
export const scale = (a: Vec, k: number) => a.map((ai) => ai * k)
export const norm = (a: Vec, p = 2) =>
  p === Infinity ? Math.max(...a.map(Math.abs)) : Math.pow(a.reduce((s, x) => s + Math.abs(x) ** p, 0), 1 / p)
export const dist = (a: Vec, b: Vec, p = 2) => norm(sub(a, b), p)

/** Cosine of the angle between a and b. Undefined (NaN) when either vector is zero. */
export function cosine(a: Vec, b: Vec) {
  const d = norm(a) * norm(b)
  return d === 0 ? NaN : dot(a, b) / d
}

/** Angle in radians, clamped so rounding never produces acos(1.0000001) = NaN. */
export const angle = (a: Vec, b: Vec) => Math.acos(Math.max(-1, Math.min(1, cosine(a, b))))

/** Vector projection of a onto b: (a·b / b·b) b. */
export function project(a: Vec, b: Vec): Vec {
  const bb = dot(b, b)
  return bb === 0 ? b.map(() => 0) : scale(b, dot(a, b) / bb)
}

export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]))
export const matvec = (A: Mat, x: Vec): Vec => A.map((r) => dot(r, x))
export function matmul(A: Mat, B: Mat): Mat {
  if (A[0].length !== B.length) throw new Error(`shape mismatch: (${A.length}×${A[0].length})(${B.length}×${B[0].length})`)
  const Bt = transpose(B)
  return A.map((r) => Bt.map((c) => dot(r, c)))
}

export const det2 = (A: Mat) => A[0][0] * A[1][1] - A[0][1] * A[1][0]

/** Solve Ax = b by Gaussian elimination with partial pivoting. Returns null when A is singular. */
export function solve(A: Mat, b: Vec): Vec | null {
  const n = A.length
  const M = A.map((r, i) => [...r, b[i]])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r
    if (Math.abs(M[p][c]) < 1e-12) return null
    ;[M[c], M[p]] = [M[p], M[c]]
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c]
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]
    }
  }
  const x = new Array(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n]
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]
    x[r] = s / M[r][r]
  }
  return x
}

/**
 * Eigen-decomposition of a symmetric 2×2 matrix [[a, b], [b, c]].
 * Closed form: λ = (a+c)/2 ± sqrt(((a−c)/2)² + b²). Returned with λ1 ≥ λ2 and unit eigenvectors.
 */
export function eigSym2(A: Mat): { values: [number, number]; vectors: [Vec, Vec] } {
  const [a, b, c] = [A[0][0], A[0][1], A[1][1]]
  const m = (a + c) / 2
  const r = Math.hypot((a - c) / 2, b)
  const l1 = m + r
  const l2 = m - r
  let v1: Vec
  if (Math.abs(b) > 1e-12) v1 = [l1 - c, b]
  else v1 = a >= c ? [1, 0] : [0, 1]
  const n1 = norm(v1)
  v1 = [v1[0] / n1, v1[1] / n1]
  return { values: [l1, l2], vectors: [v1, [-v1[1], v1[0]]] }
}

export const mean = (X: Vec[]): Vec => X[0].map((_, j) => X.reduce((s, x) => s + x[j], 0) / X.length)

/** Sample covariance with the 1/(n−1) convention. */
export function covariance(X: Vec[]): Mat {
  const mu = mean(X)
  const d = mu.length
  const C: Mat = Array.from({ length: d }, () => new Array(d).fill(0))
  for (const x of X) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) C[i][j] += (x[i] - mu[i]) * (x[j] - mu[j])
  const k = Math.max(1, X.length - 1)
  return C.map((r) => r.map((v) => v / k))
}
