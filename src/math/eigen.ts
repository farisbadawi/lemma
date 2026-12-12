// Eigenvectors of 2×2 matrices, power iteration and quadratic forms. Pure functions, unit tested.
import { dot, matvec, norm, type Mat, type Vec } from './linalg'

/** Flip a direction so it points into the upper half-plane (angle in [0°, 180°)). v and −v span the same line. */
export const canon = (v: Vec): Vec => (v[1] < -1e-12 || (Math.abs(v[1]) <= 1e-12 && v[0] < 0) ? [-v[0], -v[1]] : v)

export type Eig2 = {
  real: boolean
  values: number[] // λ1 ≥ λ2 when real; both equal to the real part when complex
  im: number // imaginary part (0 when real)
  vectors: Vec[] // unit eigenvectors, one per value (empty when complex)
  defective: boolean // repeated eigenvalue with only one eigen-direction (e.g. a shear)
}

/** A unit vector in the null space of A − λI, or null when A − λI is the zero matrix (every vector works). */
function eigvec(A: Mat, l: number): Vec | null {
  const [[a, b], [c, d]] = A
  const p = [b, l - a] // orthogonal to row 1 of A − λI
  const q = [l - d, c] // orthogonal to row 2 of A − λI
  const v = norm(p) >= norm(q) ? p : q
  const n = norm(v)
  return n < 1e-9 ? null : canon([v[0] / n, v[1] / n])
}

/** Eigen-decomposition of any real 2×2 matrix via the characteristic equation λ² − (tr A)λ + det A = 0. */
export function eig2(A: Mat): Eig2 {
  const [[a, b], [c, d]] = A
  const tr = a + d
  const det = a * d - b * c
  const disc = (tr * tr) / 4 - det
  if (disc < -1e-12) return { real: false, values: [tr / 2, tr / 2], im: Math.sqrt(-disc), vectors: [], defective: false }
  const r = Math.sqrt(Math.max(0, disc))
  const values = [tr / 2 + r, tr / 2 - r]
  const v1 = eigvec(A, values[0])
  const v2 = eigvec(A, values[1])
  if (!v1 || !v2) return { real: true, values, im: 0, vectors: [[1, 0], [0, 1]], defective: false } // A = λI
  const defective = Math.abs(dot(v1, v2)) > 1 - 1e-9
  return { real: true, values, im: 0, vectors: [v1, v2], defective }
}

/** For a unit probe v at angle th (radians): Av, its component along v (v·Av) and its sideways push (v⊥·Av). */
export function probe(A: Mat, th: number) {
  const v = [Math.cos(th), Math.sin(th)]
  const Av = matvec(A, v)
  return { v, Av, along: dot(v, Av), side: v[0] * Av[1] - v[1] * Av[0] }
}

/** Rayleigh quotient xᵀAx / xᵀx: the eigenvalue estimate for direction x. */
export const rayleigh = (A: Mat, x: Vec) => dot(x, matvec(A, x)) / dot(x, x)

/** One step of power iteration: x ← Ax / ‖Ax‖. */
export function powerStep(A: Mat, x: Vec): Vec {
  const y = matvec(A, x)
  const n = norm(y)
  return n < 1e-15 ? x : y.map((v) => v / n)
}

/** Iterates x0, x1, …, x_steps of power iteration (all unit length). */
export function powerIteration(A: Mat, x0: Vec, steps: number): Vec[] {
  const n0 = norm(x0) || 1
  const xs = [x0.map((v) => v / n0)]
  for (let k = 0; k < steps; k++) xs.push(powerStep(A, xs[k]))
  return xs
}

/** Angle in degrees between the lines spanned by a and b (0 to 90): sign-free, since −v is as good as v. */
export function lineAngle(a: Vec, b: Vec) {
  const c = Math.abs(dot(a, b)) / ((norm(a) * norm(b)) || 1)
  return (Math.acos(Math.min(1, c)) * 180) / Math.PI
}

/** The quadratic form xᵀAx. */
export const quadForm = (A: Mat, x: Vec) => dot(x, matvec(A, x))

/** Rotation by deg degrees. */
export const rot = (deg: number): Mat => {
  const t = (deg * Math.PI) / 180
  return [[Math.cos(t), -Math.sin(t)], [Math.sin(t), Math.cos(t)]]
}

/** Symmetric matrix with eigenvalues l1, l2 and first eigenvector at angle deg: R diag(l1, l2) Rᵀ. */
export function symFromEig(l1: number, l2: number, deg: number): Mat {
  const t = (deg * Math.PI) / 180
  const c = Math.cos(t)
  const s = Math.sin(t)
  return [
    [l1 * c * c + l2 * s * s, (l1 - l2) * c * s],
    [(l1 - l2) * c * s, l1 * s * s + l2 * c * c],
  ]
}

export type Definiteness = 'positive definite' | 'positive semidefinite' | 'indefinite' | 'negative semidefinite' | 'negative definite' | 'zero'

/** Classify a symmetric matrix from its two eigenvalues. */
export function definiteness(l1: number, l2: number, tol = 1e-9): Definiteness {
  const s = (l: number) => (l > tol ? 1 : l < -tol ? -1 : 0)
  const [a, b] = [s(l1), s(l2)]
  if (a === 0 && b === 0) return 'zero'
  if (a >= 0 && b >= 0) return a > 0 && b > 0 ? 'positive definite' : 'positive semidefinite'
  if (a <= 0 && b <= 0) return a < 0 && b < 0 ? 'negative definite' : 'negative semidefinite'
  return 'indefinite'
}
