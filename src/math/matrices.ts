// 2×2 matrices as maps of the plane: standard presets, the column picture of Ax, and the terms of a matrix product.
import { matvec, type Mat, type Vec } from './linalg'

const rad = (deg: number) => (deg * Math.PI) / 180
/** Snap tiny floating-point noise (cos 90° = 6e-17) to exact zero so displays read 0, not -0.00. */
const clean = (A: Mat): Mat => A.map((r) => r.map((v) => (Math.abs(v) < 1e-12 ? 0 : v)))

/** Counterclockwise rotation by `deg` degrees. */
export const rotation = (deg: number): Mat => clean([[Math.cos(rad(deg)), -Math.sin(rad(deg))], [Math.sin(rad(deg)), Math.cos(rad(deg))]])
/** Stretch x₁ by sx and x₂ by sy. */
export const scaling = (sx: number, sy: number): Mat => [[sx, 0], [0, sy]]
/** Horizontal shear: x₁ gains k times x₂. */
export const shear = (k: number): Mat => [[1, k], [0, 1]]
/** Mirror in the line through the origin at angle `deg`. */
export const reflection = (deg: number): Mat => clean([[Math.cos(2 * rad(deg)), Math.sin(2 * rad(deg))], [Math.sin(2 * rad(deg)), -Math.cos(2 * rad(deg))]])
/** Orthogonal projection onto the line through the origin at angle `deg`. */
export function projection(deg: number): Mat {
  const c = Math.cos(rad(deg))
  const s = Math.sin(rad(deg))
  return clean([[c * c, c * s], [c * s, s * s]])
}

/** The columns of A, i.e. where e₁ and e₂ land. */
export const columns = (A: Mat): Vec[] => A[0].map((_, j) => A.map((r) => r[j]))

/**
 * Column picture of Ax for a 2×2 A: the first leg x₁·a₁ and the finished sum x₁·a₁ + x₂·a₂.
 * `mid` is where the tip-to-tail drawing turns the corner; `end` equals matvec(A, x).
 */
export function columnPicture(A: Mat, x: Vec) {
  const [a1, a2] = columns(A)
  const leg1 = a1.map((v) => v * x[0])
  const leg2 = a2.map((v) => v * x[1])
  return { a1, a2, leg1, leg2, mid: leg1, end: leg1.map((v, i) => v + leg2[i]) }
}

/** The products a_ik · b_kj that sum to entry (i, j) of AB. */
export const productTerms = (A: Mat, B: Mat, i: number, j: number) => A[i].map((a, k) => a * B[k][j])

/** Entrywise equality with a tolerance. */
export const sameMat = (A: Mat, B: Mat, tol = 1e-9) => A.every((r, i) => r.every((v, j) => Math.abs(v - B[i][j]) <= tol))

/** Apply A to every point of a polygon. */
export const mapPts = (A: Mat, pts: Vec[]) => pts.map((p) => matvec(A, p))

/** An upright letter F: it has no mirror symmetry, so rotations and reflections are easy to tell apart. */
export const F_SHAPE: Vec[] = [
  [0, 0], [0.4, 0], [0.4, 0.9], [1.1, 0.9], [1.1, 1.25], [0.4, 1.25], [0.4, 1.65], [1.3, 1.65], [1.3, 2], [0, 2],
]
