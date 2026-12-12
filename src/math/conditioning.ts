// Conditioning of 2×2 linear systems and of quadratic loss surfaces. Pure functions, unit tested.
import { eigSym2, matmul, matvec, norm, solve, transpose, type Mat, type Vec } from './linalg'

/** Singular values [σmax, σmin] of a 2×2 matrix: square roots of the eigenvalues of AᵀA. */
export function sing2(A: Mat): [number, number] {
  const { values } = eigSym2(matmul(transpose(A), A))
  return [Math.sqrt(Math.max(0, values[0])), Math.sqrt(Math.max(0, values[1]))]
}

/** Condition number κ = σmax/σmin (Infinity for a singular matrix). */
export function cond2(A: Mat) {
  const [a, b] = sing2(A)
  return b <= 1e-15 * Math.max(a, 1e-300) ? Infinity : a / b
}

/** The input direction (unit vector) that A⁻¹ stretches most: the left singular vector of A for σmin. */
export function worstNudge(A: Mat): Vec {
  const { vectors } = eigSym2(matmul(A, transpose(A)))
  return vectors[1]
}

/** Two lines x₁ + x₂ = b₁ and x₁ + (1 + ε)x₂ = b₂: nearly parallel when ε is small. */
export const nearlyParallel = (eps: number): Mat => [[1, 1], [1, 1 + eps]]

/** Solve Ax = b and A(x + δx) = b + δb, and report relative changes and the κ bound. */
export function perturb(A: Mat, b: Vec, db: Vec) {
  const x = solve(A, b)
  const xp = solve(A, [b[0] + db[0], b[1] + db[1]])
  if (!x || !xp) return null
  const dx = [xp[0] - x[0], xp[1] - x[1]]
  const relB = norm(db) / norm(b)
  const relX = norm(dx) / norm(x)
  const kappa = cond2(A)
  return { x, xp, dx, relB, relX, amp: relB > 0 ? relX / relB : 0, kappa, bound: kappa * relB }
}

/** Points of the ellipse {x + A⁻¹δb : ‖δb‖ = r}: every solution reachable with a nudge of size r. */
export function solutionEllipse(A: Mat, x: Vec, r: number, n = 120): Vec[] {
  const out: Vec[] = []
  for (let i = 0; i <= n; i++) {
    const t = (2 * Math.PI * i) / n
    const d = solve(A, [r * Math.cos(t), r * Math.sin(t)])
    if (d) out.push([x[0] + d[0], x[1] + d[1]])
  }
  return out
}

/** Hessian of a least-squares loss with two features of spread 1 and s and correlation ρ: the feature covariance [[1, ρs], [ρs, s²]]. */
export const featureHessian = (s: number, rho: number): Mat => [[1, rho * s], [rho * s, s * s]]

/**
 * Gradient descent on f(w) = ½ wᵀHw with the best fixed step, η = 2/(λmax + λmin). Even then the error
 * shrinks only by (κ − 1)/(κ + 1) per step. Returns the path (stops at ‖w‖ < tol or after max steps).
 */
export function gdQuad(H: Mat, w0: Vec, tol = 1e-3, max = 4000): Vec[] {
  const [l1, l2] = eigSym2(H).values
  const lr = 2 / (l1 + l2)
  const path = [w0]
  let w = w0
  for (let k = 0; k < max && norm(w) >= tol; k++) {
    const g = matvec(H, w)
    w = [w[0] - lr * g[0], w[1] - lr * g[1]]
    path.push(w)
  }
  return path
}
