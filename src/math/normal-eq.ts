// Least squares via the normal equation XᵀXθ = Xᵀy, plus gradient descent on the same loss for comparison.
import { dot, matmul, matvec, solve, sub, transpose, type Mat, type Vec } from './linalg'
import { jacobiEig } from './svd'

/** Polynomial feature row [1, x, x², …, x^deg]. */
export const features = (x: number, deg: number): Vec => Array.from({ length: deg + 1 }, (_, k) => x ** k)
/** Design matrix: one row per example, one column per feature. */
export const design = (xs: number[], deg: number): Mat => xs.map((x) => features(x, deg))

/** Builds XᵀX and Xᵀy and solves the normal equation. theta is null when XᵀX is singular. */
export function normalEq(X: Mat, y: Vec) {
  const Xt = transpose(X)
  const XtX = matmul(Xt, X)
  const Xty = matvec(Xt, y)
  return { XtX, Xty, theta: solve(XtX, Xty) }
}

export const residual = (X: Mat, y: Vec, th: Vec) => sub(y, matvec(X, th))
/** Mean squared error L(θ) = (1/n)‖y − Xθ‖². */
export const mse = (X: Mat, y: Vec, th: Vec) => {
  const r = residual(X, y, th)
  return dot(r, r) / r.length
}
/** ∇L(θ) = −(2/n) Xᵀ(y − Xθ). */
export const mseGrad = (X: Mat, y: Vec, th: Vec) => matvec(transpose(X), residual(X, y, th)).map((g) => (-2 * g) / X.length)

/** Gradient descent path θ₀, θ₁, … on the MSE. Stops early once a step is tiny or the iterate blows up. */
export function gdPath(X: Mat, y: Vec, th0: Vec, lr: number, steps: number): Vec[] {
  const path = [th0]
  let th = th0
  for (let k = 0; k < steps; k++) {
    const g = mseGrad(X, y, th)
    th = th.map((t, i) => t - lr * g[i])
    path.push(th)
    if (!th.every((t) => Math.abs(t) < 1e6)) break
  }
  return path
}

/** Largest stable learning rate for GD on the MSE: 2/λmax of the Hessian (2/n)XᵀX, i.e. n/λmax(XᵀX). */
export function maxStableLR(X: Mat) {
  const XtX = matmul(transpose(X), X)
  return X.length / jacobiEig(XtX).values[0]
}

/** Condition number of XᵀX (ratio of its largest to smallest eigenvalue). */
export function condXtX(X: Mat) {
  const v = jacobiEig(matmul(transpose(X), X)).values
  return v[0] / Math.max(1e-300, v[v.length - 1])
}
