// Support vector machines: a small SMO solver for the soft-margin dual, plus hinge-loss helpers.
import { dot } from './linalg'

export type Kernel = (a: number[], b: number[]) => number
export const linearKernel: Kernel = (a, b) => dot(a, b)

export type SVM = { alpha: number[]; b: number; iters: number; converged: boolean }

/**
 * Sequential minimal optimization (SMO) with maximal-violating-pair selection.
 * Solves the dual  max Σα − ½ ΣΣ αᵢαⱼ yᵢyⱼ K(xᵢ, xⱼ)  subject to 0 ≤ αᵢ ≤ C and Σ αᵢyᵢ = 0,
 * two multipliers at a time (the smallest step that keeps Σ αᵢyᵢ = 0). Labels must be +1 or −1.
 */
export function smo(X: number[][], y: number[], C: number, K: Kernel = linearKernel, tol = 1e-7, maxIter = 100000): SVM {
  const n = X.length
  const Km = X.map((a) => X.map((b) => K(a, b)))
  const alpha = new Array(n).fill(0)
  const f0 = new Array(n).fill(0) // f0[t] = Σ_s α_s y_s K(x_s, x_t), the decision value without the bias
  const up = (t: number) => (y[t] > 0 ? alpha[t] < C : alpha[t] > 0)
  const low = (t: number) => (y[t] < 0 ? alpha[t] < C : alpha[t] > 0)
  let iters = 0
  let converged = false
  let gmax = -Infinity
  let gmin = Infinity
  for (; iters < maxIter; iters++) {
    // g_t = y_t − f0_t. At the optimum every g in the "up" set is ≤ b ≤ every g in the "low" set.
    let i = -1
    let j = -1
    gmax = -Infinity
    gmin = Infinity
    for (let t = 0; t < n; t++) {
      const g = y[t] - f0[t]
      if (up(t) && g > gmax) (gmax = g), (i = t)
      if (low(t) && g < gmin) (gmin = g), (j = t)
    }
    if (i < 0 || j < 0 || gmax - gmin < tol) {
      converged = true
      break
    }
    const eta = Math.max(1e-12, Km[i][i] + Km[j][j] - 2 * Km[i][j])
    const gi = y[i] - f0[i]
    const gj = y[j] - f0[j]
    const [L, H] = y[i] !== y[j] ? [Math.max(0, alpha[j] - alpha[i]), Math.min(C, C + alpha[j] - alpha[i])] : [Math.max(0, alpha[i] + alpha[j] - C), Math.min(C, alpha[i] + alpha[j])]
    // Snap round-off residue to the box edges, so a multiplier that should be 0 or C is exactly 0 or C.
    const snap = (a: number) => (a < 1e-12 * Math.max(1, C) ? 0 : a > C * (1 - 1e-12) ? C : a)
    const aj = snap(Math.max(L, Math.min(H, alpha[j] + (y[j] * (gj - gi)) / eta)))
    const ai = snap(alpha[i] + y[i] * y[j] * (alpha[j] - aj))
    const di = (ai - alpha[i]) * y[i]
    const dj = (aj - alpha[j]) * y[j]
    if (di === 0 && dj === 0) break // no progress possible (should not happen with exact snapping)
    for (let t = 0; t < n; t++) f0[t] += di * Km[i][t] + dj * Km[j][t]
    alpha[i] = ai
    alpha[j] = aj
  }
  // Bias: average over free support vectors (0 < α < C), which sit exactly on the margin; otherwise the middle of the feasible interval.
  const eps = 1e-8 * Math.max(1, C)
  const free = alpha.map((a, t) => (a > eps && a < C - eps ? t : -1)).filter((t) => t >= 0)
  let b: number
  if (free.length) b = free.reduce((s, t) => s + y[t] - f0[t], 0) / free.length
  else if (isFinite(gmax) && isFinite(gmin)) b = (gmax + gmin) / 2
  else b = isFinite(gmax) ? gmax : isFinite(gmin) ? gmin : 0
  return { alpha, b, iters, converged }
}

/** w = Σ αᵢ yᵢ xᵢ (only meaningful for the linear kernel). */
export function weights(X: number[][], y: number[], alpha: number[]) {
  const w = new Array(X[0]?.length ?? 0).fill(0)
  X.forEach((x, i) => x.forEach((v, k) => (w[k] += alpha[i] * y[i] * v)))
  return w
}

/** Decision value f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b. */
export function decision(X: number[][], y: number[], m: SVM, x: number[], K: Kernel = linearKernel) {
  let f = m.b
  for (let i = 0; i < X.length; i++) if (m.alpha[i] > 0) f += m.alpha[i] * y[i] * K(X[i], x)
  return f
}

/** Hinge loss max(0, 1 − y f): zero only when a point is on the correct side by at least the margin. */
export const hinge = (yf: number) => Math.max(0, 1 - yf)

/** Primal soft-margin objective ½‖w‖² + C Σ hinge(yᵢ(w·xᵢ + b)). */
export function primal(w: number[], b: number, X: number[][], y: number[], C: number) {
  return 0.5 * dot(w, w) + C * X.reduce((s, x, i) => s + hinge(y[i] * (dot(w, x) + b)), 0)
}

/** Dual objective Σα − ½ ΣΣ αᵢαⱼ yᵢyⱼ K(xᵢ, xⱼ). Equal to the primal at the optimum. */
export function dual(alpha: number[], X: number[][], y: number[], K: Kernel = linearKernel) {
  let s = alpha.reduce((p, q) => p + q, 0)
  for (let i = 0; i < X.length; i++) for (let j = 0; j < X.length; j++) s -= 0.5 * alpha[i] * alpha[j] * y[i] * y[j] * K(X[i], X[j])
  return s
}

/** Fit a linear SVM and summarize it: weights, bias, margin width 2/‖w‖, support vectors, slacks ξᵢ and errors. */
export function linearSVM(X: number[][], y: number[], C: number) {
  const m = smo(X, y, C)
  const w = weights(X, y, m.alpha)
  const wn = Math.hypot(...w)
  const f = X.map((x) => dot(w, x) + m.b)
  const xi = f.map((v, i) => hinge(y[i] * v))
  const sv = m.alpha.map((a, i) => (a > 1e-6 * Math.max(1, C) ? i : -1)).filter((i) => i >= 0)
  return {
    ...m,
    w,
    margin: wn > 1e-12 ? 2 / wn : Infinity,
    sv,
    xi,
    errors: f.filter((v, i) => v * y[i] <= 0).length,
    objective: primal(w, m.b, X, y, C),
  }
}

/** Lift a 1D input onto the parabola: φ(x) = (x, t·x²). t = 0 is the flat line, t = 1 the full lift. */
export const lift = (x: number, t = 1) => [x, t * x * x]

/** Real roots of a·x² + b·x + c = 0, ascending. */
export function quadRoots(a: number, b: number, c: number): number[] {
  if (Math.abs(a) < 1e-12) return Math.abs(b) < 1e-12 ? [] : [-c / b]
  const d = b * b - 4 * a * c
  if (d < 0) return []
  const s = Math.sqrt(d)
  return [(-b - s) / (2 * a), (-b + s) / (2 * a)].sort((p, q) => p - q)
}
