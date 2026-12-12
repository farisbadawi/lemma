// Equality-constrained optimization in 2-D (Lagrange multipliers) and norm-ball constraints (regularization).
import { solve, type Mat, type Vec } from './linalg'

type Dom = [number, number, number, number]

export type Obj = { id: string; tex: string; f: (x: number, y: number) => number; grad: (x: number, y: number) => Vec }
export type Con = {
  id: string
  tex: (c: number) => string
  g: (x: number, y: number) => number
  grad: (x: number, y: number) => Vec
  /** Point on the curve g = c at parameter s, and its velocity dp/ds. */
  at: (s: number, c: number) => Vec
  vel: (s: number, c: number) => Vec
  /** Parameter of the curve point nearest to (x, y). */
  param: (x: number, y: number, c: number) => number
  range: (c: number) => [number, number]
  periodic: boolean
}

export const BOWL: Obj = { id: 'bowl', tex: '(x-2)^2 + (y-1.5)^2', f: (x, y) => (x - 2) ** 2 + (y - 1.5) ** 2, grad: (x, y) => [2 * (x - 2), 2 * (y - 1.5)] }
export const PRODUCT: Obj = { id: 'xy', tex: 'xy', f: (x, y) => x * y, grad: (x, y) => [y, x] }

export const CIRCLE: Con = {
  id: 'circle',
  tex: (c) => `x^2 + y^2 = ${c}`,
  g: (x, y) => x * x + y * y,
  grad: (x, y) => [2 * x, 2 * y],
  at: (s, c) => [Math.sqrt(c) * Math.cos(s), Math.sqrt(c) * Math.sin(s)],
  vel: (s, c) => [-Math.sqrt(c) * Math.sin(s), Math.sqrt(c) * Math.cos(s)],
  param: (x, y) => Math.atan2(y, x),
  range: () => [-Math.PI, Math.PI],
  periodic: true,
}

export const LINE: Con = {
  id: 'line',
  tex: (c) => `x + y = ${c}`,
  g: (x, y) => x + y,
  grad: () => [1, 1],
  at: (s, c) => [c / 2 + s / Math.SQRT2, c / 2 - s / Math.SQRT2],
  vel: () => [1 / Math.SQRT2, -1 / Math.SQRT2],
  param: (x, y) => (x - y) / Math.SQRT2,
  range: () => [-4, 4],
  periodic: false,
}

export type Preset = { id: string; label: string; obj: Obj; con: Con; c: number; s: number; dom: Dom; cRange: [number, number] }
export const PRESETS: Preset[] = [
  { id: 'circle', label: 'Bowl, circle', obj: BOWL, con: CIRCLE, c: 1, s: 2.4, dom: [-2.2, 3.2, -2.2, 2.8], cRange: [0.25, 4] },
  { id: 'line', label: 'Bowl, line', obj: BOWL, con: LINE, c: 1, s: -1.8, dom: [-2.2, 3.2, -2.2, 2.8], cRange: [-1.5, 3] },
  { id: 'xy', label: 'xy, circle', obj: PRODUCT, con: CIRCLE, c: 2, s: 0.3, dom: [-2.5, 2.5, -2.5, 2.5], cRange: [0.5, 4] },
]

const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1]

/** Everything the figure reads at a point p on the constraint. */
export function lagrangeAt(obj: Obj, con: Con, p: Vec) {
  const gf = obj.grad(p[0], p[1])
  const gg = con.grad(p[0], p[1])
  const n2 = dot(gg, gg)
  const lambda = dot(gf, gg) / n2 // best-fitting λ in ∇f ≈ λ∇g
  const t = [-gg[1] / Math.sqrt(n2), gg[0] / Math.sqrt(n2)] // unit tangent to the curve
  const along = dot(gf, t) // slope of f along the curve: zero exactly when ∇f ∥ ∇g
  const cos = dot(gf, gg) / (Math.hypot(gf[0], gf[1]) * Math.sqrt(n2) || 1)
  return { gf, gg, lambda, t, along, angle: (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI }
}

/** Slope of f as you move along the curve: df/ds = ∇f · dp/ds. */
export const slopeAlong = (obj: Obj, con: Con, s: number, c: number) => {
  const p = con.at(s, c)
  return dot(obj.grad(p[0], p[1]), con.vel(s, c))
}

/** Constrained minimum (or maximum) of f on g = c: dense scan of the curve, then golden-section refinement. */
export function constrainedOpt(obj: Obj, con: Con, c: number, kind: 'min' | 'max' = 'min') {
  const sign = kind === 'min' ? 1 : -1
  const h = (s: number) => {
    const p = con.at(s, c)
    return sign * obj.f(p[0], p[1])
  }
  const [lo, hi] = con.range(c)
  const n = 2000
  let best = lo
  for (let i = 0; i <= n; i++) {
    const s = lo + ((hi - lo) * i) / n
    if (h(s) < h(best)) best = s
  }
  let a = best - (hi - lo) / n
  let b = best + (hi - lo) / n
  const r = (Math.sqrt(5) - 1) / 2
  for (let k = 0; k < 80; k++) {
    const x1 = b - r * (b - a)
    const x2 = a + r * (b - a)
    if (h(x1) < h(x2)) b = x2
    else a = x1
  }
  const s = (a + b) / 2
  const p = con.at(s, c)
  return { s, p, f: obj.f(p[0], p[1]), lambda: lagrangeAt(obj, con, p).lambda }
}

/* ---------- Regularization as a constraint: minimize (w − ŵ)ᵀA(w − ŵ) subject to ‖w‖ ≤ r ---------- */

export const quad = (A: Mat, c: Vec, w: Vec) => {
  const u = w[0] - c[0]
  const v = w[1] - c[1]
  return A[0][0] * u * u + 2 * A[0][1] * u * v + A[1][1] * v * v
}
const qgrad = (A: Mat, c: Vec, w: Vec): Vec => [2 * (A[0][0] * (w[0] - c[0]) + A[0][1] * (w[1] - c[1])), 2 * (A[1][0] * (w[0] - c[0]) + A[1][1] * (w[1] - c[1]))]

/** Ridge solution of min L(w) + μ‖w‖²: (A + μI) w = A ŵ. */
export const ridge = (A: Mat, c: Vec, mu: number): Vec => solve([[A[0][0] + mu, A[0][1]], [A[1][0], A[1][1] + mu]], [A[0][0] * c[0] + A[0][1] * c[1], A[1][0] * c[0] + A[1][1] * c[1]])!

export type RegSol = { w: Vec; active: boolean; mu: number; zero: boolean[] }

/** L2 ball ‖w‖₂ ≤ r: inactive if ŵ is inside, otherwise the ridge solution whose norm is exactly r (bisection on μ). */
export function solveL2(A: Mat, c: Vec, r: number): RegSol {
  if (Math.hypot(c[0], c[1]) <= r) return { w: [...c], active: false, mu: 0, zero: [false, false] }
  let lo = 0
  let hi = 1
  while (Math.hypot(...ridge(A, c, hi)) > r) hi *= 2
  for (let k = 0; k < 100; k++) {
    const m = (lo + hi) / 2
    if (Math.hypot(...ridge(A, c, m)) > r) lo = m
    else hi = m
  }
  const mu = (lo + hi) / 2
  return { w: ridge(A, c, mu), active: true, mu, zero: [false, false] }
}

/** L1 ball |w₁| + |w₂| ≤ r: exact minimum over the four edges of the diamond (each a 1-D quadratic, clamped to its ends). */
export function solveL1(A: Mat, c: Vec, r: number): RegSol {
  if (Math.abs(c[0]) + Math.abs(c[1]) <= r) return { w: [...c], active: false, mu: 0, zero: [false, false] }
  const corners: Vec[] = [[r, 0], [0, r], [-r, 0], [0, -r]]
  let best: Vec = corners[0]
  for (let k = 0; k < 4; k++) {
    const P = corners[k]
    const D = [corners[(k + 1) % 4][0] - P[0], corners[(k + 1) % 4][1] - P[1]]
    const AD = [A[0][0] * D[0] + A[0][1] * D[1], A[1][0] * D[0] + A[1][1] * D[1]]
    const t = Math.max(0, Math.min(1, -dot(AD, [P[0] - c[0], P[1] - c[1]]) / dot(D, AD)))
    const w = [P[0] + t * D[0], P[1] + t * D[1]]
    if (quad(A, c, w) < quad(A, c, best)) best = w
  }
  const zero = best.map((v) => Math.abs(v) < 1e-9 * Math.max(1, r))
  const g = qgrad(A, c, best)
  const j = zero[0] ? 1 : 0 // a coordinate that is not zero; its KKT equation reads ∂L/∂wⱼ + μ·sign(wⱼ) = 0
  return { w: best.map((v, i) => (zero[i] ? 0 : v)), active: true, mu: -g[j] * Math.sign(best[j]), zero }
}
