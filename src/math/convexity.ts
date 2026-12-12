// Convexity (chord test), curvature from the Hessian, and how conditioning slows gradient descent.
import { eigSym2, solve, type Mat, type Vec } from './linalg'

type Dom = [number, number, number, number]

/* ---------- One dimension: the chord test ---------- */

export type Fn1 = { id: string; label: string; tex: string; f: (x: number) => number; d2: (x: number) => number; convex: boolean; dom: Dom; a: number; b: number }

export const FNS: Fn1[] = [
  { id: 'bowl', label: 'Parabola', tex: 'x^2', f: (x) => x * x, d2: () => 2, convex: true, dom: [-3, 3, -1, 9], a: -2, b: 2.5 },
  { id: 'abs', label: 'Absolute value', tex: '|x|', f: Math.abs, d2: () => 0, convex: true, dom: [-3, 3, -0.6, 3.4], a: -2, b: 1.5 },
  { id: 'exp', label: 'Exponential', tex: 'e^{x}', f: Math.exp, d2: Math.exp, convex: true, dom: [-3, 2.2, -1, 9.5], a: -2.5, b: 1.8 },
  { id: 'wells', label: 'Two wells', tex: '\\tfrac14x^4 - x^2', f: (x) => x ** 4 / 4 - x * x, d2: (x) => 3 * x * x - 2, convex: false, dom: [-2.4, 2.4, -1.6, 3], a: -1.5, b: 1.4 },
  { id: 'wavy', label: 'Wavy', tex: '0.3x^2 + \\sin 2x', f: (x) => 0.3 * x * x + Math.sin(2 * x), d2: (x) => 0.6 - 4 * Math.sin(2 * x), convex: false, dom: [-3.5, 3.5, -1.5, 5], a: -0.5, b: 2.6 },
]

/** The point a fraction t of the way from a to b, and the chord's height there. */
export const chordAt = (f: (x: number) => number, a: number, b: number, t: number) => ({ x: (1 - t) * a + t * b, chord: (1 - t) * f(a) + t * f(b) })

/**
 * Largest amount by which the graph rises above the chord between a and b (sampled).
 * Convexity says this is never positive; a positive value is a counterexample.
 */
export function chordGap(f: (x: number) => number, a: number, b: number, n = 400) {
  let maxGap = -Infinity
  let at = a
  for (let i = 1; i < n; i++) {
    const { x, chord } = chordAt(f, a, b, i / n)
    const g = f(x) - chord
    if (g > maxGap) [maxGap, at] = [g, x]
  }
  return { maxGap, at }
}

/* ---------- Two dimensions: gradient, Hessian, classification ---------- */

export type Surf = { id: string; label: string; tex: string; f: (x: number, y: number) => number; grad: (x: number, y: number) => Vec; hess: (x: number, y: number) => Mat; dom: Dom; start: Vec; geo: boolean }

export const SURFS: Surf[] = [
  { id: 'bowl', label: 'Bowl', tex: 'x^2 + xy + y^2', f: (x, y) => x * x + x * y + y * y, grad: (x, y) => [2 * x + y, x + 2 * y], hess: () => [[2, 1], [1, 2]], dom: [-3, 3, -3, 3], start: [1.2, -0.6], geo: true },
  { id: 'sneaky', label: 'Sneaky saddle', tex: 'x^2 + 3xy + y^2', f: (x, y) => x * x + 3 * x * y + y * y, grad: (x, y) => [2 * x + 3 * y, 3 * x + 2 * y], hess: () => [[2, 3], [3, 2]], dom: [-3, 3, -3, 3], start: [0, 0], geo: false },
  {
    id: 'wells',
    label: 'Two wells',
    tex: '(x^2-1)^2 + y^2',
    f: (x, y) => (x * x - 1) ** 2 + y * y,
    grad: (x, y) => [4 * x * (x * x - 1), 2 * y],
    hess: (x) => [[12 * x * x - 4, 0], [0, 2]],
    dom: [-2, 2, -2, 2],
    start: [0.15, 0.5],
    geo: true,
  },
  {
    id: 'egg',
    label: 'Egg crate',
    tex: '\\sin x\\,\\cos y',
    f: (x, y) => Math.sin(x) * Math.cos(y),
    grad: (x, y) => [Math.cos(x) * Math.cos(y), -Math.sin(x) * Math.sin(y)],
    hess: (x, y) => {
      const d = -Math.sin(x) * Math.cos(y)
      const o = -Math.cos(x) * Math.sin(y)
      return [[d, o], [o, d]]
    },
    dom: [-3.2, 3.2, -3.2, 3.2],
    start: [1.1, 0.5],
    geo: false,
  },
]

export type Kind = 'min' | 'max' | 'saddle' | 'flat' | 'bowl' | 'dome' | 'saddle-shaped' | 'flat-ish'

/** Eigen-decomposition of the Hessian plus a verdict. Critical (flat) points get min/max/saddle; others get the local shape. */
export function classify(H: Mat, g: Vec, gTol = 0.03, lTol = 1e-3) {
  const { values, vectors } = eigSym2(H)
  const [l1, l2] = values
  const critical = Math.hypot(g[0], g[1]) < gTol
  let kind: Kind
  if (Math.abs(l1) < lTol || Math.abs(l2) < lTol) kind = critical ? 'flat' : 'flat-ish'
  else if (l1 > 0 && l2 > 0) kind = critical ? 'min' : 'bowl'
  else if (l1 < 0 && l2 < 0) kind = critical ? 'max' : 'dome'
  else kind = critical ? 'saddle' : 'saddle-shaped'
  return { l1, l2, v1: vectors[0], v2: vectors[1], critical, kind }
}

/** Newton's method on ∇f = 0: jumps to a nearby flat point of any type (minimum, maximum or saddle). */
export function newtonCritical(S: Pick<Surf, 'grad' | 'hess'>, p: Vec, iters = 40): Vec {
  let x = [...p]
  for (let k = 0; k < iters; k++) {
    const g = S.grad(x[0], x[1])
    if (Math.hypot(g[0], g[1]) < 1e-12) break
    const d = solve(S.hess(x[0], x[1]), g)
    if (!d) break
    const step = Math.hypot(d[0], d[1])
    const s = step > 0.8 ? 0.8 / step : 1 // damp huge jumps so we stay near the start
    x = [x[0] - s * d[0], x[1] - s * d[1]]
  }
  return x
}

/* ---------- Conditioning: gradient descent on f = ½(x² + κ y²) ---------- */

export type Rule = 'best' | 'safe'
/** Learning rate for curvatures 1 and κ: the best fixed rate 2/(λmax+λmin), or the cautious 1/λmax. */
export const etaFor = (kappa: number, rule: Rule) => (rule === 'best' ? 2 / (kappa + 1) : 1 / kappa)

export function gdPath(kappa: number, start: Vec, eta: number, n: number): Vec[] {
  const out: Vec[] = [[...start]]
  let [x, y] = start
  for (let i = 0; i < n; i++) {
    x -= eta * x
    y -= eta * kappa * y
    out.push([x, y])
  }
  return out
}

/** Steps until the distance to the minimum falls below eps times the starting distance. */
export function gdSteps(kappa: number, start: Vec, eta: number, eps = 0.01, max = 100000) {
  const r0 = Math.hypot(start[0], start[1])
  let [x, y] = start
  for (let t = 1; t <= max; t++) {
    x -= eta * x
    y -= eta * kappa * y
    if (Math.hypot(x, y) <= eps * r0) return t
  }
  return Infinity
}

/** Same count for heavy-ball momentum with its textbook-optimal η and β; grows like √κ instead of κ. */
export function momentumSteps(kappa: number, start: Vec, eps = 0.01, max = 100000) {
  const sk = Math.sqrt(kappa)
  const eta = 4 / (sk + 1) ** 2
  const beta = ((sk - 1) / (sk + 1)) ** 2
  const r0 = Math.hypot(start[0], start[1])
  let [x, y] = start
  let [px, py] = start
  for (let t = 1; t <= max; t++) {
    const nx = x - eta * x + beta * (x - px)
    const ny = y - eta * kappa * y + beta * (y - py)
    ;[px, py, x, y] = [x, y, nx, ny]
    if (Math.hypot(x, y) <= eps * r0) return t
  }
  return Infinity
}
