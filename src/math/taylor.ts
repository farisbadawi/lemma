// Taylor polynomials in one variable, and second-order (Newton) steps versus gradient steps in two.
import { solve, type Mat, type Vec } from './linalg'
import { sigmoid } from './ml'

export type Box = [number, number, number, number]

export const factorial = (k: number) => {
  let r = 1
  for (let i = 2; i <= k; i++) r *= i
  return r
}

/* Derivatives of the sigmoid are polynomials in s = σ(x): d/dx P(s) = P′(s)·s(1 − s). Coefficients low to high. */
const pDeriv = (p: number[]) => p.slice(1).map((c, i) => c * (i + 1))
const pMul = (a: number[], b: number[]) => {
  const out = new Array(a.length + b.length - 1).fill(0)
  a.forEach((x, i) => b.forEach((y, j) => (out[i + j] += x * y)))
  return out
}
const pEval = (p: number[], s: number) => p.reduceRight((acc, c) => acc * s + c, 0)
const SIG_POLYS: number[][] = [[0, 1]]
for (let k = 1; k <= 8; k++) SIG_POLYS.push(pMul(pDeriv(SIG_POLYS[k - 1]), [0, 1, -1]))

export type TFn = { id: string; label: string; tex: string; f: (x: number) => number; d: (k: number, x: number) => number; dom: Box; a0: number; x0: number; aRange: [number, number]; note: string }

export const TFNS: TFn[] = [
  {
    id: 'sin',
    label: 'sin x',
    tex: '\\sin x',
    f: Math.sin,
    d: (k, x) => [Math.sin(x), Math.cos(x), -Math.sin(x), -Math.cos(x)][k % 4], // exact zeros at x = 0
    dom: [-7, 7, -2.6, 2.6],
    a0: 0,
    x0: 2,
    aRange: [-5, 5],
    note: 'The series for sin converges everywhere, but each fixed polynomial still flies off eventually.',
  },
  {
    id: 'exp',
    label: 'eˣ',
    tex: 'e^x',
    f: Math.exp,
    d: (_, x) => Math.exp(x),
    dom: [-4, 3, -2, 12],
    a0: 0,
    x0: 0.5,
    aRange: [-2.5, 2],
    note: 'Every derivative of eˣ is eˣ, so the coefficients are simply e^a / k!.',
  },
  {
    id: 'log',
    label: 'ln(1 + x)',
    tex: '\\ln(1+x)',
    f: (x) => (x > -1 ? Math.log1p(x) : NaN),
    d: (k, x) => (x <= -1 ? NaN : k === 0 ? Math.log1p(x) : ((k % 2 ? 1 : -1) * factorial(k - 1)) / (1 + x) ** k),
    dom: [-1, 4, -3.2, 2.6],
    a0: 0,
    x0: 0.6,
    aRange: [-0.7, 2.5],
    note: 'Centred at a, these polynomials only converge within distance 1 + a of a. Beyond that, more terms make things worse.',
  },
  {
    id: 'sigmoid',
    label: 'σ(x)',
    tex: '\\sigma(x)',
    f: sigmoid,
    d: (k, x) => pEval(SIG_POLYS[k], sigmoid(x)),
    dom: [-6, 6, -0.6, 1.6],
    a0: 0,
    x0: 1.5,
    aRange: [-4, 4],
    note: 'Around 0 the sigmoid looks like 1/2 + x/4, which is why small logits behave almost linearly.',
  },
]

/** Taylor coefficients c_k = f⁽ᵏ⁾(a) / k! for k = 0..n. */
export const coeffs = (fn: TFn, a: number, n: number) => Array.from({ length: n + 1 }, (_, k) => fn.d(k, a) / factorial(k))

/** Individual terms c_k (x − a)^k at a point x. */
export const terms = (fn: TFn, a: number, n: number, x: number) => coeffs(fn, a, n).map((c, k) => c * (x - a) ** k)

/** Taylor polynomial with a fractional order: the next term fades in as n goes from ⌊n⌋ to ⌊n⌋ + 1. */
export function taylor(fn: TFn, a: number, n: number) {
  const N = Math.floor(n + 1e-9)
  const frac = n - N
  const c = coeffs(fn, a, Math.min(N + 1, 8))
  return (x: number) => {
    let s = 0
    for (let k = 0; k <= N; k++) s += c[k] * (x - a) ** k
    if (frac > 1e-9 && c[N + 1] !== undefined) s += frac * c[N + 1] * (x - a) ** (N + 1)
    return s
  }
}

/* ---------- Second-order model: Newton versus gradient descent ---------- */
export type NSurf = { id: string; label: string; tex: string; f: (p: Vec) => number; grad: (p: Vec) => Vec; hess: (p: Vec) => Mat; dom: Box; start: Vec; levels: number[]; note: string }

export const NSURFS: NSurf[] = [
  {
    id: 'quad',
    label: 'Quadratic',
    tex: '\\tfrac12 x^2 + 0.6xy + 4y^2',
    f: ([x, y]) => 0.5 * x * x + 0.6 * x * y + 4 * y * y,
    grad: ([x, y]) => [x + 0.6 * y, 0.6 * x + 8 * y],
    hess: () => [
      [1, 0.6],
      [0.6, 8],
    ],
    dom: [-3, 3, -2, 2],
    start: [-2.5, 1.2],
    levels: [0.05, 0.15, 0.35, 0.7, 1.2, 2, 3, 4.5, 6.5, 9, 12],
    note: 'Exactly quadratic, so the model is the function itself and one Newton step lands on the minimum.',
  },
  {
    id: 'quartic',
    label: 'Quartic',
    tex: '\\tfrac12 x^2 + 0.6xy + 4y^2 + 0.1x^4',
    f: ([x, y]) => 0.5 * x * x + 0.6 * x * y + 4 * y * y + 0.1 * x ** 4,
    grad: ([x, y]) => [x + 0.6 * y + 0.4 * x ** 3, 0.6 * x + 8 * y],
    hess: ([x]) => [
      [1 + 1.2 * x * x, 0.6],
      [0.6, 8],
    ],
    dom: [-3, 3, -2, 2],
    start: [-2.5, 1.2],
    levels: [0.05, 0.15, 0.35, 0.7, 1.2, 2, 3, 4.5, 6.5, 9, 12, 16],
    note: 'Not quite quadratic: the model is only right near the current point, so Newton needs a few steps, each one more accurate.',
  },
  {
    id: 'saddle',
    label: 'Saddle trap',
    tex: 'x^2 - y^2 + 0.25y^4',
    f: ([x, y]) => x * x - y * y + 0.25 * y ** 4,
    grad: ([x, y]) => [2 * x, -2 * y + y ** 3],
    hess: ([, y]) => [
      [2, 0],
      [0, -2 + 3 * y * y],
    ],
    dom: [-3, 3, -2.4, 2.4],
    start: [-2.4, 0.5],
    levels: [-0.9, -0.6, -0.3, 0, 0.5, 1, 2, 3, 4.5, 6.5],
    note: 'Minima sit at y = ±1.41. Start with |y| below 0.63 and Newton falls into the saddle point at the origin, while gradient descent slides off to a minimum. From 0.63 to 0.82 the model is still a saddle, but Newton overshoots and lands in a valley.',
  },
]

/** Newton step target p − H⁻¹∇f, or null when H is singular. */
export function newtonStep(S: NSurf, p: Vec): Vec | null {
  const g = S.grad(p)
  const d = solve(S.hess(p), g)
  return d ? [p[0] - d[0], p[1] - d[1]] : null
}

export const gdStep = (S: NSurf, p: Vec, lr: number): Vec => {
  const g = S.grad(p)
  return [p[0] - lr * g[0], p[1] - lr * g[1]]
}

/** The quadratic model of S around p, as a function of the absolute point. */
export function model2(S: NSurf, p: Vec) {
  const f0 = S.f(p)
  const g = S.grad(p)
  const H = S.hess(p)
  return ([x, y]: Vec) => {
    const d = [x - p[0], y - p[1]]
    return f0 + g[0] * d[0] + g[1] * d[1] + 0.5 * (H[0][0] * d[0] ** 2 + 2 * H[0][1] * d[0] * d[1] + H[1][1] * d[1] ** 2)
  }
}
