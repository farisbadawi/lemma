// Chain rule helpers: 1D compositions, a path across a surface, and Jacobians of a tiny layer.
import { matmul, matvec, type Mat, type Vec } from './linalg'
import { sigmoid } from './ml'

export type Fn1D = { f: (x: number) => number; df: (x: number) => number; tex: string }
export type Chain = {
  id: string
  label: string
  g: Fn1D // inner: u = g(x)
  f: Fn1D // outer: y = f(u)
  total: string // TeX of f(g(x))
  xdom: [number, number]
  udom: [number, number]
  ydom: [number, number]
  x0: number
}

export const CHAINS: Chain[] = [
  {
    id: 'sinsq',
    label: 'sin(x²)',
    g: { f: (x) => x * x, df: (x) => 2 * x, tex: 'x^2' },
    f: { f: Math.sin, df: Math.cos, tex: '\\sin u' },
    total: '\\sin(x^2)',
    xdom: [-2.2, 2.6],
    udom: [-0.4, 7],
    ydom: [-1.3, 1.3],
    x0: 1.2,
  },
  {
    id: 'neuron',
    label: 'Neuron σ(2x − 1)',
    g: { f: (x) => 2 * x - 1, df: () => 2, tex: '2x - 1' },
    f: { f: sigmoid, df: (u) => sigmoid(u) * (1 - sigmoid(u)), tex: '\\sigma(u)' },
    total: '\\sigma(2x-1)',
    xdom: [-2, 3],
    udom: [-5.5, 5.5],
    ydom: [-0.12, 1.12],
    x0: 0.5,
  },
  {
    id: 'sqsin',
    label: '(sin x)²',
    g: { f: Math.sin, df: Math.cos, tex: '\\sin x' },
    f: { f: (u) => u * u, df: (u) => 2 * u, tex: 'u^2' },
    total: '(\\sin x)^2',
    xdom: [-3, 3],
    udom: [-1.3, 1.3],
    ydom: [-0.15, 1.2],
    x0: 0.8,
  },
]

/** Push x through both stages with a nudge dx; returns every intermediate change and ratio. */
export function nudge(c: Chain, x: number, dx: number) {
  const u = c.g.f(x)
  const du = c.g.f(x + dx) - u
  const y = c.f.f(u)
  const dy = c.f.f(u + du) - y
  const gp = c.g.df(x)
  const fp = c.f.df(u)
  return { u, y, du, dy, rU: du / dx, rY: Math.abs(du) < 1e-12 ? NaN : dy / du, rT: dy / dx, gp, fp, exact: fp * gp }
}

/* ---------- A path across the surface f(x, y) = x² + 2y² ---------- */
export const SURF = { tex: 'x^2 + 2y^2', f: ([x, y]: Vec) => x * x + 2 * y * y, grad: ([x, y]: Vec): Vec => [2 * x, 4 * y] }

export type Path = { id: string; label: string; tex: [string, string]; vtex: [string, string]; p: (t: number) => Vec; v: (t: number) => Vec; t: [number, number]; t0: number }
export const PATHS: Path[] = [
  { id: 'line', label: 'Line', tex: ['t', '0.5 + 0.5t'], vtex: ['1', '0.5'], p: (t) => [t, 0.5 + 0.5 * t], v: () => [1, 0.5], t: [-2.5, 2.5], t0: 1 },
  {
    id: 'circle',
    label: 'Circle',
    tex: ['1.5\\cos t', '1.5\\sin t'],
    vtex: ['-1.5\\sin t', '1.5\\cos t'],
    p: (t) => [1.5 * Math.cos(t), 1.5 * Math.sin(t)],
    v: (t) => [-1.5 * Math.sin(t), 1.5 * Math.cos(t)],
    t: [0, 2 * Math.PI],
    t0: 0.8,
  },
  { id: 'wave', label: 'Wave', tex: ['t', '\\sin 2t'], vtex: ['1', '2\\cos 2t'], p: (t) => [t, Math.sin(2 * t)], v: (t) => [1, 2 * Math.cos(2 * t)], t: [-2.5, 2.5], t0: -1 },
]

/** Multivariable chain rule along a path: df/dt = ∇f(p(t)) · p′(t). */
export function pathRate(path: Path, t: number) {
  const p = path.p(t)
  const v = path.v(t)
  const g = SURF.grad(p)
  return { p, v, g, f: SURF.f(p), rate: g[0] * v[0] + g[1] * v[1] }
}

/** Parameter t of the sampled path point closest to (x, y). */
export function nearestT(path: Path, x: number, y: number, n = 400) {
  let best = path.t[0]
  let bd = Infinity
  for (let i = 0; i <= n; i++) {
    const t = path.t[0] + ((path.t[1] - path.t[0]) * i) / n
    const [px, py] = path.p(t)
    const d = (px - x) ** 2 + (py - y) ** 2
    if (d < bd) {
      bd = d
      best = t
    }
  }
  return best
}

/* ---------- Vector in, vector out: a tiny layer y = tanh(Wx) ---------- */
export const W_LAYER: Mat = [
  [1, -0.6],
  [0.5, 1.2],
]

/** Forward pass of y = tanh(Wx) with both stage Jacobians and their product. */
export function layer(x: Vec, W: Mat = W_LAYER) {
  const u = matvec(W, x)
  const y = u.map(Math.tanh)
  const Jf: Mat = y.map((yi, i) => y.map((_, j) => (i === j ? 1 - yi * yi : 0)))
  return { u, y, Jf, Jg: W, J: matmul(Jf, W) }
}

/** Jacobian by central differences: entry [i][j] = ∂F_i/∂x_j. */
export function jacNum(F: (x: Vec) => Vec, x: Vec, h = 1e-5): Mat {
  const cols = x.map((_, j) => {
    const a = [...x]
    const b = [...x]
    a[j] += h
    b[j] -= h
    const Fa = F(a)
    const Fb = F(b)
    return Fa.map((v, i) => (v - Fb[i]) / (2 * h))
  })
  return cols[0].map((_, i) => cols.map((c) => c[i]))
}
