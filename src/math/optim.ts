// Objective surfaces, numerical differentiation and first-order optimizers.
import type { Vec } from './linalg'

/** Central difference f'(x) ≈ (f(x+h) − f(x−h)) / 2h. Error shrinks like h². */
export const numDeriv = (f: (x: number) => number, x: number, h = 1e-5) => (f(x + h) - f(x - h)) / (2 * h)

export function numGrad(f: (x: Vec) => number, x: Vec, h = 1e-5): Vec {
  return x.map((_, i) => {
    const a = [...x]
    const b = [...x]
    a[i] += h
    b[i] -= h
    return (f(a) - f(b)) / (2 * h)
  })
}

/** Relative error used for gradient checking: |a−b| / max(|a|, |b|, tiny). */
export const relErr = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), 1e-12)

export type Fn1 = { id: string; label: string; tex: string; f: (x: number) => number; df: (x: number) => number; dom: [number, number] }

export const FNS1: Fn1[] = [
  { id: 'sq', label: 'Parabola', tex: 'x^2', f: (x) => x * x, df: (x) => 2 * x, dom: [-3, 3] },
  { id: 'cubic', label: 'Cubic', tex: '\\tfrac{1}{3}x^3 - x', f: (x) => x ** 3 / 3 - x, df: (x) => x * x - 1, dom: [-3, 3] },
  { id: 'sin', label: 'Sine', tex: '\\sin x', f: Math.sin, df: Math.cos, dom: [-4, 4] },
  { id: 'exp', label: 'Exponential', tex: 'e^{x/2}', f: (x) => Math.exp(x / 2), df: (x) => Math.exp(x / 2) / 2, dom: [-3, 3] },
  { id: 'abs', label: 'Absolute value', tex: '|x|', f: Math.abs, df: (x) => Math.sign(x), dom: [-3, 3] },
]

export type Surface = {
  id: string
  label: string
  tex: string
  f: (p: Vec) => number
  grad: (p: Vec) => Vec
  dom: [number, number, number, number] // xmin xmax ymin ymax
  start: Vec
  note: string
}

export const SURFACES: Surface[] = [
  {
    id: 'bowl',
    label: 'Round bowl',
    tex: 'x^2 + y^2',
    f: ([x, y]) => x * x + y * y,
    grad: ([x, y]) => [2 * x, 2 * y],
    dom: [-3, 3, -3, 3],
    start: [2.4, 1.8],
    note: 'Convex and perfectly conditioned. The gradient points straight away from the minimum.',
  },
  {
    id: 'ravine',
    label: 'Narrow valley',
    tex: '0.5x^2 + 5y^2',
    f: ([x, y]) => 0.5 * x * x + 5 * y * y,
    grad: ([x, y]) => [x, 10 * y],
    dom: [-3, 3, -3, 3],
    start: [-2.6, 1.2],
    note: 'Curvature differs 10× between directions (ill-conditioned). Plain gradient descent zig-zags.',
  },
  {
    id: 'rosen',
    label: 'Rosenbrock',
    tex: '(1-x)^2 + 10(y-x^2)^2',
    f: ([x, y]) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: ([x, y]) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)],
    dom: [-2, 2, -1, 3],
    start: [-1.5, 2.2],
    note: 'A curved banana-shaped valley. Easy to find the valley, slow to travel along it.',
  },
  {
    id: 'saddle',
    label: 'Saddle',
    tex: 'x^2 - y^2 + 0.1y^4',
    f: ([x, y]) => x * x - y * y + 0.1 * y ** 4,
    grad: ([x, y]) => [2 * x, -2 * y + 0.4 * y ** 3],
    dom: [-3, 3, -3.4, 3.4],
    start: [2.5, 0.02],
    note: 'The origin is a saddle point: a minimum along x, a maximum along y. Start near y = 0 and watch it stall.',
  },
  {
    id: 'twomin',
    label: 'Two valleys',
    tex: '(x^2-1)^2 + 0.5y^2 + 0.3x',
    f: ([x, y]) => (x * x - 1) ** 2 + 0.5 * y * y + 0.3 * x,
    grad: ([x, y]) => [4 * x * (x * x - 1) + 0.3, y],
    dom: [-2, 2, -2, 2],
    start: [1.6, 1.5],
    note: 'Non-convex: one local and one global minimum. Where you start decides where you end.',
  },
]

export type OptKind = 'gd' | 'momentum' | 'rmsprop' | 'adam'
export type OptConfig = { kind: OptKind; lr: number; beta1?: number; beta2?: number; eps?: number }
export type OptState = { x: Vec; v: Vec; s: Vec; t: number }

export const initOpt = (x: Vec): OptState => ({ x: [...x], v: x.map(() => 0), s: x.map(() => 0), t: 0 })

/**
 * One optimizer update. Pure: returns a new state.
 *  gd:        x ← x − η g
 *  momentum:  v ← β v + g;           x ← x − η v
 *  rmsprop:   s ← β₂ s + (1−β₂) g²;  x ← x − η g / (√s + ε)
 *  adam:      m, s as above with bias correction m̂ = m/(1−β₁ᵗ), ŝ = s/(1−β₂ᵗ)
 */
export function optStep(st: OptState, g: Vec, c: OptConfig): OptState {
  const b1 = c.beta1 ?? 0.9
  const b2 = c.beta2 ?? 0.999
  const eps = c.eps ?? 1e-8
  const t = st.t + 1
  switch (c.kind) {
    case 'gd':
      return { ...st, t, x: st.x.map((xi, i) => xi - c.lr * g[i]) }
    case 'momentum': {
      const v = st.v.map((vi, i) => b1 * vi + g[i])
      return { ...st, t, v, x: st.x.map((xi, i) => xi - c.lr * v[i]) }
    }
    case 'rmsprop': {
      const s = st.s.map((si, i) => (c.beta2 ?? 0.9) * si + (1 - (c.beta2 ?? 0.9)) * g[i] * g[i])
      return { ...st, t, s, x: st.x.map((xi, i) => xi - (c.lr * g[i]) / (Math.sqrt(s[i]) + eps)) }
    }
    case 'adam': {
      const v = st.v.map((vi, i) => b1 * vi + (1 - b1) * g[i])
      const s = st.s.map((si, i) => b2 * si + (1 - b2) * g[i] * g[i])
      const c1 = 1 - b1 ** t
      const c2 = 1 - b2 ** t
      return { t, v, s, x: st.x.map((xi, i) => xi - (c.lr * (v[i] / c1)) / (Math.sqrt(s[i] / c2) + eps)) }
    }
  }
}

/** Run n steps and return the full path, stopping early if values blow up. */
export function optimize(surf: Pick<Surface, 'grad'>, start: Vec, c: OptConfig, n: number): Vec[] {
  let st = initOpt(start)
  const path = [st.x]
  for (let i = 0; i < n; i++) {
    st = optStep(st, surf.grad(st.x), c)
    path.push(st.x)
    if (!st.x.every((v) => isFinite(v) && Math.abs(v) < 1e6)) break
  }
  return path
}
