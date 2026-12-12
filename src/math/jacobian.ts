// Jacobians of 2D warps (local linear maps, area scaling) and Hessians of surfaces (local curvature).
import { det2, eigSym2, matmul, type Mat, type Vec } from './linalg'
import { sigmoid } from './ml'

export type Box = [number, number, number, number] // xmin xmax ymin ymax

export type Warp = { id: string; label: string; tex: string; F: (p: Vec) => Vec; J: (p: Vec) => Mat; dom: Box; step: [number, number]; p0: Vec; h0: number; note: string }

const SWIRL_K = 1.8
const SP_A: Mat = [
  [1, 0.6],
  [-0.4, 1],
]
const SP_B: Vec = [0.3, 0]
const softplus = (z: number) => (z > 30 ? z : Math.log1p(Math.exp(z)))

export const WARPS: Warp[] = [
  {
    id: 'polar',
    label: 'Polar',
    tex: '\\begin{pmatrix} x\\cos y \\\\ x\\sin y\\end{pmatrix}',
    F: ([x, y]) => [x * Math.cos(y), x * Math.sin(y)],
    J: ([x, y]) => [
      [Math.cos(y), -x * Math.sin(y)],
      [Math.sin(y), x * Math.cos(y)],
    ],
    dom: [0.2, 3, -2.2, 2.2],
    step: [0.2, 0.275],
    p0: [2, 0.5],
    h0: 0.3,
    note: 'x acts as a radius and y as an angle. Cells far from the centre grow; cells near it shrink. det J = x exactly.',
  },
  {
    id: 'swirl',
    label: 'Swirl',
    tex: 'R\\big(1.8\\,e^{-\\|\\mathbf p\\|^2/2}\\big)\\,\\mathbf p',
    F: (p) => {
      const t = SWIRL_K * Math.exp(-(p[0] ** 2 + p[1] ** 2) / 2)
      const [c, s] = [Math.cos(t), Math.sin(t)]
      return [c * p[0] - s * p[1], s * p[0] + c * p[1]]
    },
    J: (p) => {
      const t = SWIRL_K * Math.exp(-(p[0] ** 2 + p[1] ** 2) / 2)
      const [c, s] = [Math.cos(t), Math.sin(t)]
      const perp = [-p[1], p[0]]
      // J = R(θ)(I − θ p⊥ pᵀ), because ∂θ/∂p = −θ p and dR/dθ p = R p⊥
      const M: Mat = [
        [1 - t * perp[0] * p[0], -t * perp[0] * p[1]],
        [-t * perp[1] * p[0], 1 - t * perp[1] * p[1]],
      ]
      return matmul(
        [
          [c, -s],
          [s, c],
        ],
        M,
      )
    },
    dom: [-2.5, 2.5, -2.5, 2.5],
    step: [0.25, 0.25],
    p0: [0.9, 0.3],
    h0: 0.35,
    note: 'Each point is rotated by an angle that fades with distance from the centre. Squares shear and twist, yet det J = 1 everywhere: no area is gained or lost.',
  },
  {
    id: 'softplus',
    label: 'Softplus layer',
    tex: '\\operatorname{softplus}(A\\mathbf p + \\mathbf b)',
    F: (p) => [softplus(SP_A[0][0] * p[0] + SP_A[0][1] * p[1] + SP_B[0]), softplus(SP_A[1][0] * p[0] + SP_A[1][1] * p[1] + SP_B[1])],
    J: (p) => {
      const z = [SP_A[0][0] * p[0] + SP_A[0][1] * p[1] + SP_B[0], SP_A[1][0] * p[0] + SP_A[1][1] * p[1] + SP_B[1]]
      return SP_A.map((r, i) => r.map((a) => sigmoid(z[i]) * a))
    },
    dom: [-3, 3, -3, 3],
    step: [0.3, 0.3],
    p0: [0.5, 0.8],
    h0: 0.4,
    note: 'A neural layer: a linear map, then softplus on each output. Where an input to softplus is very negative, its slope is near 0 and that direction gets crushed flat.',
  },
]

/** The warp partway between identity (s = 0) and the full warp (s = 1), with its Jacobian. */
export function blend(w: Warp, s: number) {
  const F = (p: Vec): Vec => {
    const q = w.F(p)
    return [(1 - s) * p[0] + s * q[0], (1 - s) * p[1] + s * q[1]]
  }
  const J = (p: Vec): Mat => {
    const A = w.J(p)
    return [
      [1 - s + s * A[0][0], s * A[0][1]],
      [s * A[1][0], 1 - s + s * A[1][1]],
    ]
  }
  return { F, J }
}

/** Signed polygon area (shoelace formula); positive when the vertices run anticlockwise. */
export function polyArea(pts: Vec[]) {
  let a = 0
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i]
    const [x2, y2] = pts[(i + 1) % pts.length]
    a += x1 * y2 - x2 * y1
  }
  return a / 2
}

/** Boundary of the square [p, p + h]², anticlockwise, n points per side. */
export function squareBoundary(p: Vec, h: number, n = 16): Vec[] {
  const out: Vec[] = []
  const corners: Vec[] = [
    [0, 0],
    [h, 0],
    [h, h],
    [0, h],
  ]
  for (let k = 0; k < 4; k++) {
    const a = corners[k]
    const b = corners[(k + 1) % 4]
    for (let i = 0; i < n; i++) out.push([p[0] + a[0] + ((b[0] - a[0]) * i) / n, p[1] + a[1] + ((b[1] - a[1]) * i) / n])
  }
  return out
}

/** How far the true image of the square strays from J's parallelogram, relative to the patch size. */
export function mismatch(F: (p: Vec) => Vec, J: Mat, p: Vec, h: number) {
  const Fp = F(p)
  const size = h * Math.max(Math.hypot(J[0][0], J[1][0]), Math.hypot(J[0][1], J[1][1]), 1e-9)
  let worst = 0
  for (const q of squareBoundary(p, h, 12)) {
    const a = F(q)
    const d = [q[0] - p[0], q[1] - p[1]]
    const lin = [Fp[0] + J[0][0] * d[0] + J[0][1] * d[1], Fp[1] + J[1][0] * d[0] + J[1][1] * d[1]]
    worst = Math.max(worst, Math.hypot(a[0] - lin[0], a[1] - lin[1]))
  }
  return worst / size
}

/** Grid lines of the input box, each sampled finely and pushed through F. */
export function gridLines(dom: Box, step: [number, number], F: (p: Vec) => Vec, n = 120): Vec[][] {
  const [x0, x1, y0, y1] = dom
  const lines: Vec[][] = []
  const xs = Math.round((x1 - x0) / step[0])
  const ys = Math.round((y1 - y0) / step[1])
  for (let i = 0; i <= xs; i++) lines.push(Array.from({ length: n + 1 }, (_, k) => F([x0 + i * step[0], y0 + ((y1 - y0) * k) / n])))
  for (let j = 0; j <= ys; j++) lines.push(Array.from({ length: n + 1 }, (_, k) => F([x0 + ((x1 - x0) * k) / n, y0 + j * step[1]])))
  return lines
}

/** Every grid cell's image (as a quad) and how much its area was scaled. */
export function cellScales(dom: Box, step: [number, number], F: (p: Vec) => Vec) {
  const [x0, x1, y0, y1] = dom
  const xs = Math.round((x1 - x0) / step[0])
  const ys = Math.round((y1 - y0) / step[1])
  const out: { quad: Vec[]; ratio: number }[] = []
  for (let i = 0; i < xs; i++)
    for (let j = 0; j < ys; j++) {
      const a = [x0 + i * step[0], y0 + j * step[1]]
      const quad = [a, [a[0] + step[0], a[1]], [a[0] + step[0], a[1] + step[1]], [a[0], a[1] + step[1]]].map(F)
      out.push({ quad, ratio: polyArea(quad) / (step[0] * step[1]) })
    }
  return out
}

/** Bounding box of a set of points, padded by a fraction of its size. */
export function bbox(pts: Vec[], pad = 0.08): Box {
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const [a, b, c, d] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const m = Math.max(b - a, d - c) * pad
  return [a - m, b + m, c - m, d + m]
}

export const detJ = (J: Mat) => det2(J)

/* ---------- Hessians ---------- */
export type HSurf = { id: string; label: string; tex: string; f: (p: Vec) => number; grad: (p: Vec) => Vec; hess: (p: Vec) => Mat; dom: Box; p0: Vec; levels: number[] }

const range = (a: number, b: number, k: number) => Array.from({ length: k }, (_, i) => a + ((b - a) * i) / (k - 1))

export const HSURFS: HSurf[] = [
  {
    id: 'egg',
    label: 'Egg crate',
    tex: '\\sin x\\cos y',
    f: ([x, y]) => Math.sin(x) * Math.cos(y),
    grad: ([x, y]) => [Math.cos(x) * Math.cos(y), -Math.sin(x) * Math.sin(y)],
    hess: ([x, y]) => [
      [-Math.sin(x) * Math.cos(y), -Math.cos(x) * Math.sin(y)],
      [-Math.cos(x) * Math.sin(y), -Math.sin(x) * Math.cos(y)],
    ],
    dom: [-3.3, 3.3, -3.3, 3.3],
    p0: [-1.2, 0.4],
    levels: range(-0.9, 0.9, 13),
  },
  {
    id: 'valleys',
    label: 'Two valleys',
    tex: '(x^2-1)^2 + 0.5y^2 + 0.3x',
    f: ([x, y]) => (x * x - 1) ** 2 + 0.5 * y * y + 0.3 * x,
    grad: ([x, y]) => [4 * x * (x * x - 1) + 0.3, y],
    hess: ([x]) => [
      [12 * x * x - 4, 0],
      [0, 1],
    ],
    dom: [-2, 2, -2, 2],
    p0: [0.1, 0.6],
    levels: [-0.25, -0.1, 0.05, 0.2, 0.4, 0.7, 1, 1.5, 2, 3, 4, 6],
  },
  {
    id: 'quad',
    label: 'x² + 3xy + y²',
    tex: 'x^2 + 3xy + y^2',
    f: ([x, y]) => x * x + 3 * x * y + y * y,
    grad: ([x, y]) => [2 * x + 3 * y, 3 * x + 2 * y],
    hess: () => [
      [2, 3],
      [3, 2],
    ],
    dom: [-3, 3, -3, 3],
    p0: [0, 0],
    levels: range(-12, 12, 17),
  },
]

export type Kind = 'bowl' | 'cap' | 'saddle' | 'flat'
/** Eigen-decomposition of a symmetric Hessian plus the shape it describes. */
export function classify(H: Mat, tol = 0.05) {
  const { values, vectors } = eigSym2(H)
  const [l1, l2] = values
  const kind: Kind = Math.abs(l1) < tol || Math.abs(l2) < tol ? 'flat' : l1 > 0 && l2 > 0 ? 'bowl' : l1 < 0 && l2 < 0 ? 'cap' : 'saddle'
  return { l1, l2, v1: vectors[0], v2: vectors[1], kind }
}

/** Second-order model q(p + d) = f(p) + ∇f·d + ½ dᵀHd, as a function of the absolute point. */
export function quadModel(S: HSurf, p: Vec) {
  const f0 = S.f(p)
  const g = S.grad(p)
  const H = S.hess(p)
  return (q: Vec) => {
    const d = [q[0] - p[0], q[1] - p[1]]
    return f0 + g[0] * d[0] + g[1] * d[1] + 0.5 * (H[0][0] * d[0] * d[0] + 2 * H[0][1] * d[0] * d[1] + H[1][1] * d[1] * d[1])
  }
}

/** Hessian by central differences of the gradient. */
export function hessNum(f: (p: Vec) => number, p: Vec, h = 1e-4): Mat {
  const fd = (i: number, j: number) => {
    const e = (k: number, s: number): Vec => p.map((v, m) => v + (m === k ? s * h : 0))
    const add = (a: Vec, k: number, s: number): Vec => a.map((v, m) => v + (m === k ? s * h : 0))
    return (f(add(e(i, 1), j, 1)) - f(add(e(i, 1), j, -1)) - f(add(e(i, -1), j, 1)) + f(add(e(i, -1), j, -1))) / (4 * h * h)
  }
  return [
    [fd(0, 0), fd(0, 1)],
    [fd(1, 0), fd(1, 1)],
  ]
}
