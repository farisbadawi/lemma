// Activation functions, their derivatives, and what they do to a whole distribution of inputs.
import { sigmoid } from './ml'
import { mulberry32, randn } from './prob'

export type ActId = 'relu' | 'leaky' | 'tanh' | 'sigmoid' | 'gelu' | 'silu'
export const ACT_IDS: ActId[] = ['relu', 'leaky', 'tanh', 'sigmoid', 'gelu', 'silu']

/** Slope of leaky ReLU for z < 0. PyTorch defaults to 0.01; 0.1 keeps the slope visible in the figures. */
export const LEAK = 0.1
/** A gradient factor with |f'(z)| below this counts as "near zero": the unit passes back under 5% of the signal. */
export const TAU = 0.05

/** Error function, Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7). */
export function erf(x: number) {
  const s = x < 0 ? -1 : 1
  const a = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * a)
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)
  return s * y
}
/** Standard normal cumulative distribution Φ(z) = P(Z ≤ z) and density φ(z). */
export const Phi = (z: number) => 0.5 * (1 + erf(z / Math.SQRT2))
export const phi = (z: number) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)

export type ActDef = { name: string; f: (z: number) => number; df: (z: number) => number; tex: string; dtex: string }

export const ACTS: Record<ActId, ActDef> = {
  relu: {
    name: 'ReLU',
    f: (z) => Math.max(0, z),
    df: (z) => (z > 0 ? 1 : 0), // undefined at exactly 0; frameworks use 0
    tex: 'f(z)=\\max(0,\\,z)',
    dtex: "f'(z)=\\begin{cases}1 & z>0\\\\ 0 & z<0\\end{cases}",
  },
  leaky: {
    name: 'Leaky ReLU',
    f: (z) => (z > 0 ? z : LEAK * z),
    df: (z) => (z > 0 ? 1 : LEAK),
    tex: `f(z)=\\begin{cases}z & z>0\\\\ ${LEAK}\\,z & z\\le 0\\end{cases}`,
    dtex: `f'(z)=\\begin{cases}1 & z>0\\\\ ${LEAK} & z<0\\end{cases}`,
  },
  tanh: {
    name: 'tanh',
    f: Math.tanh,
    df: (z) => 1 - Math.tanh(z) ** 2,
    tex: 'f(z)=\\tanh z=\\dfrac{e^{z}-e^{-z}}{e^{z}+e^{-z}}',
    dtex: "f'(z)=1-\\tanh^2 z",
  },
  sigmoid: {
    name: 'Sigmoid',
    f: sigmoid,
    df: (z) => sigmoid(z) * (1 - sigmoid(z)),
    tex: 'f(z)=\\sigma(z)=\\dfrac{1}{1+e^{-z}}',
    dtex: "f'(z)=\\sigma(z)\\,\\bigl(1-\\sigma(z)\\bigr)",
  },
  gelu: {
    name: 'GELU',
    f: (z) => z * Phi(z),
    df: (z) => Phi(z) + z * phi(z),
    tex: 'f(z)=z\\,\\Phi(z)',
    dtex: "f'(z)=\\Phi(z)+z\\,\\varphi(z)",
  },
  silu: {
    name: 'SiLU',
    f: (z) => z * sigmoid(z),
    df: (z) => sigmoid(z) * (1 + z * (1 - sigmoid(z))),
    tex: 'f(z)=z\\,\\sigma(z)',
    dtex: "f'(z)=\\sigma(z)\\,\\bigl(1+z\\,(1-\\sigma(z))\\bigr)",
  },
}

/** Blend between the identity and an activation: (1 − t) z + t f(z). t = 0 is a purely linear unit. */
export const blend = (id: ActId, t: number) => (z: number) => (1 - t) * z + t * ACTS[id].f(z)

/** Intervals of [lo, hi] where |f'(z)| < tau (the "saturating" or "dead" regions). Edges refined by bisection. */
export function lowGradIntervals(df: (z: number) => number, lo: number, hi: number, tau = TAU, n = 800): [number, number][] {
  const low = (z: number) => Math.abs(df(z)) < tau
  const edge = (a: number, b: number) => {
    const la = low(a)
    for (let k = 0; k < 40; k++) {
      const m = (a + b) / 2
      if (low(m) === la) a = m
      else b = m
    }
    return (a + b) / 2
  }
  const out: [number, number][] = []
  let start: number | null = low(lo) ? lo : null
  let prev = lo
  for (let i = 1; i <= n; i++) {
    const z = lo + ((hi - lo) * i) / n
    const l = low(z)
    if (l && start === null) start = edge(prev, z)
    if (!l && start !== null) {
      out.push([start, edge(prev, z)])
      start = null
    }
    prev = z
  }
  if (start !== null) out.push([start, hi])
  return out
}

/** n standard normal draws from a fixed seed. Scaled later as μ + σ·ε so sliders move the same points. */
export function gaussSamples(n: number, seed = 11) {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => randn(r))
}

/** Counts of xs in `bins` equal-width bins over [lo, hi]. Values outside are not counted. */
export function histogram(xs: number[], lo: number, hi: number, bins: number) {
  const counts = new Array(bins).fill(0)
  const w = (hi - lo) / bins
  for (const x of xs) {
    if (x < lo || x > hi) continue
    counts[Math.min(bins - 1, Math.floor((x - lo) / w))]++
  }
  return { counts, width: w }
}

/** Push z = μ + σ·ε through activation `id`. Returns inputs, outputs and the gradient statistics. */
export function pushThrough(id: ActId, mu: number, sd: number, eps: number[], tau = TAU) {
  const A = ACTS[id]
  const z = eps.map((e) => mu + sd * e)
  const a = z.map(A.f)
  const g = z.map(A.df)
  const n = z.length
  const low = g.filter((v) => Math.abs(v) < tau).length
  const meanOut = a.reduce((s, v) => s + v, 0) / n
  const sdOut = Math.sqrt(a.reduce((s, v) => s + (v - meanOut) ** 2, 0) / n)
  return { z, a, low, fracLow: low / n, meanGrad: g.reduce((s, v) => s + v, 0) / n, meanOut, sdOut }
}

/* ---------- A two-unit network for the decision-boundary figure ---------- */

/** Hidden units h₁ = φ(x₁ + x₂), h₂ = φ(x₂ − x₁); output g = h₁ + h₂ + c. Class is the sign of g. */
export const BEND_W = [
  [1, 1],
  [-1, 1],
]
export function bendNet(phiFn: (z: number) => number, c: number, x1: number, x2: number) {
  const z1 = BEND_W[0][0] * x1 + BEND_W[0][1] * x2
  const z2 = BEND_W[1][0] * x1 + BEND_W[1][1] * x2
  const h1 = phiFn(z1)
  const h2 = phiFn(z2)
  return { z1, z2, h1, h2, g: h1 + h2 + c }
}
