// Finite-difference gradient checking on a one-weight neuron, in float64 or simulated float32.
import { relErr } from './optim'

export type Prec = 'f64' | 'f32'
export type Bug = 'none' | 'half' | 'sigma' | 'chain' | 'approx'

/** The model: one input x, bias b, target y, sigmoid output, half squared error. L(w) = ½(σ(wx + b) − y)². */
export const NEURON = { x: 3, b: -1, y: 1 }

/** Machine epsilon: the gap between 1 and the next representable number. */
export const EPS: Record<Prec, number> = { f64: 2 ** -52, f32: 2 ** -23 }

/** The loss, with every intermediate rounded to the chosen precision. */
export function lossFn(prec: Prec) {
  const r = prec === 'f32' ? Math.fround : (v: number) => v
  const { x, b, y } = NEURON
  return (w: number) => {
    const z = r(r(r(w) * x) + b)
    const s = r(1 / r(1 + r(Math.exp(-z))))
    const e = r(s - y)
    return r(r(0.5 * e) * e)
  }
}

const sig = (z: number) => 1 / (1 + Math.exp(-z))

/** The hand-derived gradient dL/dw = (σ − y)·σ(1 − σ)·x, optionally with a classic mistake injected. */
export function analyticGrad(w: number, bug: Bug = 'none') {
  const { x, b, y } = NEURON
  const z = w * x + b
  const s = sig(z)
  switch (bug) {
    case 'half': // differentiated ½e² as e² (forgot the ½ cancels the 2)
      return 2 * (s - y) * s * (1 - s) * x
    case 'sigma': // used σ(z) where σ′(z) = σ(1 − σ) was needed
      return (s - y) * s * x
    case 'chain': // forgot the inner derivative dz/dw = x
      return (s - y) * s * (1 - s)
    case 'approx': // replaced σ′(z) by its Taylor approximation 1/4 − z²/16
      return (s - y) * (0.25 - (z * z) / 16) * x
    default:
      return (s - y) * s * (1 - s) * x
  }
}

/** Forward difference [f(w + h) − f(w)] / h, evaluated in the chosen precision. */
export function forwardDiff(f: (w: number) => number, w: number, h: number, prec: Prec = 'f64') {
  const r = prec === 'f32' ? Math.fround : (v: number) => v
  const wp = r(w + h)
  return r(f(wp) - f(r(w))) / (wp - r(w) || h)
}

/** Central difference [f(w + h) − f(w − h)] / 2h, evaluated in the chosen precision. */
export function centralDiff(f: (w: number) => number, w: number, h: number, prec: Prec = 'f64') {
  const r = prec === 'f32' ? Math.fround : (v: number) => v
  const wp = r(w + h)
  const wm = r(w - h)
  return r(f(wp) - f(wm)) / (wp - wm || 2 * h)
}

/** Relative error |a − b| / max(|a|, |b|): scale-free, so one threshold works for big and small gradients. */
export { relErr }

/** Verdict thresholds commonly used for float64 gradient checks. */
export function verdict(e: number): 'pass' | 'warn' | 'fail' {
  return e < 1e-7 ? 'pass' : e < 1e-4 ? 'warn' : 'fail'
}

/** Relative error of both difference formulas against a reference gradient, for h = 10^lo … 10^hi. */
export function sweep(w: number, ref: number, prec: Prec, lo = -12, hi = 0, n = 241) {
  const f = lossFn(prec)
  const out: { lh: number; fwd: number; ctr: number }[] = []
  for (let i = 0; i < n; i++) {
    const lh = lo + ((hi - lo) * i) / (n - 1)
    const h = 10 ** lh
    out.push({ lh, fwd: relErr(forwardDiff(f, w, h, prec), ref), ctr: relErr(centralDiff(f, w, h, prec), ref) })
  }
  return out
}

/** Error models: truncation (forward ∝ h, central ∝ h²) and rounding (∝ ε/h), as relative errors. */
export function errorModel(w: number, prec: Prec) {
  const f = lossFn('f64')
  const g = analyticGrad(w)
  const h2 = 1e-4
  const f2 = (f(w + h2) - 2 * f(w) + f(w - h2)) / (h2 * h2)
  const h3 = 1e-3
  const f3 = (f(w + 2 * h3) - 2 * f(w + h3) + 2 * f(w - h3) - f(w - 2 * h3)) / (2 * h3 ** 3)
  const ag = Math.abs(g) || 1e-12
  return {
    fwdTrunc: (h: number) => (Math.abs(f2) * h) / 2 / ag,
    ctrTrunc: (h: number) => (Math.abs(f3) * h * h) / 6 / ag,
    round: (h: number) => (EPS[prec] * Math.abs(f(w))) / h / ag,
  }
}

/** Number of leading significant digits two numbers share (as printed with `digits` significant figures). */
export function sharedDigits(a: number, b: number, digits: number) {
  const sa = a.toExponential(digits - 1)
  const sb = b.toExponential(digits - 1)
  if (sa.slice(sa.indexOf('e')) !== sb.slice(sb.indexOf('e'))) return 0
  const da = sa.replace(/[-.]|e.*$/g, '')
  const db = sb.replace(/[-.]|e.*$/g, '')
  let k = 0
  while (k < da.length && da[k] === db[k]) k++
  return k
}
