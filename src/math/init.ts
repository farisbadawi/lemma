// Signal propagation through a deep MLP at initialization: activation statistics and per-layer gradient norms.
import { mulberry32, randn } from './prob'

export type InitAct = 'tanh' | 'relu'

const F: Record<InitAct, { f: (z: number) => number; df: (z: number) => number }> = {
  tanh: { f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
}

/** Recommended gain g, where weights are drawn with standard deviation g/√n: Xavier (g = 1) for tanh, He (g = √2) for ReLU. */
export const XAVIER = 1
export const HE = Math.SQRT2

/** Per-layer multiplier of the activation second moment predicted by the variance argument: g² (tanh near 0) or g²/2 (ReLU). */
export const layerFactor = (act: InitAct, gain: number) => (act === 'relu' ? gain * gain / 2 : gain * gain)

/** Seeded raw material for a network: unit-variance weight entries, inputs, and upstream gradients. Scaled later by the gain. */
export type Base = { width: number; batch: number; maxDepth: number; W: Float64Array[]; X: Float64Array; G: Float64Array }
export function makeBase(maxDepth: number, width: number, batch: number, seed = 1): Base {
  const r = mulberry32(seed)
  const W = Array.from({ length: maxDepth }, () => Float64Array.from({ length: width * width }, () => randn(r)))
  const X = Float64Array.from({ length: batch * width }, () => randn(r))
  const G = Float64Array.from({ length: batch * width }, () => randn(r))
  return { width, batch, maxDepth, W, X, G }
}

export type DeepStats = {
  std: number[] // spread of each layer's activations a_l
  rms: number[] // root mean square of each layer's activations
  frac: number[] // tanh: share with |a| > 0.99 (saturated); ReLU: share exactly 0 (inactive)
  hist: number[][] // fractions of a_l in `bins` bins over [lo, hi] (ReLU leaves out exact zeros)
  over: number[] // share of a_l above hi
  gradNorm: number[] // ‖∂L/∂W_l‖ (Frobenius) for each layer
  backNorm: number[] // ‖∂L/∂z_l‖: the size of the gradient signal arriving at layer l on its way back
  lo: number
  hi: number
}

/**
 * Forward a batch through `depth` layers z_l = a_{l−1} W_l, a_l = φ(z_l), with W_l entries ~ N(0, gain²/n),
 * then backpropagate the loss L = (1/B) Σ_b g_b · a_L[b] (g_b fixed random directions) to get every ∂L/∂W_l.
 */
export function deepRun(base: Base, depth: number, act: InitAct, gain: number, bins = 28, grads?: Float64Array[]): DeepStats {
  const { width: n, batch: B } = base
  const s = gain / Math.sqrt(n)
  const { f, df } = F[act]
  const lo = act === 'tanh' ? -1 : 0
  const hi = act === 'tanh' ? 1 : 4
  const as: Float64Array[] = [base.X]
  const zs: Float64Array[] = []
  const std: number[] = []
  const rms: number[] = []
  const frac: number[] = []
  const hist: number[][] = []
  const over: number[] = []
  for (let l = 0; l < depth; l++) {
    const a = as[l]
    const W = base.W[l]
    const z = new Float64Array(B * n)
    for (let b = 0; b < B; b++)
      for (let i = 0; i < n; i++) {
        const ai = a[b * n + i] * s
        if (ai === 0) continue
        const row = i * n
        const zb = b * n
        for (let j = 0; j < n; j++) z[zb + j] += ai * W[row + j]
      }
    const out = z.map(f)
    zs.push(z)
    as.push(out)
    let sum = 0
    let sq = 0
    let cnt = 0
    let ov = 0
    const h = new Array(bins).fill(0)
    for (const v of out) {
      sum += v
      sq += v * v
      if (act === 'tanh' ? Math.abs(v) > 0.99 : v === 0) cnt++
      if (act === 'relu' && v === 0) continue
      if (v > hi) ov++
      else h[Math.min(bins - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * bins)))]++
    }
    const N = out.length
    const mean = sum / N
    std.push(Math.sqrt(Math.max(0, sq / N - mean * mean)))
    rms.push(Math.sqrt(sq / N))
    frac.push(cnt / N)
    hist.push(h.map((c) => c / N))
    over.push(ov / N)
  }
  // Backward pass.
  const gradNorm = new Array(depth).fill(0)
  const backNorm = new Array(depth).fill(0)
  let da = base.G.map((g) => g / B)
  for (let l = depth - 1; l >= 0; l--) {
    const z = zs[l]
    const dz = da.map((v, k) => v * df(z[k]))
    backNorm[l] = Math.sqrt(dz.reduce((t, v) => t + v * v, 0))
    const aPrev = as[l]
    const W = base.W[l]
    // ∂L/∂W_l[i][j] = Σ_b a_{l−1}[b,i] · ∂L/∂z_l[b,j], with W_l the actual (scaled) weights.
    const gW = new Float64Array(n * n)
    let g2 = 0
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let acc = 0
        for (let b = 0; b < B; b++) acc += aPrev[b * n + i] * dz[b * n + j]
        gW[i * n + j] = acc
        g2 += acc * acc
      }
    if (grads) grads[l] = gW
    gradNorm[l] = Math.sqrt(g2)
    if (l > 0) {
      const next = new Float64Array(B * n)
      for (let b = 0; b < B; b++)
        for (let i = 0; i < n; i++) {
          let acc = 0
          const row = i * n
          for (let j = 0; j < n; j++) acc += dz[b * n + j] * W[row + j]
          next[b * n + i] = acc * s
        }
      da = next
    }
  }
  return { std, rms, frac, hist, over, gradNorm, backNorm, lo, hi }
}

/** The loss L = (1/B) Σ_b g_b · a_L[b] used for the backward pass (for finite-difference checks). */
export function lossOf(base: Base, depth: number, act: InitAct, gain: number) {
  const { width: n, batch: B } = base
  const s = gain / Math.sqrt(n)
  let a = base.X
  for (let l = 0; l < depth; l++) {
    const z = new Float64Array(B * n)
    for (let b = 0; b < B; b++)
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) z[b * n + j] += a[b * n + i] * s * base.W[l][i * n + j]
    a = z.map(F[act].f)
  }
  let L = 0
  for (let k = 0; k < a.length; k++) L += base.G[k] * a[k]
  return L / B
}

/* ---------- One neuron: Var(z) = n·Var(w)·Var(x) ---------- */

export const NEURON_DRAWS = 1500
export const NEURON_MAXN = 256
let prefix: Float64Array | null = null
/** Prefix sums P[s][k] = Σ_{i<k} w_i x_i of unit-variance products for each draw s, so any n is instant. */
export function neuronPrefix() {
  if (prefix) return prefix
  const r = mulberry32(5)
  const K = NEURON_MAXN + 1
  prefix = new Float64Array(NEURON_DRAWS * K)
  for (let s = 0; s < NEURON_DRAWS; s++) {
    let acc = 0
    for (let k = 1; k < K; k++) {
      acc += randn(r) * randn(r)
      prefix[s * K + k] = acc
    }
  }
  return prefix
}
/** Draws of z = Σ_{i=1}^{n} w_i x_i with w ~ N(0, σw²) and x ~ N(0, σx²). */
export function neuronDraws(n: number, sw: number, sx: number) {
  const P = neuronPrefix()
  const K = NEURON_MAXN + 1
  return Array.from({ length: NEURON_DRAWS }, (_, s) => sw * sx * P[s * K + n])
}
export const variance = (xs: ArrayLike<number>) => {
  let m = 0
  for (let i = 0; i < xs.length; i++) m += xs[i]
  m /= xs.length
  let v = 0
  for (let i = 0; i < xs.length; i++) v += (xs[i] - m) ** 2
  return v / xs.length
}
