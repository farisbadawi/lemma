// Linear and small nonlinear autoencoders on 2D points, with a 1D bottleneck. Hand-written backprop and Adam.
import { mulberry32, randn } from './prob'

export type Curve = 'arc' | 'wave' | 'line'
export type AEKind = 'linear' | 'nonlinear'
export type Vec2 = [number, number]

/** Seeded points along a curve, plus a little noise across it. Also returns the curve parameter t of each point. */
export function curveData(curve: Curve, n = 60, seed = 4, noise = 0.06): { X: Vec2[]; t: number[] } {
  const r = mulberry32(seed)
  const X: Vec2[] = []
  const t: number[] = []
  for (let i = 0; i < n; i++) {
    const u = i / (n - 1)
    let p: Vec2
    if (curve === 'arc') {
      const th = Math.PI * (-0.15 + 1.3 * u)
      p = [1.7 * Math.cos(th), 1.7 * Math.sin(th) - 0.7]
    } else if (curve === 'wave') {
      const x = -2.2 + 4.4 * u
      p = [x, 1.0 * Math.sin(1.5 * x)]
    } else {
      const s = -2.2 + 4.4 * u
      p = [s * 0.89, s * 0.45]
    }
    X.push([p[0] + randn(r) * noise, p[1] + randn(r) * noise])
    t.push(u)
  }
  return { X, t }
}

/**
 * Parameters live in one flat array so a single Adam routine can train either model.
 *  nonlinear (H hidden units each side):  z = w₂·tanh(W₁x + b₁) + b₂,   x̂ = V₂ tanh(v₁ z + c₁) + c₂
 *    layout: W₁ (H×2) | b₁ (H) | w₂ (H) | b₂ | v₁ (H) | c₁ (H) | V₂ (2×H) | c₂ (2)
 *  linear:  z = e·x + b_e,   x̂ = d z + b_d      layout: e (2) | b_e | d (2) | b_d (2)
 */
export type AE = { kind: AEKind; H: number; p: number[] }

export const paramCount = (kind: AEKind, H: number) => (kind === 'linear' ? 7 : 2 * H + H + H + 1 + H + H + 2 * H + 2)

export function initAE(kind: AEKind, H = 8, seed = 3): AE {
  const r = mulberry32(seed)
  const n = paramCount(kind, H)
  const p = new Array(n).fill(0)
  if (kind === 'linear') {
    ;[0, 1, 3, 4].forEach((i) => (p[i] = randn(r) * 0.5))
  } else {
    const o = offsets(H)
    for (let i = 0; i < 2 * H; i++) p[o.W1 + i] = randn(r) * 0.9
    for (let i = 0; i < H; i++) p[o.b1 + i] = randn(r) * 0.5
    for (let i = 0; i < H; i++) p[o.w2 + i] = randn(r) / Math.sqrt(H)
    for (let i = 0; i < H; i++) p[o.v1 + i] = randn(r) * 1.2
    for (let i = 0; i < H; i++) p[o.c1 + i] = randn(r) * 0.5
    for (let i = 0; i < 2 * H; i++) p[o.V2 + i] = randn(r) / Math.sqrt(H)
  }
  return { kind, H, p }
}

function offsets(H: number) {
  const W1 = 0
  const b1 = W1 + 2 * H
  const w2 = b1 + H
  const b2 = w2 + H
  const v1 = b2 + 1
  const c1 = v1 + H
  const V2 = c1 + H
  const c2 = V2 + 2 * H
  return { W1, b1, w2, b2, v1, c1, V2, c2 }
}

/** Encoder: a 2D point to one number. */
export function encode(ae: AE, x: Vec2): number {
  const p = ae.p
  if (ae.kind === 'linear') return p[0] * x[0] + p[1] * x[1] + p[2]
  const o = offsets(ae.H)
  let z = p[o.b2]
  for (let h = 0; h < ae.H; h++) z += p[o.w2 + h] * Math.tanh(p[o.W1 + 2 * h] * x[0] + p[o.W1 + 2 * h + 1] * x[1] + p[o.b1 + h])
  return z
}

/** Decoder: one number back to a 2D point. Sweeping z traces the curve the model can output. */
export function decode(ae: AE, z: number): Vec2 {
  const p = ae.p
  if (ae.kind === 'linear') return [p[3] * z + p[5], p[4] * z + p[6]]
  const o = offsets(ae.H)
  const out: Vec2 = [p[o.c2], p[o.c2 + 1]]
  for (let h = 0; h < ae.H; h++) {
    const u = Math.tanh(p[o.v1 + h] * z + p[o.c1 + h])
    out[0] += p[o.V2 + h] * u
    out[1] += p[o.V2 + ae.H + h] * u
  }
  return out
}

export const reconstruct = (ae: AE, x: Vec2) => decode(ae, encode(ae, x))
export const pointError = (ae: AE, x: Vec2) => {
  const y = reconstruct(ae, x)
  return (y[0] - x[0]) ** 2 + (y[1] - x[1]) ** 2
}
/** Mean squared reconstruction error ‖x̂ − x‖² over the data. */
export const aeLoss = (ae: AE, X: Vec2[]) => X.reduce((s, x) => s + pointError(ae, x), 0) / X.length

/** Gradient of the mean loss with respect to every parameter (backpropagation written out by hand). */
export function aeGrad(ae: AE, X: Vec2[]): number[] {
  const p = ae.p
  const g = new Array(p.length).fill(0)
  const k = 1 / X.length
  if (ae.kind === 'linear') {
    for (const x of X) {
      const z = p[0] * x[0] + p[1] * x[1] + p[2]
      const d0 = 2 * (p[3] * z + p[5] - x[0]) * k
      const d1 = 2 * (p[4] * z + p[6] - x[1]) * k
      g[3] += d0 * z
      g[4] += d1 * z
      g[5] += d0
      g[6] += d1
      const dz = p[3] * d0 + p[4] * d1
      g[0] += dz * x[0]
      g[1] += dz * x[1]
      g[2] += dz
    }
    return g
  }
  const H = ae.H
  const o = offsets(H)
  const t = new Array(H)
  const u = new Array(H)
  for (const x of X) {
    let z = p[o.b2]
    for (let h = 0; h < H; h++) {
      t[h] = Math.tanh(p[o.W1 + 2 * h] * x[0] + p[o.W1 + 2 * h + 1] * x[1] + p[o.b1 + h])
      z += p[o.w2 + h] * t[h]
    }
    let y0 = p[o.c2]
    let y1 = p[o.c2 + 1]
    for (let h = 0; h < H; h++) {
      u[h] = Math.tanh(p[o.v1 + h] * z + p[o.c1 + h])
      y0 += p[o.V2 + h] * u[h]
      y1 += p[o.V2 + H + h] * u[h]
    }
    const d0 = 2 * (y0 - x[0]) * k
    const d1 = 2 * (y1 - x[1]) * k
    g[o.c2] += d0
    g[o.c2 + 1] += d1
    let dz = 0
    for (let h = 0; h < H; h++) {
      g[o.V2 + h] += d0 * u[h]
      g[o.V2 + H + h] += d1 * u[h]
      const da = (p[o.V2 + h] * d0 + p[o.V2 + H + h] * d1) * (1 - u[h] * u[h])
      g[o.v1 + h] += da * z
      g[o.c1 + h] += da
      dz += p[o.v1 + h] * da
    }
    g[o.b2] += dz
    for (let h = 0; h < H; h++) {
      g[o.w2 + h] += dz * t[h]
      const ds = dz * p[o.w2 + h] * (1 - t[h] * t[h])
      g[o.W1 + 2 * h] += ds * x[0]
      g[o.W1 + 2 * h + 1] += ds * x[1]
      g[o.b1 + h] += ds
    }
  }
  return g
}

export type Adam = { m: number[]; v: number[]; t: number }
export const initAdam = (n: number): Adam => ({ m: new Array(n).fill(0), v: new Array(n).fill(0), t: 0 })

/** One Adam step on the full dataset. Returns new parameters and optimizer state (inputs are not mutated). */
export function trainStep(ae: AE, opt: Adam, X: Vec2[], lr = 0.02): { ae: AE; opt: Adam } {
  const g = aeGrad(ae, X)
  const t = opt.t + 1
  const m = opt.m.map((v, i) => 0.9 * v + 0.1 * g[i])
  const v = opt.v.map((q, i) => 0.999 * q + 0.001 * g[i] * g[i])
  const c1 = 1 - 0.9 ** t
  const c2 = 1 - 0.999 ** t
  const p = ae.p.map((w, i) => w - (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8))
  return { ae: { ...ae, p }, opt: { m, v, t } }
}

/** Train for a fixed number of steps (used to prepare a finished model). */
export function train(ae: AE, X: Vec2[], steps: number, lr = 0.02) {
  let cur = ae
  let opt = initAdam(ae.p.length)
  for (let i = 0; i < steps; i++) ({ ae: cur, opt } = trainStep(cur, opt, X, lr))
  return cur
}

/**
 * The best any linear autoencoder can do: project onto the top principal direction.
 * Its mean squared error equals λ₂, the variance left in the discarded direction (covariance divided by n).
 */
export function pcaLine(X: Vec2[]) {
  const n = X.length
  const mu: Vec2 = [X.reduce((s, x) => s + x[0], 0) / n, X.reduce((s, x) => s + x[1], 0) / n]
  let a = 0
  let b = 0
  let c = 0
  for (const x of X) {
    const dx = x[0] - mu[0]
    const dy = x[1] - mu[1]
    a += (dx * dx) / n
    b += (dx * dy) / n
    c += (dy * dy) / n
  }
  const tr = (a + c) / 2
  const disc = Math.sqrt(((a - c) / 2) ** 2 + b * b)
  const l1 = tr + disc
  const l2 = tr - disc
  let u: Vec2 = Math.abs(b) > 1e-12 ? [l1 - c, b] : a >= c ? [1, 0] : [0, 1]
  const len = Math.hypot(u[0], u[1])
  u = [u[0] / len, u[1] / len]
  const project = (x: Vec2): Vec2 => {
    const s = (x[0] - mu[0]) * u[0] + (x[1] - mu[1]) * u[1]
    return [mu[0] + s * u[0], mu[1] + s * u[1]]
  }
  return { mu, u, l1, l2, err: Math.max(0, l2), project }
}

/** Four points for the worked example: mean (0, 0), covariance [[2.5, 0.5], [0.5, 1]], so λ₂ ≈ 0.849. */
export const FOUR: Vec2[] = [[-2, -1], [-1, 1], [1, -1], [2, 1]]
