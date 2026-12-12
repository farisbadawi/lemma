// A one-unit recurrent network: the unrolled forward pass and backpropagation through time (BPTT).
import { mulberry32, randn } from './prob'

export type RnnAct = 'tanh' | 'linear'
export type Rnn = { w: number; u: number; b: number; act: RnnAct; h0?: number }

const phi = (act: RnnAct) => (act === 'linear' ? (z: number) => z : Math.tanh)

/**
 * Forward pass z_t = w·h_{t−1} + u·x_t + b, h_t = φ(z_t).
 * `xs[k − 1]` is x_k. Returns h[0..T] with h[0] = h₀, and z[0..T] with z[0] unused (NaN).
 */
export function rnnForward(xs: number[], p: Rnn) {
  const f = phi(p.act)
  const h = [p.h0 ?? 0]
  const z = [NaN]
  xs.forEach((x, i) => {
    const zt = p.w * h[i] + p.u * x + p.b
    z.push(zt)
    h.push(f(zt))
  })
  return { h, z }
}

/** Local Jacobian of step k: J_k = ∂h_k/∂h_{k−1} = w·φ'(z_k). For tanh, φ'(z_k) = 1 − h_k². Index 0 is unused (NaN). */
export const stepJacobians = (h: number[], p: Rnn) => h.map((hk, k) => (k === 0 ? NaN : p.w * (p.act === 'linear' ? 1 : 1 - hk * hk)))

/** BPTT for the last state: g[t] = ∂h_T/∂h_t = J_{t+1}·J_{t+2}···J_T for t = 0..T, so g[T] = 1. */
export function bptt(xs: number[], p: Rnn) {
  const { h, z } = rnnForward(xs, p)
  const J = stepJacobians(h, p)
  const T = xs.length
  const g = new Array<number>(T + 1).fill(1)
  for (let t = T - 1; t >= 0; t--) g[t] = g[t + 1] * J[t + 1]
  return { h, z, J, g }
}

/** h_T after overwriting the state at step t with `ht` and running the remaining steps. Used to check BPTT numerically. */
export function finalFrom(xs: number[], p: Rnn, t: number, ht: number) {
  const f = phi(p.act)
  let h = ht
  for (let k = t; k < xs.length; k++) h = f(p.w * h + p.u * xs[k] + p.b)
  return h
}

/** A reproducible input sequence of length n with N(0, scale²) entries. */
export const noiseSeq = (n: number, scale: number, seed = 3) => {
  const g = mulberry32(seed)
  return Array.from({ length: n }, () => scale * randn(g))
}
