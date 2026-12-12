// A one-unit LSTM: forward pass with every gate exposed, and the gradient along the cell state.
import { sigmoid } from './ml'

/** One gate's weights: pre-activation = wx·x_t + wh·h_{t−1} + b. */
export type Gate = { wx: number; wh: number; b: number }
export type Lstm = { f: Gate; i: Gate; g: Gate; o: Gate }

/**
 * Hand-set weights for a toy memory cell: a large positive input stores, a large negative input erases,
 * an input near 0 holds. The forget bias f.b sets how firmly the cell holds when nothing happens.
 */
export const TOY: Lstm = {
  f: { wx: 6, wh: 0.1, b: 3 },
  i: { wx: 6, wh: 0.1, b: -3 },
  g: { wx: 2, wh: 0.1, b: 0 },
  o: { wx: 3, wh: 0.1, b: 1 },
}
export const withForgetBias = (p: Lstm, b: number): Lstm => ({ ...p, f: { ...p.f, b } })

export type LStep = { x: number; cPrev: number; hPrev: number; f: number; i: number; g: number; o: number; c: number; h: number }
const pre = (q: Gate, x: number, h: number) => q.wx * x + q.wh * h + q.b

/** One step: f, i, o = σ(·), g = tanh(·), c = f·c_prev + i·g, h = o·tanh(c). */
export function lstmStep(p: Lstm, x: number, cPrev: number, hPrev: number): LStep {
  const f = sigmoid(pre(p.f, x, hPrev))
  const i = sigmoid(pre(p.i, x, hPrev))
  const g = Math.tanh(pre(p.g, x, hPrev))
  const o = sigmoid(pre(p.o, x, hPrev))
  const c = f * cPrev + i * g
  return { x, cPrev, hPrev, f, i, g, o, c, h: o * Math.tanh(c) }
}

/** Runs the cell over xs from (c₀, h₀). Element k − 1 of the result is step k. */
export function lstmForward(xs: number[], p: Lstm, c0 = 0, h0 = 0) {
  const out: LStep[] = []
  let c = c0
  let h = h0
  for (const x of xs) {
    const s = lstmStep(p, x, c, h)
    out.push(s)
    c = s.c
    h = s.h
  }
  return out
}

/** Jacobian of the state (c_k, h_k) with respect to (c_{k−1}, h_{k−1}) for one step. Rows: c, h. Columns: c_prev, h_prev. */
export function lstmJacobian(p: Lstm, s: LStep): number[][] {
  const dcdc = s.f
  const dcdh = s.cPrev * s.f * (1 - s.f) * p.f.wh + s.g * s.i * (1 - s.i) * p.i.wh + s.i * (1 - s.g * s.g) * p.g.wh
  const tc = Math.tanh(s.c)
  const k = s.o * (1 - tc * tc)
  return [
    [dcdc, dcdh],
    [k * dcdc, s.o * (1 - s.o) * p.o.wh * tc + k * dcdh],
  ]
}

/**
 * Gradient of the final cell state with respect to each earlier one, t = 0..T.
 * `full` multiplies the 2×2 step Jacobians (all paths, including through h).
 * `conveyor` keeps only the direct path along the cell state: the product of forget gates.
 */
export function cellGrad(xs: number[], p: Lstm) {
  const steps = lstmForward(xs, p)
  const T = xs.length
  const full = new Array<number>(T + 1).fill(1)
  const conveyor = new Array<number>(T + 1).fill(1)
  let M = [
    [1, 0],
    [0, 1],
  ]
  for (let t = T - 1; t >= 0; t--) {
    const J = lstmJacobian(p, steps[t])
    M = [
      [M[0][0] * J[0][0] + M[0][1] * J[1][0], M[0][0] * J[0][1] + M[0][1] * J[1][1]],
      [M[1][0] * J[0][0] + M[1][1] * J[1][0], M[1][0] * J[0][1] + M[1][1] * J[1][1]],
    ]
    full[t] = M[0][0]
    conveyor[t] = conveyor[t + 1] * steps[t].f
  }
  return { steps, full, conveyor }
}

/** c_T after setting the state at step t to (c, h) and running the remaining inputs. Used to check gradients numerically. */
export function cellFrom(xs: number[], p: Lstm, t: number, c: number, h: number) {
  for (let k = t; k < xs.length; k++) {
    const s = lstmStep(p, xs[k], c, h)
    c = s.c
    h = s.h
  }
  return c
}
