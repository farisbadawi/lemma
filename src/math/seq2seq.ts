// A simplified capacity model of sequence-to-sequence decoding.
// Symbols and positions get random codes. The bottleneck encoder sums every (position, symbol) pair into
// ONE vector of d numbers; the attention decoder keeps one vector per input position and looks them up.
import { softmax } from './ml'
import { mulberry32 } from './prob'

export const ALPHA = 'ABCDEFGH'.split('')
export const MAXN = 16
export type Task = 'reverse' | 'copy'
export type Codes = { d: number; E: number[][]; P: number[][] }

/** Symbol codes E_k with entries ±1/√d (unit length) and position codes P_j with entries ±1. */
export function makeCodes(d: number, seed = 7): Codes {
  const r = mulberry32(seed * 1000 + d)
  const sgn = () => (r() < 0.5 ? -1 : 1)
  return {
    d,
    E: ALPHA.map(() => Array.from({ length: d }, () => sgn() / Math.sqrt(d))),
    P: Array.from({ length: MAXN }, () => Array.from({ length: d }, sgn)),
  }
}

/** Which input position output step i (0-based) must reproduce. */
export const source = (task: Task, n: number, i: number) => (task === 'reverse' ? n - 1 - i : i)

/** A reproducible random sequence of n symbol indices (repeats allowed). */
export function randomSeq(n: number, seed: number) {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => Math.floor(r() * ALPHA.length))
}

const dotp = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
const argmax = (v: number[]) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0)

/** Bottleneck: c = Σ_j λ^(n−1−j) · (P_j ⊙ E_{s_j}). Every input is bound to its position and added into one vector. */
export function encode(C: Codes, seq: number[], lambda = 1) {
  const c = new Array<number>(C.d).fill(0)
  seq.forEach((s, j) => {
    const w = lambda ** (seq.length - 1 - j)
    for (let m = 0; m < C.d; m++) c[m] += w * C.P[j][m] * C.E[s][m]
  })
  return c
}

/** Read the bottleneck back: unbind position j with P_j ⊙ c (since P_j ⊙ P_j = 1), then score every symbol by a dot product. */
export function decodeBottleneck(C: Codes, c: number[], n: number, task: Task) {
  const scores = Array.from({ length: n }, (_, i) => {
    const j = source(task, n, i)
    const r = c.map((v, m) => v * C.P[j][m])
    return C.E.map((e) => dotp(r, e))
  })
  return { scores, pred: scores.map(argmax) }
}

/** Attention: query = code of the wanted position, keys = position codes, values = symbol codes. Scores scaled by 1/√d. */
export function decodeAttention(C: Codes, seq: number[], task: Task) {
  const n = seq.length
  const s = Math.sqrt(C.d)
  const raw = Array.from({ length: n }, (_, i) => {
    const q = C.P[source(task, n, i)]
    return seq.map((_, j) => dotp(q, C.P[j]) / s)
  })
  const weights = raw.map((r) => softmax(r))
  const pred = weights.map((a) => {
    const out = new Array<number>(C.d).fill(0)
    a.forEach((w, j) => C.E[seq[j]].forEach((v, m) => (out[m] += w * v)))
    return argmax(C.E.map((e) => dotp(out, e)))
  })
  return { raw, weights, pred }
}

/** Fraction of output symbols recovered, averaged over `trials` random sequences of length n. */
export function accuracy(C: Codes, n: number, task: Task, lambda: number, trials = 60, seed = 99) {
  let b = 0
  let a = 0
  for (let t = 0; t < trials; t++) {
    const seq = randomSeq(n, seed + 7919 * t + n)
    const want = seq.map((_, i) => seq[source(task, n, i)])
    const pb = decodeBottleneck(C, encode(C, seq, lambda), n, task).pred
    const pa = decodeAttention(C, seq, task).pred
    want.forEach((w, i) => ((b += +(pb[i] === w)), (a += +(pa[i] === w))))
  }
  return { bottleneck: b / (trials * n), attention: a / (trials * n) }
}

/**
 * Teacher forcing on the reverse task with a pointer decoder: given the previous token, find it in the input and
 * output the symbol one place to its left (the first step starts from the last input). `fed` is what the decoder
 * receives at each step; with teacher forcing it is the true previous token, otherwise its own previous output.
 * A mistake is injected at step `err` (0-based; −1 for none) by outputting the symbol two places further left.
 */
export function pointerDecode(seq: number[], forcing: boolean, err: number) {
  const n = seq.length
  const truth = [...seq].reverse()
  const out: number[] = []
  const fed: number[] = []
  for (let i = 0; i < n; i++) {
    const prev = i === 0 ? -1 : forcing ? truth[i - 1] : out[i - 1]
    fed.push(prev)
    const p = i === 0 ? n : prev < 0 ? 0 : seq.indexOf(prev) // after an end token the decoder stays ended
    let j = p - 1
    if (i === err) j = (j - 2 + n) % n
    out.push(j >= 0 ? seq[j] : -1)
  }
  return { truth, out, fed }
}
