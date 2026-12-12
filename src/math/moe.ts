// Mixture-of-experts routing: softmax router, top-k selection, capacity-limited dispatch, the
// Switch-Transformer load-balancing loss, and the parameters-stored versus parameters-used count.
import { dot, type Mat } from './linalg'
import { softmax } from './ml'

/**
 * Router: logits z_e = w_e · x (one router vector per expert, the rows of Wr), p = softmax(z).
 * Top-k keeps the k most probable experts (ties broken by lower index); gates renormalize their probabilities to sum to 1.
 */
export function route(X: Mat, Wr: Mat, k: number) {
  const logits = X.map((x) => Wr.map((w) => dot(w, x)))
  const probs = logits.map((z) => softmax(z))
  const top = probs.map((p) =>
    p
      .map((_, e) => e)
      .sort((a, b) => p[b] - p[a] || a - b)
      .slice(0, k),
  )
  const gates = top.map((t, i) => {
    const s = t.reduce((a, e) => a + probs[i][e], 0)
    return t.map((e) => probs[i][e] / s)
  })
  return { logits, probs, top, gates }
}

/** Expert capacity C = ⌈cf · k · n / E⌉: the buffer size each expert reserves for a batch of n tokens. */
export const capacity = (n: number, E: number, k: number, cf: number) => Math.ceil((cf * k * n) / E - 1e-9)

/**
 * Fill each expert's buffer in priority order: every token's first choice (in token order), then every second choice.
 * An assignment that arrives after its expert is full is dropped; that token gets no output from that expert.
 */
export function dispatch(top: number[][], E: number, C: number) {
  const slots: { t: number; r: number }[][] = Array.from({ length: E }, () => [])
  const over: { t: number; r: number }[][] = Array.from({ length: E }, () => [])
  const kept = top.map((t) => t.map(() => false))
  const k = Math.max(0, ...top.map((t) => t.length))
  for (let r = 0; r < k; r++)
    for (let t = 0; t < top.length; t++) {
      const e = top[t][r]
      if (e === undefined) continue
      if (slots[e].length < C) {
        slots[e].push({ t, r })
        kept[t][r] = true
      } else over[e].push({ t, r })
    }
  const demand = slots.map((s, e) => s.length + over[e].length)
  return { slots, over, kept, demand, dropped: over.reduce((a, o) => a + o.length, 0) }
}

/**
 * Load-balancing loss (Switch Transformer): L = E · Σ_e f_e P_e.
 * f_e = share of the k·n assignments routed to expert e (a count, no gradient); P_e = mean router probability for e (smooth).
 * Equals 1 when routing is uniform, E when everything goes to one expert with certainty.
 */
export function auxLoss(probs: Mat, top: number[][], E: number) {
  const n = probs.length
  const k = top[0]?.length ?? 1
  const f = Array(E).fill(0)
  top.forEach((t) => t.forEach((e) => (f[e] += 1 / (n * k))))
  const P = Array(E).fill(0)
  probs.forEach((p) => p.forEach((v, e) => (P[e] += v / n)))
  return { f, P, loss: E * f.reduce((s, fe, e) => s + fe * P[e], 0) }
}

/** One MoE transformer layer of width d: shared attention (4d²), a router (d·E) and E expert MLPs (2·ff·d² each). Weights only. */
export function moeCost(d: number, E: number, k: number, ff = 4) {
  const expert = 2 * ff * d * d
  const shared = 4 * d * d
  const router = E > 1 ? d * E : 0
  return { expert, shared, router, total: shared + router + E * expert, active: shared + router + Math.min(k, E) * expert }
}
