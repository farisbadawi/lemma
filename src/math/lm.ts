// A character bigram language model trained by counting, the standard sampling filters
// (temperature, top-k, top-p) and perplexity. Pure functions, unit tested.

/** Built-in training text (original, written for Lemma). Lowercase letters, spaces and full stops only. */
export const CORPUS =
  'the sea was calm that morning and the light on the water was soft and grey. an old keeper walked along the shore with his dog. ' +
  'he had kept the lighthouse for thirty years and he knew the moods of the tide. when the wind turned to the north he could smell the rain before it came. ' +
  'the dog ran ahead to chase the birds that rested on the sand. they rose in a white cloud and settled again a little further on. ' +
  'the keeper smiled at this game that never ended. at the end of the beach the path climbed the hill to the tower. ' +
  'there were one hundred and twelve steps to the lamp room and he counted each one. ' +
  'at the top he cleaned the glass and checked the oil and wound the clock that turned the light. ' +
  'from the window he could see the fishing boats leave the harbour one by one. each boat had a name painted on the side and he knew them all. ' +
  'he wrote their names in his book with the time they left and the time they came home. ' +
  'in the evening the sun went down behind the islands and the sky turned red and then dark blue. he lit the lamp and the beam swept across the water. ' +
  'somewhere out there a sailor would see the light and know the way home. the keeper sat by the window with a cup of tea and the dog asleep at his feet. ' +
  'he listened to the waves on the rocks below and the wind in the old stones of the tower. it was a quiet life but it was a good one and he would not have traded it for any other.'

export const VOCAB = ' .abcdefghijklmnopqrstuvwxyz'.split('')

/** Lowercase, keep only vocabulary characters, collapse runs of spaces. */
export const clean = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z. ]/g, ' ')
    .replace(/ +/g, ' ')

export type Bigram = { vocab: string[]; counts: number[][]; totals: number[] }

/** Count every adjacent pair (a, b) in the text: counts[a][b] = N(ab), totals[a] = N(a·). */
export function trainBigram(text: string, vocab = VOCAB): Bigram {
  const V = vocab.length
  const counts = Array.from({ length: V }, () => Array(V).fill(0))
  const ix = (c: string) => vocab.indexOf(c)
  for (let i = 1; i < text.length; i++) {
    const a = ix(text[i - 1])
    const b = ix(text[i])
    if (a >= 0 && b >= 0) counts[a][b]++
  }
  return { vocab, counts, totals: counts.map((r) => r.reduce((s, v) => s + v, 0)) }
}

/** p(b | a) = (N(ab) + α) / (N(a·) + αV). With α = 0 this is the maximum-likelihood estimate; α > 0 is add-α smoothing. */
export function nextDist(m: Bigram, prev: string, alpha = 0): number[] {
  const a = m.vocab.indexOf(prev)
  const V = m.vocab.length
  if (a < 0) return Array(V).fill(1 / V)
  const den = m.totals[a] + alpha * V
  return den > 0 ? m.counts[a].map((c) => (c + alpha) / den) : Array(V).fill(1 / V)
}

/** Temperature: q_i ∝ p_i^(1/T), the same as softmax(log p / T). Zero stays zero. */
export function temper(p: number[], T: number): number[] {
  const l = p.map((v) => (v > 0 ? Math.log(v) / T : -Infinity))
  const mx = Math.max(...l)
  const e = l.map((v) => (v === -Infinity ? 0 : Math.exp(v - mx)))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

/** Indices sorted by probability, largest first (ties: lower index first). */
export const order = (p: number[]) => p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b)

const renorm = (p: number[]) => {
  const s = p.reduce((a, b) => a + b, 0)
  return s > 0 ? p.map((v) => v / s) : p
}

/** Keep the k most probable entries and renormalize. */
export function topK(p: number[], k: number): number[] {
  const keep = new Set(order(p).slice(0, Math.max(1, k)))
  return renorm(p.map((v, i) => (keep.has(i) ? v : 0)))
}

/** Nucleus: keep the smallest set of most probable entries whose total reaches P, then renormalize. */
export function topP(p: number[], P: number): { q: number[]; kept: number } {
  const o = order(p)
  let cum = 0
  let n = 0
  for (const i of o) {
    if (p[i] <= 0) break
    cum += p[i]
    n++
    if (cum >= P - 1e-12) break
  }
  const keep = new Set(o.slice(0, Math.max(1, n)))
  return { q: renorm(p.map((v, i) => (keep.has(i) ? v : 0))), kept: Math.max(1, n) }
}

/** Temperature, then top-k, then top-p (the usual order). Returns every stage for drawing. */
export function filterDist(p: number[], T: number, k: number, P: number) {
  const tempered = temper(p, T)
  const afterK = topK(tempered, k)
  const { q, kept } = topP(afterK, P)
  return { tempered, afterK, final: q, kept, sorted: order(tempered) }
}

/** Inverse-CDF sampling: walk the cumulative sum until it passes u ∈ [0, 1). */
export function sampleIndex(q: number[], u: number): number {
  let c = 0
  let last = -1
  for (let i = 0; i < q.length; i++) {
    if (q[i] <= 0) continue
    c += q[i]
    last = i
    if (u < c) return i
  }
  return last
}

/**
 * Chain rule with the bigram assumption: log P(x₂…x_N | x₁) = Σ_t log p(x_t | x_{t−1}).
 * Perplexity = exp(−(1/n) Σ ln p) over the n = N − 1 predictions; bits per character = log₂ of it.
 */
export function perplexity(m: Bigram, text: string, alpha = 0) {
  const steps: { prev: string; ch: string; p: number }[] = []
  for (let i = 1; i < text.length; i++) {
    const p = nextDist(m, text[i - 1], alpha)[m.vocab.indexOf(text[i])]
    steps.push({ prev: text[i - 1], ch: text[i], p: p ?? 0 })
  }
  const nll = steps.reduce((s, x) => s - Math.log(x.p), 0)
  const n = steps.length
  return { steps, nll, n, pp: n ? Math.exp(nll / n) : NaN, bits: n ? nll / n / Math.LN2 : NaN }
}
