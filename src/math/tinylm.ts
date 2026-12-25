// Runs the small language model trained by scripts/train-lm.py: a 4-layer, 4-head transformer over whole words.
export type LMInfo = { vocab: string[]; D: number; H: number; L: number; T: number; spec: [string, number[], number][]; steps: number; valLoss: number; params: number; trainTokens: number; coverage: number }
export type LM = { info: LMInfo; w: Record<string, Float32Array>; index: Map<string, number> }
export const END = 0
export const UNKNOWN = 1

/** Weights are stored as one byte each, with one scale per row. */
export function decode(info: LMInfo, buf: ArrayBuffer): LM {
  const w: LM['w'] = {}
  for (const [name, shape, at] of info.spec) {
    const rows = shape.length > 1 ? shape[0] : 1
    const cols = shape.length > 1 ? shape.slice(1).reduce((a, b) => a * b, 1) : shape[0]
    const scale = new Float32Array(buf, at, rows)
    const q = new Int8Array(buf, at + rows * 4, rows * cols)
    const out = new Float32Array(rows * cols)
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[r * cols + c] = q[r * cols + c] * scale[r]
    w[name] = out
  }
  return { info, w, index: new Map(info.vocab.map((v, i) => [v, i])) }
}

export const words = (s: string) => s.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').match(/[a-z]+(?:'[a-z]+)?|[.,!?"]/g) ?? []
export const encode = (m: LM, s: string) => words(s).map((x) => m.index.get(x) ?? UNKNOWN)

const linear = (x: Float32Array, n: number, W: Float32Array, b: Float32Array) => {
  const out = b.length
  const inp = W.length / out
  const y = new Float32Array(n * out)
  for (let t = 0; t < n; t++)
    for (let o = 0; o < out; o++) {
      let s = b[o]
      const wo = o * inp
      const xo = t * inp
      for (let i = 0; i < inp; i++) s += W[wo + i] * x[xo + i]
      y[t * out + o] = s
    }
  return y
}
const layerNorm = (x: Float32Array, n: number, g: Float32Array, b: Float32Array) => {
  const D = g.length
  const y = new Float32Array(x.length)
  for (let t = 0; t < n; t++) {
    let m = 0
    for (let i = 0; i < D; i++) m += x[t * D + i]
    m /= D
    let v = 0
    for (let i = 0; i < D; i++) v += (x[t * D + i] - m) ** 2
    const s = Math.sqrt(v / D + 1e-5)
    for (let i = 0; i < D; i++) y[t * D + i] = ((x[t * D + i] - m) / s) * g[i] + b[i]
  }
  return y
}

/** Scores for the word after the last one, and every attention weight: attention[layer][head][reader][source]. */
export function forward(m: LM, ids: number[]): { scores: Float32Array; attention: number[][][][] } {
  const { D, H, L, T } = m.info
  ids = ids.slice(-T)
  const n = ids.length
  const w = m.w
  const d = D / H
  let x = new Float32Array(n * D)
  for (let t = 0; t < n; t++) for (let i = 0; i < D; i++) x[t * D + i] = w['e.weight'][ids[t] * D + i] + w['p.weight'][t * D + i]
  const attention: number[][][][] = []
  for (let l = 0; l < L; l++) {
    const k = (s: string) => w[`b.${l}.${s}`]
    const qkv = linear(layerNorm(x, n, k('n1.weight'), k('n1.bias')), n, k('qkv.weight'), k('qkv.bias'))
    const mixed = new Float32Array(n * D)
    attention.push([])
    for (let h = 0; h < H; h++) {
      const rows: number[][] = []
      for (let t = 0; t < n; t++) {
        const s: number[] = []
        for (let u = 0; u <= t; u++) {
          let dot = 0
          for (let i = 0; i < d; i++) dot += qkv[t * 3 * D + h * d + i] * qkv[u * 3 * D + D + h * d + i]
          s.push(dot / Math.sqrt(d))
        }
        const a = softmax(s)
        rows.push(a)
        for (let u = 0; u <= t; u++) for (let i = 0; i < d; i++) mixed[t * D + h * d + i] += a[u] * qkv[u * 3 * D + 2 * D + h * d + i]
      }
      attention[l].push(rows)
    }
    const o = linear(mixed, n, k('o.weight'), k('o.bias'))
    for (let i = 0; i < x.length; i++) x[i] += o[i]
    const up = linear(layerNorm(x, n, k('n2.weight'), k('n2.bias')), n, k('up.weight'), k('up.bias'))
    for (let i = 0; i < up.length; i++) if (up[i] < 0) up[i] = 0
    const dn = linear(up, n, k('dn.weight'), k('dn.bias'))
    for (let i = 0; i < x.length; i++) x[i] += dn[i]
  }
  x = layerNorm(x, n, w['n.weight'], w['n.bias'])
  const V = m.info.vocab.length
  const scores = new Float32Array(V)
  for (let v = 0; v < V; v++) {
    let s = 0
    for (let i = 0; i < D; i++) s += x[(n - 1) * D + i] * w['e.weight'][v * D + i]
    scores[v] = s
  }
  return { scores, attention }
}

export function softmax(z: ArrayLike<number>, temperature = 1): number[] {
  let max = -Infinity
  for (let i = 0; i < z.length; i++) max = Math.max(max, z[i])
  const e = Array.from(z, (v) => Math.exp((v - max) / temperature))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}
/** Next-word probabilities. "Unknown word" is never offered, so the rest are rescaled to add to 1. */
export function nextWord(scores: Float32Array, temperature: number) {
  const z = Float32Array.from(scores)
  z[UNKNOWN] = -1e9
  return softmax(z, temperature)
}
export function sample(p: number[], u = Math.random()) {
  let c = 0
  for (let i = 0; i < p.length; i++) if ((c += p[i]) > u) return i
  return p.length - 1
}
const NAMES = new Set('lily tom tim timmy ben sue sam max mia spot lucy anna sara sarah jack bob amy jane john emma leo ella mom dad'.split(' ').slice(0, -2))
/** Adds one word to a text the way it would be written: spacing, capitals and quotation marks. */
export function append(text: string, w: string) {
  const t = text.trimEnd()
  const inside = (t.match(/"/g)?.length ?? 0) % 2 === 1
  if (/^[.,!?]$/.test(w)) return t + w
  if (w === '"') return inside ? t + '"' : t ? t + ' "' : '"'
  const opens = inside && t.endsWith('"')
  const starts = !t || opens || /[.!?]"?$/.test(t)
  const word = starts || w === 'i' || w.startsWith("i'") || NAMES.has(w) ? w[0].toUpperCase() + w.slice(1) : w
  return t + (t && !opens ? ' ' : '') + word
}
