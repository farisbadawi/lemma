// NumPy / PyTorch broadcasting: shape rule, per-axis explanation, and elementwise evaluation.

export type Shape = number[]

/** Parse "(3, 1)", "3,1", "3 1", "(4,)" or "()" into a shape. Returns null if any entry is not a positive integer. */
export function parseShape(src: string): Shape | null {
  const body = src.trim().replace(/^[([]/, '').replace(/[)\]]$/, '').trim()
  if (body === '') return []
  const parts = body.split(/[\s,×x*]+/).filter((p) => p !== '')
  const out = parts.map((p) => (/^\d+$/.test(p) ? parseInt(p, 10) : NaN))
  return out.every((d) => Number.isInteger(d) && d >= 1) ? out : null
}

/** Print a shape the way NumPy does: (3, 1), (4,) or (). */
export const fmtShape = (s: Shape) => (s.length === 1 ? `(${s[0]},)` : `(${s.join(', ')})`)

export type AxisNote = { a: number | null; b: number | null; out: number | null; kind: 'equal' | 'stretchA' | 'stretchB' | 'error' }

/**
 * Broadcast two shapes. Align them on the right; a missing axis counts as size 1. On each axis the sizes
 * must be equal or one of them must be 1, and the result takes the larger size.
 */
export function broadcastShape(a: Shape, b: Shape): { ok: true; shape: Shape; axes: AxisNote[] } | { ok: false; error: string; axis: number; axes: AxisNote[] } {
  const n = Math.max(a.length, b.length)
  const axes: AxisNote[] = []
  let bad = -1
  for (let k = 0; k < n; k++) {
    // k counts axes from the left of the (padded) result
    const ia = k - (n - a.length)
    const ib = k - (n - b.length)
    const da = ia >= 0 ? a[ia] : null
    const db = ib >= 0 ? b[ib] : null
    const A = da ?? 1
    const B = db ?? 1
    if (A === B) axes.push({ a: da, b: db, out: A, kind: da === null ? 'stretchA' : db === null ? 'stretchB' : 'equal' })
    else if (A === 1) axes.push({ a: da, b: db, out: B, kind: 'stretchA' })
    else if (B === 1) axes.push({ a: da, b: db, out: A, kind: 'stretchB' })
    else {
      axes.push({ a: da, b: db, out: null, kind: 'error' })
      if (bad < 0) bad = k
    }
  }
  if (bad >= 0) {
    const fromRight = bad - n // negative axis index, as NumPy and PyTorch number them
    const dimA = axes[bad].a!
    const dimB = axes[bad].b!
    return {
      ok: false,
      axis: fromRight,
      axes,
      error: `RuntimeError: The size of tensor a (${dimA}) must match the size of tensor b (${dimB}) at non-singleton dimension ${bad}`,
    }
  }
  return { ok: true, shape: axes.map((x) => x.out!), axes }
}

/** Element count of a shape. */
export const size = (s: Shape) => s.reduce((p, d) => p * d, 1)

/** Row-major strides of a shape. */
const strides = (s: Shape) => {
  const out = new Array(s.length).fill(1)
  for (let k = s.length - 2; k >= 0; k--) out[k] = out[k + 1] * s[k + 1]
  return out
}

/** Index into a broadcast operand for an output multi-index: size-1 axes always read position 0, missing axes are skipped. */
export function sourceIndex(outIdx: number[], s: Shape) {
  const off = outIdx.length - s.length
  const st = strides(s)
  let flat = 0
  for (let k = 0; k < s.length; k++) flat += (s[k] === 1 ? 0 : outIdx[k + off]) * st[k]
  return flat
}

/** Evaluate f(a, b) elementwise with broadcasting. Data are flat row-major arrays. */
export function broadcastOp(a: { shape: Shape; data: number[] }, b: { shape: Shape; data: number[] }, f: (x: number, y: number) => number) {
  const r = broadcastShape(a.shape, b.shape)
  if (!r.ok) throw new Error(r.error)
  const out: number[] = []
  const N = size(r.shape)
  const st = strides(r.shape)
  for (let flat = 0; flat < N; flat++) {
    const idx = r.shape.map((_, k) => Math.floor(flat / st[k]) % r.shape[k])
    out.push(f(a.data[sourceIndex(idx, a.shape)], b.data[sourceIndex(idx, b.shape)]))
  }
  return { shape: r.shape, data: out }
}

/** The (N,) vs (N,1) trap: mean of (p_i − y_j)² over all pairs, versus the intended mean of (p_i − y_i)². */
export function mseTrap(pred: number[], y: number[]) {
  const n = y.length
  const right = pred.reduce((s, p, i) => s + (p - y[i]) ** 2, 0) / n
  let wrong = 0
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) wrong += (pred[i] - y[j]) ** 2
  return { right, wrong: wrong / (n * n) }
}
