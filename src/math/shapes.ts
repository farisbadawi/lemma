// Shape bookkeeping for dense layers: matrix-product shapes, layer stacks, parameter counts, flattening.

export type Shape = number[]

/** Number of elements in a tensor of this shape (the product of its dimensions). */
export const numel = (s: Shape) => s.reduce((p, d) => p * d, 1)

/** Shape written the way PyTorch prints it: (32, 784). */
export const shapeStr = (s: Shape) => `(${s.join(', ')})`

/** PyTorch's message for a failed 2D matrix product. */
export const matmulError = (a: Shape, b: Shape) => `RuntimeError: mat1 and mat2 shapes cannot be multiplied (${a.join('x')} and ${b.join('x')})`

/** (r1 × c1)·(r2 × c2) is defined only when c1 = r2, and gives r1 × c2. */
export function matmulShape(a: Shape, b: Shape): { ok: true; shape: Shape } | { ok: false; error: string } {
  if (a.length !== 2 || b.length !== 2) return { ok: false, error: 'both operands must be 2D' }
  if (a[1] !== b[0]) return { ok: false, error: matmulError(a, b) }
  return { ok: true, shape: [a[0], b[1]] }
}

/** A dense layer y = x W + b with W of shape (fanIn, fanOut) and b of shape (fanOut,). */
export type Layer = { fanIn: number; fanOut: number; relu: boolean }

/** Weights plus biases of one dense layer. */
export const linearParams = (fanIn: number, fanOut: number, bias = true) => fanIn * fanOut + (bias ? fanOut : 0)

export type TraceRow = { inShape: Shape; outShape: Shape | null; params: number; ok: boolean; reached: boolean; error?: string }

/**
 * Follow a batch of shape (B, dIn) through a stack of dense layers. Stops computing at the first
 * layer whose fanIn does not match the incoming feature count; later layers are marked unreached.
 */
export function traceStack(B: number, dIn: number, layers: Layer[]): { rows: TraceRow[]; firstError: number; total: number } {
  let cur: Shape | null = [B, dIn]
  let firstError = -1
  const rows = layers.map((L, i): TraceRow => {
    const params = linearParams(L.fanIn, L.fanOut)
    if (!cur) return { inShape: [B, NaN], outShape: null, params, ok: false, reached: false }
    const r = matmulShape(cur, [L.fanIn, L.fanOut])
    const inShape = cur
    if (!r.ok) {
      if (firstError < 0) firstError = i
      cur = null
      return { inShape, outShape: null, params, ok: false, reached: true, error: r.error }
    }
    cur = r.shape
    return { inShape, outShape: r.shape, params, ok: true, reached: true }
  })
  return { rows, firstError, total: layers.reduce((s, L) => s + linearParams(L.fanIn, L.fanOut), 0) }
}

/** Repair a stack so every layer's fanIn equals the previous layer's fanOut (the first equals dIn). */
export const fixStack = (dIn: number, layers: Layer[]): Layer[] => layers.map((L, i) => ({ ...L, fanIn: i === 0 ? dIn : layers[i - 1].fanOut }))

/** Row-major position of element (c, h, w) after flattening a (C, H, W) tensor: c·H·W + h·W + w. */
export const flatIndex = (c: number, h: number, w: number, H: number, W: number) => c * H * W + h * W + w

/** A dense layer applied to (B, T, d) acts on the last axis only: (B, T, d)·(d, m) → (B, T, m). */
export function linearOnLast(x: Shape, fanIn: number, fanOut: number): { ok: true; shape: Shape } | { ok: false; error: string } {
  const d = x[x.length - 1]
  if (d !== fanIn) return { ok: false, error: matmulError([numel(x.slice(0, -1)), d], [fanIn, fanOut]) }
  return { ok: true, shape: [...x.slice(0, -1), fanOut] }
}

/** Small deterministic integers for drawing example matrices (same value whenever the matrix is resized). */
export const demoVal = (i: number, j: number, salt: number) => (((i * 7 + j * 3 + salt * 5) % 5) + 5) % 5 - 2

/** Product of two small matrices given by entry functions. */
export function matmulVals(A: (i: number, k: number) => number, B: (k: number, j: number) => number, r: number, n: number, c: number) {
  return Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => Array.from({ length: n }, (_, k) => A(i, k) * B(k, j)).reduce((s, v) => s + v, 0)))
}
