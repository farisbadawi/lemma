// Runs the small convolutional network trained by scripts/train-digits.py.
export type DigitFile = { acc: number; params: number; weights: Record<string, { shape: number[]; b64: string }>; examples: string[] }
export type DigitNet = { acc: number; params: number; w: Record<string, Float32Array>; examples: Float32Array[] }

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
export const open = (f: DigitFile): DigitNet => ({
  acc: f.acc,
  params: f.params,
  w: Object.fromEntries(Object.entries(f.weights).map(([k, v]) => [k, new Float32Array(bytes(v.b64).buffer)])),
  examples: f.examples.map((e) => Float32Array.from(bytes(e), (v) => v / 255)),
})

/** 5 × 5 convolution with padding 2, then ReLU. Maps are stored one after another. */
function conv(x: Float32Array, inC: number, size: number, W: Float32Array, b: Float32Array) {
  const outC = b.length
  const y = new Float32Array(outC * size * size)
  for (let o = 0; o < outC; o++)
    for (let r = 0; r < size; r++)
      for (let c = 0; c < size; c++) {
        let s = b[o]
        for (let i = 0; i < inC; i++)
          for (let dr = 0; dr < 5; dr++) {
            const rr = r + dr - 2
            if (rr < 0 || rr >= size) continue
            for (let dc = 0; dc < 5; dc++) {
              const cc = c + dc - 2
              if (cc >= 0 && cc < size) s += W[((o * inC + i) * 5 + dr) * 5 + dc] * x[(i * size + rr) * size + cc]
            }
          }
        y[(o * size + r) * size + c] = Math.max(0, s)
      }
  return y
}
function pool(x: Float32Array, C: number, size: number) {
  const h = size / 2
  const y = new Float32Array(C * h * h)
  for (let k = 0; k < C; k++)
    for (let r = 0; r < h; r++)
      for (let c = 0; c < h; c++) {
        const at = (k * size + 2 * r) * size + 2 * c
        y[(k * h + r) * h + c] = Math.max(x[at], x[at + 1], x[at + size], x[at + size + 1])
      }
  return y
}
export function read(net: DigitNet, img: Float32Array) {
  const { w } = net
  const first = conv(img, 1, 28, w['c1.weight'], w['c1.bias']) // 8 maps, 28 × 28
  const second = conv(pool(first, 8, 28), 8, 14, w['c2.weight'], w['c2.bias']) // 16 maps, 14 × 14
  const flat = pool(second, 16, 14)
  const scores = Array.from({ length: 10 }, (_, o) => {
    let s = w['f.bias'][o]
    for (let i = 0; i < 784; i++) s += w['f.weight'][o * 784 + i] * flat[i]
    return s
  })
  const max = Math.max(...scores)
  const e = scores.map((v) => Math.exp(v - max))
  const sum = e.reduce((a, b) => a + b, 0)
  return { first, second, scores, p: e.map((v) => v / sum) }
}

/** Prepare a drawing the way MNIST was prepared: fit the ink in a 20 × 20 box, then centre it by mass in 28 × 28. */
export function centre(ink: Float32Array, n: number): Float32Array | null {
  let [r0, r1, c0, c1] = [n, -1, n, -1]
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (ink[r * n + c] > 0.1) (r0 = Math.min(r0, r)), (r1 = Math.max(r1, r)), (c0 = Math.min(c0, c)), (c1 = Math.max(c1, c))
  if (r1 < 0) return null
  const size = Math.max(r1 - r0, c1 - c0) + 1
  const k = size / 20 // source pixels per target pixel
  const small = new Float32Array(400)
  const or = r0 - (size - (r1 - r0 + 1)) / 2
  const oc = c0 - (size - (c1 - c0 + 1)) / 2
  const S = 4
  let mass = 0, mr = 0, mc = 0
  for (let r = 0; r < 20; r++)
    for (let c = 0; c < 20; c++) {
      let s = 0
      for (let a = 0; a < S; a++)
        for (let b = 0; b < S; b++) {
          const rr = Math.floor(or + (r + (a + 0.5) / S) * k)
          const cc = Math.floor(oc + (c + (b + 0.5) / S) * k)
          if (rr >= 0 && rr < n && cc >= 0 && cc < n) s += ink[rr * n + cc]
        }
      s /= S * S
      small[r * 20 + c] = s
      ;(mass += s), (mr += s * r), (mc += s * c)
    }
  const dr = Math.max(0, Math.min(8, Math.round(13.5 - mr / mass)))
  const dc = Math.max(0, Math.min(8, Math.round(13.5 - mc / mass)))
  const out = new Float32Array(784)
  for (let r = 0; r < 20; r++) for (let c = 0; c < 20; c++) out[(r + dr) * 28 + c + dc] = small[r * 20 + c]
  return out
}
