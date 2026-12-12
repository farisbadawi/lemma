// Receptive fields, parameter counts and a hand-set edge-then-corner detector for the CNN lesson.

/** One convolution layer seen along one axis: kernel size k, stride s, dilation d. */
export type ConvLayer = { k: number; s: number; d: number }

/** Cells of the previous layer covered by one kernel, first tap to last: d(k − 1) + 1. */
export const kernelSpan = (L: ConvLayer) => L.d * (L.k - 1) + 1

/** Valid (unpadded) output sizes: n_l = floor((n_{l−1} − span)/s) + 1, or 0 when the kernel no longer fits. */
export function layerSizes(n0: number, layers: ConvLayer[]) {
  const n = [n0]
  for (const L of layers) {
    const prev = n[n.length - 1]
    n.push(prev >= kernelSpan(L) ? Math.floor((prev - kernelSpan(L)) / L.s) + 1 : 0)
  }
  return n
}

/**
 * Receptive field r_l (input pixels spanned by one cell of layer l) and jump J_l (input pixels between neighbouring cells of layer l).
 *  r_0 = 1, J_0 = 1,  r_l = r_{l−1} + (k_l − 1) d_l J_{l−1},  J_l = J_{l−1} s_l
 */
export function receptiveField(layers: ConvLayer[]) {
  const r = [1]
  const J = [1]
  layers.forEach((L, i) => {
    r.push(r[i] + (L.k - 1) * L.d * J[i])
    J.push(J[i] * L.s)
  })
  return { r, J }
}

/** Every cell of every earlier layer that cell j of layer l depends on. sets[m] is a sorted list of indices in layer m (sets[0] = input pixels). */
export function dependencies(layers: ConvLayer[], l: number, j: number): number[][] {
  const sets: number[][] = new Array(l + 1)
  sets[l] = [j]
  for (let m = l; m >= 1; m--) {
    const L = layers[m - 1]
    const s = new Set<number>()
    for (const c of sets[m]) for (let t = 0; t < L.k; t++) s.add(c * L.s + t * L.d)
    sets[m - 1] = [...s].sort((a, b) => a - b)
  }
  return sets
}

/** Conv layer: one k×k×C_in filter per output channel, plus one bias each. Independent of image size. */
export const convParams = (k: number, cin: number, cout: number) => k * k * cin * cout + cout
/** Dense layer from an h×h×C_in image to an h×h×C_out output of the same shape: every output connects to every input. */
export const denseParams = (h: number, cin: number, cout: number) => h * h * cin * (h * h * cout) + h * h * cout

/** Valid 2D cross-correlation, which deep-learning libraries call convolution: out[i][j] = Σ K[a][b] · img[i+a][j+b]. */
export function conv2d(img: number[][], K: number[][]): number[][] {
  const kh = K.length
  const kw = K[0].length
  const H = img.length - kh + 1
  const W = img[0].length - kw + 1
  return Array.from({ length: Math.max(0, H) }, (_, i) =>
    Array.from({ length: Math.max(0, W) }, (_, j) => {
      let s = 0
      for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) s += K[a][b] * img[i + a][j + b]
      return s
    }),
  )
}

/** Max over each size×size window, stride 1, valid. */
export function maxPool(map: number[][], size = 3): number[][] {
  const H = map.length - size + 1
  const W = (map[0]?.length ?? 0) - size + 1
  return Array.from({ length: Math.max(0, H) }, (_, i) =>
    Array.from({ length: Math.max(0, W) }, (_, j) => {
      let m = -Infinity
      for (let a = 0; a < size; a++) for (let b = 0; b < size; b++) m = Math.max(m, map[i + a][j + b])
      return m
    }),
  )
}

/** Largest |response| a kernel can give on a 0/1 image: the bigger of its positive sum and its negative sum. */
export const maxResponse = (K: number[][]) => {
  const f = K.flat()
  return Math.max(1e-9, f.filter((v) => v > 0).reduce((a, b) => a + b, 0), -f.filter((v) => v < 0).reduce((a, b) => a + b, 0))
}

/**
 * Two hand-set layers.
 *  Layer 1: edge strength e = min(1, |K * img| / max response), one map per kernel.
 *  Pool:    p = 3×3 max of each edge map ("is there such an edge nearby?").
 *  Layer 2: corner unit c = ReLU(p₁ + p₂ − 1), which is positive only where both edges are nearby (a soft AND).
 */
export function cornerDemo(img: number[][], K1: number[][], K2: number[][]) {
  const raw1 = conv2d(img, K1)
  const raw2 = conv2d(img, K2)
  const m1 = maxResponse(K1)
  const m2 = maxResponse(K2)
  const e1 = raw1.map((r) => r.map((v) => Math.min(1, Math.abs(v) / m1)))
  const e2 = raw2.map((r) => r.map((v) => Math.min(1, Math.abs(v) / m2)))
  const p1 = maxPool(e1)
  const p2 = maxPool(e2)
  const c = p1.map((r, i) => r.map((v, j) => Math.max(0, v + p2[i][j] - 1)))
  return { raw1, raw2, m1, m2, e1, e2, p1, p2, c }
}

/** Number of distinct paths from cell j of layer l down to each input pixel. Central pixels have the most paths. */
export function pathCounts(layers: ConvLayer[], l: number, j: number, n0: number): number[] {
  let cur = new Map<number, number>([[j, 1]])
  for (let m = l; m >= 1; m--) {
    const L = layers[m - 1]
    const next = new Map<number, number>()
    cur.forEach((cnt, c) => {
      for (let t = 0; t < L.k; t++) {
        const p = c * L.s + t * L.d
        next.set(p, (next.get(p) ?? 0) + cnt)
      }
    })
    cur = next
  }
  return Array.from({ length: n0 }, (_, i) => cur.get(i) ?? 0)
}
