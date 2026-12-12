// Convolution (as deep-learning libraries define it: cross-correlation, no kernel flip), padding, stride and pooling.
import type { Mat, Vec } from './linalg'

/** Output length along one axis: ⌊(n + 2p − k)/s⌋ + 1 (0 if the kernel does not fit). */
export const outSize = (n: number, k: number, p: number, s: number) => Math.max(0, Math.floor((n + 2 * p - k) / s) + 1)

/** 1D: y_i = Σ_j k_j x_{i·s + j − p}, with zeros outside the signal. */
export function conv1d(x: Vec, k: Vec, p = 0, s = 1): Vec {
  const n = outSize(x.length, k.length, p, s)
  return Array.from({ length: n }, (_, i) => k.reduce((acc, kj, j) => acc + kj * (x[i * s + j - p] ?? 0), 0))
}

/** Value of the zero-padded image at (r, c), where r and c index the unpadded image. */
const at = (X: Mat, r: number, c: number) => (r >= 0 && r < X.length && c >= 0 && c < X[0].length ? X[r][c] : 0)

/** The k×k window that produces output cell (i, j): input coordinates, input values, kernel values and products. */
export function windowAt(X: Mat, K: Mat, p: number, s: number, i: number, j: number) {
  const cells: { r: number; c: number; x: number; k: number; prod: number; pad: boolean }[] = []
  for (let a = 0; a < K.length; a++)
    for (let b = 0; b < K[0].length; b++) {
      const r = i * s + a - p
      const c = j * s + b - p
      const x = at(X, r, c)
      cells.push({ r, c, x, k: K[a][b], prod: x * K[a][b], pad: r < 0 || c < 0 || r >= X.length || c >= X[0].length })
    }
  return { cells, sum: cells.reduce((acc, q) => acc + q.prod, 0) }
}

/** 2D: Y_ij = Σ_a Σ_b K_ab · X_{i·s + a − p, j·s + b − p}. */
export function conv2d(X: Mat, K: Mat, p = 0, s = 1): Mat {
  const H = outSize(X.length, K.length, p, s)
  const W = outSize(X[0].length, K[0].length, p, s)
  return Array.from({ length: H }, (_, i) => Array.from({ length: W }, (_, j) => windowAt(X, K, p, s, i, j).sum))
}

/** Max or average pooling with a size×size window and the given stride (no padding). Also returns the arg-max positions. */
export function pool2d(X: Mat, size: number, stride: number, mode: 'max' | 'avg') {
  const H = outSize(X.length, size, 0, stride)
  const W = outSize(X[0].length, size, 0, stride)
  const arg: [number, number][][] = []
  const Y = Array.from({ length: H }, (_, i) => {
    arg.push([])
    return Array.from({ length: W }, (_, j) => {
      let best = -Infinity
      let bi: [number, number] = [i * stride, j * stride]
      let sum = 0
      for (let a = 0; a < size; a++)
        for (let b = 0; b < size; b++) {
          const v = X[i * stride + a][j * stride + b]
          sum += v
          if (v > best) (best = v), (bi = [i * stride + a, j * stride + b])
        }
      arg[i].push(bi)
      return mode === 'max' ? best : sum / (size * size)
    })
  })
  return { Y, arg }
}

export const KERNELS: Record<string, Mat> = {
  Identity: [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ],
  'Edge x': [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  'Edge y': [
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
  ],
  Blur: [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  Sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
}

/** A 10×10 test image: a bright square and a horizontal bar on a dark background. */
export function testImage(): Mat {
  return Array.from({ length: 10 }, (_, r) => Array.from({ length: 10 }, (_, c) => ((r >= 2 && r <= 5 && c >= 2 && c <= 5) || (r === 8 && c >= 1 && c <= 8) ? 1 : 0)))
}
