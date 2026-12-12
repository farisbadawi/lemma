// Sums, products and index helpers for the notation lesson.

export type TermKey = 'i' | 'sq' | 'pow2' | 'recip' | 'data'

/** The example data vector x = (x_1, ..., x_8). Index 1 is the first entry. */
export const DATA = [3, 1, 4, 1, 5, 9, 2, 6]

/** Value of the term a_i for index i. Returns NaN where the term is undefined (1/0, or a data index out of range). */
export function term(k: TermKey, i: number, data: number[] = DATA): number {
  switch (k) {
    case 'i':
      return i
    case 'sq':
      return i * i
    case 'pow2':
      return Math.pow(2, i)
    case 'recip':
      return i === 0 ? NaN : 1 / i
    case 'data':
      return i >= 1 && i <= data.length ? data[i - 1] : NaN
  }
}

/** Indices m, m+1, ..., n. Empty when n < m. */
export const range = (m: number, n: number) => (n < m ? [] : Array.from({ length: n - m + 1 }, (_, k) => m + k))

/** Running totals after each index: the loop `total = start; for i in m..n: total = total op a_i`. */
export function running(op: 'sum' | 'prod', f: (i: number) => number, m: number, n: number): number[] {
  let acc = op === 'sum' ? 0 : 1
  return range(m, n).map((i) => (acc = op === 'sum' ? acc + f(i) : acc * f(i)))
}

/** Σ_{i=m}^{n} f(i). The empty sum is 0. */
export const sum = (f: (i: number) => number, m: number, n: number) => running('sum', f, m, n).at(-1) ?? 0
/** Π_{i=m}^{n} f(i). The empty product is 1. */
export const prod = (f: (i: number) => number, m: number, n: number) => running('prod', f, m, n).at(-1) ?? 1

/** 1-based index of the largest entry (first one on ties). */
export function argmax(x: number[]) {
  let b = 0
  for (let i = 1; i < x.length; i++) if (x[i] > x[b]) b = i
  return b + 1
}

/** Σ_i Σ_j A_ij over rows 1..m, columns 1..n, optionally only cells with j ≤ i. Also returns row and column partial sums. */
export function doubleSum(A: number[][], m: number, n: number, lower = false) {
  const on = (i: number, j: number) => i < m && j < n && (!lower || j <= i)
  const rowSums = A.slice(0, m).map((r, i) => r.reduce((s, v, j) => s + (on(i, j) ? v : 0), 0))
  const colSums = range(0, n - 1).map((j) => A.slice(0, m).reduce((s, r, i) => s + (on(i, j) ? r[j] : 0), 0))
  const total = rowSums.reduce((a, b) => a + b, 0)
  return { on, rowSums, colSums, total }
}
