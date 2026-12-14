// Bootstrap: resampling with replacement, percentile intervals and paired model comparison.
// Every function is pure. Randomness always comes from a generator `r` passed in (seeded mulberry32).

export const meanOf = (xs: number[]) => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : NaN)

/** Sample standard deviation (divides by n − 1). */
export function sdOf(xs: number[]) {
  if (xs.length < 2) return NaN
  const m = meanOf(xs)
  return Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / (xs.length - 1))
}

/** Middle value of the sorted list; the average of the two middle values when n is even. */
export function medianOf(xs: number[]) {
  if (!xs.length) return NaN
  const s = [...xs].sort((a, b) => a - b)
  const h = s.length >> 1
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2
}

/** Pearson correlation r. NaN when either column has no spread (r is undefined there). */
export function correlation(xs: number[], ys: number[]) {
  const mx = meanOf(xs)
  const my = meanOf(ys)
  let sxy = 0
  let sxx = 0
  let syy = 0
  for (let i = 0; i < xs.length; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my)
    sxx += (xs[i] - mx) ** 2
    syy += (ys[i] - my) ** 2
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN
}

/* ---------- Resampling with replacement ---------- */

/** One bootstrap resample: n picks from the positions 0..n−1, each pick uniform over all n. */
export function resampleIndices(n: number, r: () => number) {
  return Array.from({ length: n }, () => Math.min(n - 1, Math.floor(r() * n)))
}

/** How many times each original position was picked. */
export function pickCounts(idx: number[], n: number) {
  const c = Array<number>(n).fill(0)
  for (const i of idx) c[i]++
  return c
}

/** Share of the original points that never appear in the resample. */
export const leftOutShare = (idx: number[], n: number) => pickCounts(idx, n).filter((c) => c === 0).length / n

/** Chance that one given point is missed by all n picks: (1 − 1/n)^n, which tends to 1/e ≈ 0.368. */
export const probLeftOut = (n: number) => (1 - 1 / n) ** n

/** Every ordered resample of n points (n^n of them). Only for tiny n, to check results by hand. */
export function allResamples(n: number) {
  if (n > 6) throw new Error('allResamples is only for n ≤ 6')
  const out: number[][] = []
  const total = n ** n
  for (let k = 0; k < total; k++) {
    const idx: number[] = []
    for (let j = 0, q = k; j < n; j++, q = Math.floor(q / n)) idx.push(q % n)
    out.push(idx)
  }
  return out
}

/* ---------- Statistics and their bootstrap piles ---------- */

export type StatId = 'mean' | 'median' | 'corr'

/** Mean or median of the second column, or the correlation between the two columns. */
export function statistic(id: StatId, xs: number[], ys: number[]) {
  return id === 'mean' ? meanOf(ys) : id === 'median' ? medianOf(ys) : correlation(xs, ys)
}

/**
 * B bootstrap values of a statistic. Whole rows (x_i, y_i) are resampled together.
 * A resample on which the statistic is undefined (correlation with no spread) is drawn again.
 */
export function bootstrapStat(id: StatId, xs: number[], ys: number[], B: number, r: () => number) {
  const n = ys.length
  const out: number[] = []
  let guard = 0
  while (out.length < B && guard++ < 20 * B) {
    const idx = resampleIndices(n, r)
    const v = statistic(id, idx.map((i) => xs[i]), idx.map((i) => ys[i]))
    if (!isNaN(v)) out.push(v)
  }
  return out
}

/* ---------- Intervals ---------- */

/** Quantile q of an already sorted list: linear interpolation at position (B − 1)·q. */
export function quantile(sorted: number[], q: number) {
  if (!sorted.length) return NaN
  const h = (sorted.length - 1) * Math.max(0, Math.min(1, q))
  const lo = Math.floor(h)
  const hi = Math.min(sorted.length - 1, lo + 1)
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo])
}

/** Percentile interval: cut (1 − level)/2 of the pile off each end. */
export function percentileInterval(stats: number[], level: number) {
  const s = [...stats].sort((a, b) => a - b)
  const tail = (1 - level) / 2
  return { lo: quantile(s, tail), hi: quantile(s, 1 - tail), tail }
}

/** Inverse of the standard Normal cumulative distribution (Acklam's rational approximation). */
export function normalQuantile(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
  const pl = 0.02425
  if (p <= 0) return -Infinity
  if (p >= 1) return Infinity
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p))
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  }
  if (p > 1 - pl) return -normalQuantile(1 - p)
  const q = p - 0.5
  const t = q * q
  return ((((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) * t + a[5]) * q) / (((((b[0] * t + b[1]) * t + b[2]) * t + b[3]) * t + b[4]) * t + 1)
}

/** z such that the middle `level` of a Normal curve lies within ±z standard deviations (1.96 for 95%). */
export const zFor = (level: number) => normalQuantile(1 - (1 - level) / 2)

/** Textbook interval for a mean: x̄ ± z·s/√n. */
export function normalInterval(xs: number[], level: number) {
  const m = meanOf(xs)
  const se = sdOf(xs) / Math.sqrt(xs.length)
  const z = zFor(level)
  return { lo: m - z * se, hi: m + z * se, se, z }
}

/* ---------- Histograms ---------- */

export type Bins = { e0: number; bw: number; k: number }

/**
 * About `target` bins covering [lo, hi]. When the values can only land on a grid of spacing `step`
 * (a mean of n whole numbers moves in steps of 1/n), the bin width is a whole number of steps and the
 * edges sit halfway between grid points, so no bar gets more grid points than its neighbour.
 */
export function gridBins(lo: number, hi: number, target: number, step?: number): Bins {
  if (!step) {
    const bw = (hi - lo) / target
    return { e0: lo, bw, k: target }
  }
  const bw = Math.max(1, Math.round((hi - lo) / target / step)) * step
  const e0 = (Math.floor(lo / step + 1e-9) - 0.5) * step
  return { e0, bw, k: Math.max(1, Math.ceil((hi - e0) / bw - 1e-9)) }
}

/** Counts per bin; values outside the bins are ignored. */
export function histogram(xs: number[], { e0, bw, k }: Bins) {
  const c = Array<number>(k).fill(0)
  for (const x of xs) {
    const j = Math.floor((x - e0) / bw)
    if (j >= 0 && j < k) c[j]++
  }
  return c
}

/* ---------- Datasets (seeded, so Reset reproduces them) ---------- */

/** n waiting times in whole minutes: mostly short, a few long (a lopsided sample). */
export function waitTimes(n: number, r: () => number) {
  return Array.from({ length: n }, () => Math.min(30, 1 + Math.floor(-6 * Math.log(1 - r()))))
}

/** Two columns for n students: hours studied (in halves) and exam score (whole points). */
export function studyData(n: number, r: () => number) {
  const hours: number[] = []
  const score: number[] = []
  for (let i = 0; i < n; i++) {
    const h = Math.round((1 + 9 * r()) * 2) / 2
    // Sum of three uniforms: a bell-ish noise of sd 9 without needing a Normal sampler.
    const noise = (r() + r() + r() - 1.5) * 18
    hours.push(h)
    score.push(Math.max(0, Math.min(100, Math.round(42 + 4.2 * h + noise))))
  }
  return { hours, score }
}

/* ---------- Two models on one test set ---------- */

export type TestSet = { a: number[]; b: number[] }

/**
 * A test set of n examples with 1 = right, 0 = wrong for models A and B.
 * B is right on about accB of them, A beats B by about `gap`, and exactly one of the two is right on
 * about `disagree` of them. Counts are rounded to whole examples, then the order is shuffled.
 */
export function makeTestSet(n: number, accB: number, gap: number, disagree: number, r: () => number): TestSet {
  const nd = Math.max(0, Math.min(n, Math.round(n * disagree)))
  const onlyA = Math.max(0, Math.min(nd, Math.round((nd + n * gap) / 2)))
  const onlyB = nd - onlyA
  const both = Math.max(0, Math.min(n - nd, Math.round(n * accB) - onlyB))
  const cells: [number, number][] = []
  for (let i = 0; i < n; i++) cells.push(i < both ? [1, 1] : i < both + onlyA ? [1, 0] : i < both + nd ? [0, 1] : [0, 0])
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[cells[i], cells[j]] = [cells[j], cells[i]]
  }
  return { a: cells.map((c) => c[0]), b: cells.map((c) => c[1]) }
}

/** The four kinds of test example. */
export function cellCounts({ a, b }: TestSet) {
  const c = { both: 0, onlyA: 0, onlyB: 0, neither: 0 }
  for (let i = 0; i < a.length; i++) c[a[i] && b[i] ? 'both' : a[i] ? 'onlyA' : b[i] ? 'onlyB' : 'neither']++
  return c
}

/**
 * B bootstrap values of accuracy(A) − accuracy(B).
 * paired: one set of n picks, and both models are scored on those same examples.
 * unpaired: A is scored on one set of picks and B on another, which throws away the link between them.
 */
export function accuracyDiffs({ a, b }: TestSet, B: number, paired: boolean, r: () => number) {
  const n = a.length
  const out: number[] = []
  for (let k = 0; k < B; k++) {
    let s = 0
    if (paired)
      for (let i = 0; i < n; i++) {
        const j = Math.min(n - 1, Math.floor(r() * n))
        s += a[j] - b[j]
      }
    else {
      for (let i = 0; i < n; i++) s += a[Math.min(n - 1, Math.floor(r() * n))]
      for (let i = 0; i < n; i++) s -= b[Math.min(n - 1, Math.floor(r() * n))]
    }
    out.push(s / n)
  }
  return out
}
