// Hypothesis tests: p-values, power, sample size and multiple-comparison rules.
// Units are free: pass sigma and the difference in the same unit (the lesson uses accuracy points).
import { randn } from './prob'

/** Φ(z): area under the standard bell curve to the left of z (Hart's rational form, accurate to about 1e-15). */
export function normalCdf(z: number): number {
  const a = Math.abs(z)
  let c = 0
  if (a <= 37) {
    const e = Math.exp((-a * a) / 2)
    if (a < 7.07106781186547) {
      let u = 3.52624965998911e-2 * a + 0.700383064443688
      u = u * a + 6.37396220353165
      u = u * a + 33.912866078383
      u = u * a + 112.079291497871
      u = u * a + 221.213596169931
      u = u * a + 220.206867912376
      let v = 8.83883476483184e-2 * a + 1.75566716318264
      v = v * a + 16.064177579207
      v = v * a + 86.7807322029461
      v = v * a + 296.564248779674
      v = v * a + 637.333633378831
      v = v * a + 793.826512519948
      v = v * a + 440.413735824752
      c = (e * u) / v
    } else {
      let u = a + 0.65
      u = a + 4 / u
      u = a + 3 / u
      u = a + 2 / u
      u = a + 1 / u
      c = e / u / 2.506628274631
    }
  }
  return z > 0 ? 1 - c : c
}

const pdf = (z: number) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)

/** Φ⁻¹(p): the z that has area p to its left. Acklam's rational start, polished with Newton steps on Φ. */
export function normalInv(p: number): number {
  if (!(p > 0 && p < 1)) return p === 0 ? -Infinity : p === 1 ? Infinity : NaN
  const A = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239]
  const B = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1]
  const C = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
  const D = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416]
  const tail = (q: number) => (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1)
  let z: number
  if (p < 0.02425) z = tail(Math.sqrt(-2 * Math.log(p)))
  else if (p > 1 - 0.02425) z = -tail(Math.sqrt(-2 * Math.log(1 - p)))
  else {
    const q = p - 0.5
    const r = q * q
    z = ((((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q) / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1)
  }
  for (let i = 0; i < 2; i++) z -= (normalCdf(z) - p) / pdf(z)
  return z
}

/* ---------- One test: standard error, z score, p-value ---------- */

/** Standard error of (mean of group A) - (mean of group B): n examples in each group, per-example sd sigma. */
export const seDiff = (sigma: number, n: number) => sigma * Math.sqrt(2 / n)

/** Two-sided p-value of a z score: the area of the standard bell beyond ±|z|. */
export const pTwoSided = (z: number) => 2 * normalCdf(-Math.abs(z))

/** p-value of an observed difference d between two groups of n. */
export const pValue = (d: number, sigma: number, n: number) => pTwoSided(d / seDiff(sigma, n))

/** How many standard errors a difference must clear for a two-sided test at false alarm rate alpha (1.96 at 0.05). */
export const zCrit = (alpha: number) => normalInv(1 - alpha / 2)

/* ---------- Power and sample size ---------- */

/**
 * A two-sided test when the true difference is delta. The observed difference is Normal(delta, se²) and the
 * test rejects beyond ±cutoff, so power is the area above +cutoff plus the (usually tiny) area below -cutoff.
 */
export function powerParts(delta: number, sigma: number, n: number, alpha: number) {
  const se = seDiff(sigma, n)
  const cutoff = zCrit(alpha) * se
  const upper = normalCdf((delta - cutoff) / se)
  const lower = normalCdf((-cutoff - delta) / se)
  return { se, cutoff, upper, lower, power: upper + lower, miss: 1 - upper - lower }
}
export const power = (delta: number, sigma: number, n: number, alpha: number) => powerParts(delta, sigma, n, alpha).power

/** Textbook sample size per group: n = 2 sigma² (z_alpha/2 + z_power)² / delta². Not rounded. */
export const sampleSizeApprox = (delta: number, sigma: number, alpha: number, target = 0.8) => (2 * sigma * sigma * (zCrit(alpha) + normalInv(target)) ** 2) / (delta * delta)

/** Smallest whole n per group whose exact two-sided power reaches the target. */
export function sampleSizeFor(delta: number, sigma: number, alpha: number, target = 0.8) {
  if (delta === 0 || target <= alpha) return delta === 0 ? Infinity : 1
  let n = Math.max(1, Math.ceil(sampleSizeApprox(delta, sigma, alpha, target)))
  while (n > 1 && power(delta, sigma, n - 1, alpha) >= target) n--
  while (power(delta, sigma, n, alpha) < target) n++
  return n
}

/* ---------- Simulated experiments and their histogram ---------- */

/** One experiment: each model answers n questions, right with probability pNew or pOld. Returns accuracy(new) - accuracy(old) as a fraction. */
export function simulateDiff(n: number, pOld: number, pNew: number, r: () => number) {
  let a = 0
  let b = 0
  for (let i = 0; i < n; i++) {
    if (r() < pNew) a++
    if (r() < pOld) b++
  }
  return (a - b) / n
}

export type Bins = { e0: number; bw: number; count: number }

/**
 * Bins for values that live on a lattice (whole multiples of `step`). Each bin is centred on a lattice point
 * and spans an odd number of them, so no value ever lands on an edge and every bin holds equally many points.
 */
export function latticeBins(step: number, target: number, lo: number, hi: number): Bins {
  let k = Math.max(1, Math.round(target / step))
  if (k % 2 === 0) k += 1
  const bw = k * step
  const e0 = (Math.floor(lo / bw) - 0.5) * bw
  return { e0, bw, count: Math.ceil((hi - e0) / bw) }
}

export function histogram(xs: number[], b: Bins) {
  const h: number[] = new Array(b.count).fill(0)
  for (const x of xs) {
    const j = Math.floor((x - b.e0) / b.bw)
    if (j >= 0 && j < b.count) h[j]++
  }
  return h
}

/**
 * Fraction of values at least as far from zero as d (NaN when there are none). A value exactly at ±d counts half:
 * scores come in steps, and splitting ties is the standard way to compare a stepped count with a smooth tail area.
 */
export function shareBeyond(xs: number[], d: number) {
  if (!xs.length) return NaN
  const t = Math.abs(d)
  let k = 0
  for (const x of xs) {
    const a = Math.abs(x)
    if (a > t + 1e-9) k += 1
    else if (a >= t - 1e-9) k += 0.5
  }
  return k / xs.length
}

/* ---------- Many tests at once ---------- */

/** Chance of at least one false alarm among m independent true nulls, each tested at level alpha. */
export const anyFalseAlarm = (alpha: number, m: number) => 1 - (1 - alpha) ** m

/** p-values of m independent tests. The first `real` tests have a true effect worth `effect` standard errors, the rest have none. */
export function drawPValues(m: number, real: number, effect: number, r: () => number) {
  return Array.from({ length: m }, (_, i) => pTwoSided((i < real ? effect : 0) + randn(r)))
}

export type Rule = 'none' | 'bonferroni' | 'bh'
export const RULES: Rule[] = ['none', 'bonferroni', 'bh']

/** Benjamini-Hochberg: sort the p-values, find the last one at or under its own line (rank / m) × alpha. Returns that p-value, or 0 if none qualifies. */
export function bhCutoff(p: number[], alpha: number) {
  const s = [...p].sort((a, b) => a - b)
  let cut = 0
  s.forEach((v, i) => {
    if (v <= ((i + 1) / s.length) * alpha) cut = v
  })
  return cut
}

/** The largest p-value each rule still calls significant. */
export function threshold(p: number[], alpha: number, rule: Rule) {
  return rule === 'none' ? alpha : rule === 'bonferroni' ? alpha / p.length : bhCutoff(p, alpha)
}

/** Which tests each rule calls significant. */
export function reject(p: number[], alpha: number, rule: Rule) {
  const t = threshold(p, alpha, rule)
  return p.map((v) => t > 0 && v <= t)
}

/** Score a set of decisions when the first `real` tests are the real effects. */
export function tally(rej: boolean[], real: number) {
  let hits = 0
  let falseAlarms = 0
  rej.forEach((r, i) => {
    if (r && i < real) hits++
    else if (r) falseAlarms++
  })
  return { hits, falseAlarms, misses: Math.min(real, rej.length) - hits }
}

/** Long-run scorecard of one rule over many runs of p-values. */
export function scoreRuns(runs: number[][], real: number, alpha: number, rule: Rule) {
  let hits = 0
  let falseAlarms = 0
  let misses = 0
  let anyFalse = 0
  let wrongShare = 0
  for (const p of runs) {
    const t = tally(reject(p, alpha, rule), real)
    hits += t.hits
    falseAlarms += t.falseAlarms
    misses += t.misses
    if (t.falseAlarms > 0) anyFalse++
    if (t.hits + t.falseAlarms > 0) wrongShare += t.falseAlarms / (t.hits + t.falseAlarms)
  }
  const R = Math.max(1, runs.length)
  return { hits: hits / R, falseAlarms: falseAlarms / R, misses: misses / R, anyFalse: anyFalse / R, wrongShare: wrongShare / R }
}
