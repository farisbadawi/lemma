// Classifier evaluation: confusion matrices, precision/recall, ROC and PR curves, AUC, calibration.
import { mulberry32, randn } from './prob'

/** Standard normal CDF Φ(z) via the Abramowitz–Stegun erf approximation (error below 1.5e-7). */
export function Phi(z: number) {
  const x = Math.abs(z) / Math.SQRT2
  const t = 1 / (1 + 0.3275911 * x)
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
  return z >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf)
}
export const phi = (z: number) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)
export const sig = (z: number) => 1 / (1 + Math.exp(-z))
export const logitOf = (p: number) => Math.log(p / (1 - p))

/*
 * The score model used throughout the lesson: the classifier's logit is Normal(+d/2, 1) for positives and
 * Normal(−d/2, 1) for negatives, and its score is σ(logit). d is the separation; d = 0 means no skill.
 */

/** Fraction of positives with score ≥ t (true positive rate, recall). */
export const tprAt = (t: number, d: number) => 1 - Phi(logitOf(t) - d / 2)
/** Fraction of negatives with score ≥ t (false positive rate). */
export const fprAt = (t: number, d: number) => 1 - Phi(logitOf(t) + d / 2)

/** Density of scores at s for a class whose logit is Normal(mu, 1): change of variables from logit to σ(logit). */
export const scoreDensity = (s: number, mu: number) => (s <= 0 || s >= 1 ? 0 : phi(logitOf(s) - mu) / (s * (1 - s)))

export type CM = { tp: number; fp: number; fn: number; tn: number }

/** Whole-number confusion matrix for a population of N with prevalence pi, predicting positive when score ≥ t. */
export function counts(t: number, d: number, pi: number, N = 1000): CM {
  const P = Math.round(pi * N)
  const Nn = N - P
  const tp = Math.round(P * tprAt(t, d))
  const fp = Math.round(Nn * fprAt(t, d))
  return { tp, fn: P - tp, fp, tn: Nn - fp }
}

/** Every rate derived from a confusion matrix. Precision is NaN when nothing is predicted positive. */
export function rates({ tp, fp, fn, tn }: CM) {
  const precision = tp + fp ? tp / (tp + fp) : NaN
  const recall = tp + fn ? tp / (tp + fn) : NaN
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
  return { precision, recall, fpr: fp + tn ? fp / (fp + tn) : NaN, specificity: fp + tn ? tn / (fp + tn) : NaN, f1, accuracy: (tp + tn) / (tp + fp + fn + tn) }
}

/** ROC curve as [FPR, TPR] pairs, sweeping the logit threshold from high to low; starts at (0, 0) and ends at (1, 1). */
export function rocPoints(d: number, k = 600) {
  const pts: number[][] = [[0, 0]]
  for (let i = 0; i <= k; i++) {
    const u = 9 - (18 * i) / k
    pts.push([1 - Phi(u + d / 2), 1 - Phi(u - d / 2), sig(u)])
  }
  pts.push([1, 1])
  return pts
}

/** Area under a polyline of [x, y] points by the trapezoid rule (x must be non-decreasing). */
export function trapz(pts: number[][]) {
  let a = 0
  for (let i = 1; i < pts.length; i++) a += ((pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1])) / 2
  return a
}

/** AUC for the normal score model: P(positive logit > negative logit), and the difference is Normal(d, 2). */
export const aucNormal = (d: number) => Phi(d / Math.SQRT2)

/** Empirical AUC: the fraction of (positive, negative) pairs ranked correctly, ties counting one half. */
export function aucRank(pos: number[], neg: number[]) {
  const all = [...pos.map((s) => ({ s, p: 1 })), ...neg.map((s) => ({ s, p: 0 }))].sort((a, b) => a.s - b.s)
  let negBelow = 0
  let good = 0
  for (let i = 0; i < all.length; ) {
    let j = i
    let np = 0
    let nn = 0
    while (j < all.length && all[j].s === all[i].s) (all[j].p ? np++ : nn++), j++
    good += np * (negBelow + nn / 2)
    negBelow += nn
    i = j
  }
  return good / (pos.length * neg.length)
}

/** Empirical ROC from samples as [FPR, TPR] pairs (thresholds at every distinct score). */
export function rocFromSample(pos: number[], neg: number[]) {
  const ts = [...new Set([...pos, ...neg])].sort((a, b) => b - a)
  const pts = [[0, 0]]
  for (const t of ts) pts.push([neg.filter((s) => s >= t).length / neg.length, pos.filter((s) => s >= t).length / pos.length])
  return pts
}

/** Precision–recall curve as [recall, precision, threshold] for prevalence pi, sweeping the threshold from high to low. */
export function prPoints(d: number, pi: number, k = 600) {
  const pts: number[][] = []
  for (let i = 0; i <= k; i++) {
    const u = 9 - (18 * i) / k
    const tpr = 1 - Phi(u - d / 2)
    const fpr = 1 - Phi(u + d / 2)
    const den = pi * tpr + (1 - pi) * fpr
    pts.push([tpr, den > 0 ? (pi * tpr) / den : 1, sig(u)])
  }
  return pts
}

/** Average precision: Σ (R_k − R_{k−1}) · P_k, the step-wise area under the PR curve. */
export function averagePrecision(pr: number[][]) {
  let ap = 0
  for (let i = 1; i < pr.length; i++) ap += (pr[i][0] - pr[i - 1][0]) * pr[i][1]
  return ap
}

/* ---------- Calibration ---------- */

/** A sample where the true probability of the label is σ(z), z ~ Normal(0, spread²). Returns z and the labels. */
export function calibrationSample(n: number, seed: number, spread = 1.5) {
  const r = mulberry32(seed)
  const z: number[] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const zi = spread * randn(r)
    z.push(zi)
    y.push(r() < sig(zi) ? 1 : 0)
  }
  return { z, y }
}

export type Bin = { lo: number; hi: number; n: number; conf: number; acc: number }

/** Reliability diagram: in each probability bin, the average prediction (conf) and the observed fraction of positives (acc). */
export function reliability(p: number[], y: number[], bins = 10): Bin[] {
  const out: Bin[] = Array.from({ length: bins }, (_, k) => ({ lo: k / bins, hi: (k + 1) / bins, n: 0, conf: 0, acc: 0 }))
  p.forEach((pi, i) => {
    const b = out[Math.min(bins - 1, Math.floor(pi * bins))]
    b.n++
    b.conf += pi
    b.acc += y[i]
  })
  for (const b of out) if (b.n) (b.conf /= b.n), (b.acc /= b.n)
  return out
}

/** Expected calibration error: Σ (n_b / n) · |acc_b − conf_b|. */
export function ece(bins: Bin[]) {
  const n = bins.reduce((s, b) => s + b.n, 0)
  return bins.reduce((s, b) => s + (b.n / n) * Math.abs(b.acc - b.conf), 0)
}

/** Mean negative log-likelihood of labels y under probabilities σ(l / T). */
export function nll(l: number[], y: number[], T: number) {
  let s = 0
  for (let i = 0; i < l.length; i++) {
    const z = l[i] / T
    // −log σ(z) = log(1 + e^{−z}), computed stably
    s += y[i] ? Math.max(-z, 0) + Math.log1p(Math.exp(-Math.abs(z))) : Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)))
  }
  return s / l.length
}

/** Temperature scaling: the T that minimizes NLL, by golden-section search on a = 1/T (NLL is convex in a). */
export function fitTemperature(l: number[], y: number[]) {
  let a = 0.1
  let b = 6
  const g = (Math.sqrt(5) - 1) / 2
  let c = b - g * (b - a)
  let d = a + g * (b - a)
  for (let k = 0; k < 80; k++) {
    if (nll(l, y, 1 / c) < nll(l, y, 1 / d)) b = d
    else a = c
    c = b - g * (b - a)
    d = a + g * (b - a)
  }
  return 2 / (a + b)
}
