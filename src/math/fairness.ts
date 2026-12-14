// Group fairness: per-group rates, the four parity criteria, the identity that ties precision to the
// error rates and the base rate, and the per-group operating points that meet a chosen goal.

/** Complementary error function. Fractional error below 1.2e-7 everywhere, so far tails keep their relative accuracy. */
export function erfc(x: number) {
  const z = Math.abs(x)
  const t = 1 / (1 + 0.5 * z)
  const r =
    t *
    Math.exp(
      -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    )
  return x >= 0 ? r : 2 - r
}
/** Upper tail of the standard normal: the chance that Z is above z. */
export const upper = (z: number) => 0.5 * erfc(z / Math.SQRT2)
export const phi = (z: number) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)
export const sig = (z: number) => 1 / (1 + Math.exp(-z))
export const logitOf = (p: number) => Math.log(p / (1 - p))

/*
 * The score model, the same one as the metrics lesson, once per group: the model's logit is Normal(+d/2, 1) for
 * actual positives and Normal(-d/2, 1) for actual negatives, and the score is sigmoid(logit). A group is described
 * by its base rate pi (share of actual positives) and by d, how well the model separates its two classes.
 */
export type Group = { pi: number; d: number }
export type Rates = { sel: number; tpr: number; fpr: number; prec: number; acc: number }
export type CM = { tp: number; fp: number; fn: number; tn: number }

export const tprAtLogit = (u: number, d: number) => upper(u - d / 2)
export const fprAtLogit = (u: number, d: number) => upper(u + d / 2)
/** Share of actual positives with score at or above t. */
export const tprAt = (t: number, d: number) => tprAtLogit(logitOf(t), d)
/** Share of actual negatives with score at or above t. */
export const fprAt = (t: number, d: number) => fprAtLogit(logitOf(t), d)
/** Density of scores at s for a class whose logit is Normal(mu, 1). */
export const scoreDensity = (s: number, mu: number) => (s <= 0 || s >= 1 ? 0 : phi(logitOf(s) - mu) / (s * (1 - s)))
/** Area under the ROC curve for separation d: the chance a random positive outscores a random negative. */
export const auc = (d: number) => upper(-d / Math.SQRT2)

/** Selection rate: the share of the whole group that is predicted positive. */
export const selection = (tpr: number, fpr: number, pi: number) => pi * tpr + (1 - pi) * fpr
/** The identity at the centre of the lesson: precision from the two error rates and the base rate. */
export const precision = (tpr: number, fpr: number, pi: number) => (selection(tpr, fpr, pi) > 0 ? (pi * tpr) / selection(tpr, fpr, pi) : NaN)
export const accuracy = (tpr: number, fpr: number, pi: number) => pi * tpr + (1 - pi) * (1 - fpr)
export const ratesFrom = (tpr: number, fpr: number, pi: number): Rates => ({ sel: selection(tpr, fpr, pi), tpr, fpr, prec: precision(tpr, fpr, pi), acc: accuracy(tpr, fpr, pi) })
export const ratesAt = (t: number, g: Group) => ratesFrom(tprAt(t, g.d), fprAt(t, g.d), g.pi)
/** The identity solved for the false positive rate: what FPR a group needs to reach a given precision at a given TPR. */
export const fprForPrecision = (prec: number, tpr: number, pi: number) => (pi / (1 - pi)) * ((1 - prec) / prec) * tpr

/** Whole-number confusion matrix for n members of a group, predicting positive when score is at or above t. */
export function counts(t: number, g: Group, n = 1000): CM {
  const P = Math.round(g.pi * n)
  const tp = Math.round(P * tprAt(t, g.d))
  const fp = Math.round((n - P) * fprAt(t, g.d))
  return { tp, fn: P - tp, fp, tn: n - P - fp }
}
/** The same five rates read off a confusion matrix. A rate with an empty denominator is NaN. */
export function ratesOfCounts({ tp, fp, fn, tn }: CM): Rates {
  const n = tp + fp + fn + tn
  return { sel: (tp + fp) / n, tpr: tp + fn ? tp / (tp + fn) : NaN, fpr: fp + tn ? fp / (fp + tn) : NaN, prec: tp + fp ? tp / (tp + fp) : NaN, acc: (tp + tn) / n }
}

/* ---------- The four criteria ---------- */
export type Verdict = { gap: { sel: number; tpr: number; fpr: number; prec: number }; parity: boolean; opportunity: boolean; odds: boolean; predictive: boolean }
/** Which criteria two groups meet when a gap of at most tol counts as equal. */
export function criteria(a: Rates, b: Rates, tol = 0.02): Verdict {
  const gap = { sel: Math.abs(a.sel - b.sel), tpr: Math.abs(a.tpr - b.tpr), fpr: Math.abs(a.fpr - b.fpr), prec: Math.abs(a.prec - b.prec) }
  return { gap, parity: gap.sel <= tol, opportunity: gap.tpr <= tol, odds: gap.tpr <= tol && gap.fpr <= tol, predictive: gap.prec <= tol }
}

/* ---------- Solving for thresholds ---------- */
const LIM = 12 // logits beyond this approve everyone or no one

/** Root of a monotone function on [lo, hi] by bisection. With no sign change it returns the end that comes closer. */
function solve(f: (u: number) => number, lo: number, hi: number) {
  let flo = f(lo)
  const fhi = f(hi)
  if (!(flo * fhi < 0)) return Math.abs(flo) <= Math.abs(fhi) ? lo : hi
  for (let i = 0; i < 60; i++) {
    const m = (lo + hi) / 2
    const fm = f(m)
    if (fm * flo > 0) (lo = m), (flo = fm)
    else hi = m
  }
  return (lo + hi) / 2
}

export type Metric = 'sel' | 'tpr' | 'fpr' | 'prec'
/** Logit threshold at which a group's rate hits the target. Every one of these rates is monotone in the threshold. */
export const logitFor = (metric: Metric, target: number, g: Group) => solve((u) => ratesFrom(tprAtLogit(u, g.d), fprAtLogit(u, g.d), g.pi)[metric] - target, -LIM, LIM)
/** The same as a score threshold between 0 and 1. */
export const thresholdFor = (metric: Metric, target: number, g: Group) => sig(logitFor(metric, target, g))

/**
 * The logit threshold that maximizes a group's accuracy. Setting the derivative of accuracy to zero gives
 * pi * phi(u - d/2) = (1 - pi) * phi(u + d/2), and the ratio of the two densities is exp(u * d).
 */
export const bestLogit = (g: Group) => Math.max(-LIM, Math.min(LIM, Math.log((1 - g.pi) / g.pi) / Math.max(g.d, 1e-6)))

/** ROC curve as [FPR, TPR] pairs from (0, 0) to (1, 1). */
export function rocCurve(d: number, k = 200) {
  const pts: number[][] = [[0, 0]]
  for (let i = 0; i <= k; i++) {
    const u = 8 - (16 * i) / k
    pts.push([fprAtLogit(u, d), tprAtLogit(u, d)])
  }
  pts.push([1, 1])
  return pts
}

/* ---------- Choosing where to operate ---------- */
export type Goal = 'accuracy' | 'opportunity' | 'odds' | 'parity'
/**
 * One group's operating point. `t` is its score threshold. `mix` is the share of its decisions made by a coin flip
 * that approves with probability `coin` (zero unless equalized odds forces it), and `curve` is the point its
 * threshold alone would reach on its own ROC curve.
 */
export type Op = Rates & { t: number; mix: number; coin: number; curve: [number, number] }
export type Plan = { a: Op; b: Op; acc: number }

const opAt = (u: number, g: Group): Op => {
  const r = ratesFrom(tprAtLogit(u, g.d), fprAtLogit(u, g.d), g.pi)
  return { ...r, t: sig(u), mix: 0, coin: 0, curve: [r.fpr, r.tpr] }
}

/** Maximum of f on [lo, hi]: a grid search, then golden-section refinement around the best grid point. */
function argmax(f: (x: number) => number, lo: number, hi: number, n = 240) {
  let bi = 0
  let bv = -Infinity
  for (let i = 0; i <= n; i++) {
    const v = f(lo + ((hi - lo) * i) / n)
    if (v > bv) (bv = v), (bi = i)
  }
  let a = lo + ((hi - lo) * Math.max(0, bi - 1)) / n
  let b = lo + ((hi - lo) * Math.min(n, bi + 1)) / n
  const k = (Math.sqrt(5) - 1) / 2
  for (let i = 0; i < 40; i++) {
    const x1 = b - k * (b - a)
    const x2 = a + k * (b - a)
    if (f(x1) < f(x2)) a = x1
    else b = x2
  }
  return (a + b) / 2
}

/**
 * Per-group operating points with the highest overall accuracy that meet the goal exactly.
 * wA is group A's share of the population.
 *  - accuracy: each group at its own most accurate threshold.
 *  - opportunity: equal true positive rates.
 *  - parity: equal selection rates.
 *  - odds: equal true and false positive rates. Both groups must sit on one point, and the best such point lies on
 *    the lower ROC curve. The group with the higher curve reaches it by replacing a share of its decisions with a
 *    coin flip: its own curve point P, moved straight toward the chance diagonal until it lands on the target.
 */
export function operate(goal: Goal, a: Group, b: Group, wA = 0.5): Plan {
  const wB = 1 - wA
  const plan = (x: Op, y: Op): Plan => ({ a: x, b: y, acc: wA * x.acc + wB * y.acc })
  if (goal === 'accuracy') return plan(opAt(bestLogit(a), a), opAt(bestLogit(b), b))
  if (goal === 'opportunity') {
    // TPR = upper(u - d/2), so equal TPR means the same z = u - d/2 in both groups.
    const at = (z: number) => plan(opAt(z + a.d / 2, a), opAt(z + b.d / 2, b))
    return at(argmax((z) => at(z).acc, -6, 6))
  }
  if (goal === 'parity') {
    const at = (u: number) => {
      const x = opAt(u, a)
      return plan(x, opAt(logitFor('sel', x.sel, b), b))
    }
    return at(argmax((u) => at(u).acc, -8, 8))
  }
  const aLow = a.d <= b.d
  const lo = aLow ? a : b
  const hi = aLow ? b : a
  // On one shared point, overall accuracy is that of a single population whose base rate is the weighted average.
  const u = bestLogit({ pi: wA * a.pi + wB * b.pi, d: lo.d })
  const low = opAt(u, lo)
  const sum = low.tpr + low.fpr
  const uh = solve((v) => tprAtLogit(v, hi.d) + fprAtLogit(v, hi.d) - sum, -LIM, LIM)
  const P: [number, number] = [fprAtLogit(uh, hi.d), tprAtLogit(uh, hi.d)]
  const k = P[1] - low.tpr
  const mix = k > 1e-9 ? k / ((low.tpr - low.fpr) / 2 + k) : 0
  const high: Op = { ...ratesFrom(low.tpr, low.fpr, hi.pi), t: sig(uh), mix, coin: sum / 2, curve: P }
  return aLow ? plan(low, high) : plan(high, low)
}
