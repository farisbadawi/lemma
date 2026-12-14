import { describe, expect, it } from 'vitest'
import { accuracy, auc, bestLogit, counts, criteria, fprAt, fprForPrecision, logitFor, operate, precision, ratesAt, ratesFrom, ratesOfCounts, rocCurve, selection, sig, thresholdFor, tprAt, upper, type Group } from './fairness'

const A: Group = { pi: 0.5, d: 2.5 }
const B: Group = { pi: 0.2, d: 1.5 }

describe('normal tail', () => {
  it('matches table values, including far in the tail', () => {
    expect(upper(0)).toBeCloseTo(0.5, 6)
    expect(upper(1.96)).toBeCloseTo(0.025, 4)
    expect(upper(-1)).toBeCloseTo(0.8413, 4)
    // P(Z > 6) = 9.866e-10: the relative error must stay small where the absolute value is tiny.
    expect(upper(6) / 9.866e-10).toBeCloseTo(1, 3)
  })
  it('gives the error rates of the score model at threshold 0.5', () => {
    // logit(0.5) = 0, so TPR = P(Z > -d/2) and FPR = P(Z > d/2). For d = 2.5 that is Phi(1.25) = 0.8944.
    expect(tprAt(0.5, 2.5)).toBeCloseTo(0.8944, 4)
    expect(fprAt(0.5, 2.5)).toBeCloseTo(0.1056, 4)
    expect(tprAt(0.5, 1.5)).toBeCloseTo(0.7734, 4)
    expect(auc(2.5)).toBeCloseTo(0.9615, 3) // Phi(2.5 / sqrt 2) = Phi(1.768)
  })
})

describe('rates and the precision identity', () => {
  it('reproduces the worked example from counts', () => {
    // Group B: 100 applicants, 20 would repay; 16 of them and 16 of the other 80 are approved.
    const r = ratesOfCounts({ tp: 16, fn: 4, fp: 16, tn: 64 })
    expect(r.sel).toBeCloseTo(0.32, 12)
    expect(r.tpr).toBeCloseTo(0.8, 12)
    expect(r.fpr).toBeCloseTo(0.2, 12)
    expect(r.prec).toBeCloseTo(0.5, 12)
    expect(r.acc).toBeCloseTo(0.8, 12)
  })
  it('gets the same numbers from the error rates and the base rate alone', () => {
    expect(precision(0.8, 0.2, 0.5)).toBeCloseTo(0.8, 12) // 0.40 / (0.40 + 0.10)
    expect(precision(0.8, 0.2, 0.2)).toBeCloseTo(0.5, 12) // 0.16 / (0.16 + 0.16)
    expect(selection(0.8, 0.2, 0.2)).toBeCloseTo(0.32, 12)
    expect(accuracy(0.8, 0.2, 0.2)).toBeCloseTo(0.8, 12) // 0.16 + 0.8 * 0.8
    expect(precision(0, 0, 0.3)).toBeNaN() // nobody approved: precision has no denominator
  })
  it('rounds to whole applicants the way Figure 1 shows them', () => {
    expect(counts(0.5, A)).toEqual({ tp: 447, fn: 53, fp: 53, tn: 447 })
    // B: 200 positives with TPR 0.7734 and 800 negatives with FPR 0.2266.
    expect(counts(0.5, B)).toEqual({ tp: 155, fn: 45, fp: 181, tn: 619 })
    expect(ratesOfCounts(counts(0.5, B)).prec).toBeCloseTo(155 / 336, 12)
  })
  it('solves the identity for the false positive rate', () => {
    // Base rate 0.2, TPR 0.8, target precision 0.8: 16 true positives allow only 4 false ones out of 80.
    expect(fprForPrecision(0.8, 0.8, 0.2)).toBeCloseTo(0.05, 12)
    expect(precision(0.8, fprForPrecision(0.8, 0.8, 0.2), 0.2)).toBeCloseTo(0.8, 12)
  })
})

describe('criteria', () => {
  const a = ratesFrom(0.8, 0.2, 0.5)
  it('equal error rates with different base rates: odds hold, parity and precision do not', () => {
    const v = criteria(a, ratesFrom(0.8, 0.2, 0.2))
    expect([v.parity, v.opportunity, v.odds, v.predictive]).toEqual([false, true, true, false])
    expect(v.gap.sel).toBeCloseTo(0.18, 12)
    expect(v.gap.prec).toBeCloseTo(0.3, 12)
  })
  it('equal base rates and equal error rates: everything holds', () => {
    const v = criteria(a, ratesFrom(0.8, 0.2, 0.5))
    expect(v.parity && v.opportunity && v.odds && v.predictive).toBe(true)
  })
  it('respects the tolerance and needs both rates for equalized odds', () => {
    const v = criteria(a, ratesFrom(0.81, 0.3, 0.5))
    expect(v.opportunity).toBe(true) // TPR gap 0.01
    expect(v.odds).toBe(false) // FPR gap 0.10
    expect(criteria(a, ratesFrom(0.81, 0.3, 0.5), 0.2).odds).toBe(true)
  })
})

describe('thresholds', () => {
  it('finds the threshold for a target rate and returns it on a round trip', () => {
    expect(thresholdFor('tpr', tprAt(0.37, 1.5), B)).toBeCloseTo(0.37, 6)
    expect(thresholdFor('fpr', fprAt(0.8, 2.5), A)).toBeCloseTo(0.8, 6)
    const t = thresholdFor('sel', 0.5, B)
    expect(ratesAt(t, B).sel).toBeCloseTo(0.5, 8)
  })
  it('matching precision across base rates forces the error rates apart', () => {
    const a = ratesAt(0.5, { pi: 0.5, d: 1.68 })
    const gb = { pi: 0.2, d: 1.68 }
    const b = ratesAt(thresholdFor('prec', a.prec, gb), gb)
    expect(b.prec).toBeCloseTo(a.prec, 8)
    expect(b.tpr).toBeLessThan(a.tpr - 0.3)
    expect(b.fpr).toBeLessThan(a.fpr - 0.1)
    // The identity gives the same FPR that the search found.
    expect(fprForPrecision(a.prec, b.tpr, 0.2)).toBeCloseTo(b.fpr, 8)
  })
  it('returns the nearest end when the target cannot be reached', () => {
    // Approving everyone already gives precision 0.6 in a group with base rate 0.6, so 0.3 is out of reach.
    expect(logitFor('prec', 0.3, { pi: 0.6, d: 1.5 })).toBe(-12)
  })
  it('has the most accurate threshold in closed form', () => {
    expect(bestLogit(A)).toBeCloseTo(0, 12) // balanced classes: cut at score 0.5
    expect(bestLogit(B)).toBeCloseTo(Math.log(4) / 1.5, 12) // 0.9242
    const u = bestLogit(B)
    const acc = (v: number) => ratesAt(sig(v), B).acc
    expect(acc(u)).toBeGreaterThan(acc(u + 0.05))
    expect(acc(u)).toBeGreaterThan(acc(u - 0.05))
  })
})

describe('operating points for a goal', () => {
  const plans = { accuracy: operate('accuracy', A, B), opportunity: operate('opportunity', A, B), parity: operate('parity', A, B), odds: operate('odds', A, B) }
  it('meets each goal exactly', () => {
    expect(plans.opportunity.a.tpr).toBeCloseTo(plans.opportunity.b.tpr, 9)
    expect(plans.parity.a.sel).toBeCloseTo(plans.parity.b.sel, 9)
    expect(plans.odds.a.tpr).toBeCloseTo(plans.odds.b.tpr, 9)
    expect(plans.odds.a.fpr).toBeCloseTo(plans.odds.b.fpr, 9)
  })
  it('never beats the unconstrained accuracy, and reports the average of the two groups', () => {
    for (const p of Object.values(plans)) {
      expect(p.acc).toBeLessThanOrEqual(plans.accuracy.acc + 1e-12)
      expect(p.acc).toBeCloseTo((p.a.acc + p.b.acc) / 2, 12)
    }
    // A alone: 0.8944. B alone at logit 0.9242: 0.2 * 0.4309 + 0.8 * 0.9530 = 0.8486. Average 0.8715.
    expect(plans.accuracy.acc).toBeCloseTo(0.8715, 3)
  })
  it('puts the equalized-odds point on the lower curve, where a pooled base rate of 0.35 is most accurate', () => {
    // logit ln(0.65/0.35)/1.5 = 0.4127 on the d = 1.5 curve: TPR = Phi(0.3373) = 0.6321, FPR = 1 - Phi(1.1627) = 0.1225.
    expect(plans.odds.b.tpr).toBeCloseTo(0.6321, 3)
    expect(plans.odds.b.fpr).toBeCloseTo(0.1225, 3)
    expect(plans.odds.acc).toBeCloseTo(0.35 * 0.6321 + 0.65 * (1 - 0.1225), 3)
    expect(plans.odds.b.mix).toBe(0)
  })
  it('gets the better-served group there by mixing its own curve point with a coin flip', () => {
    const { a } = plans.odds
    expect(a.mix).toBeGreaterThan(0)
    expect(a.mix).toBeLessThan(1)
    const [f, t] = a.curve
    expect(t).toBeCloseTo(tprAt(a.t, A.d), 9) // the curve point really is on A's curve
    expect((1 - a.mix) * t + a.mix * a.coin).toBeCloseTo(a.tpr, 9)
    expect((1 - a.mix) * f + a.mix * a.coin).toBeCloseTo(a.fpr, 9)
  })
  it('costs nothing when the two groups are identical', () => {
    const base = operate('accuracy', A, A).acc
    for (const g of ['opportunity', 'parity', 'odds'] as const) {
      const p = operate(g, A, A)
      expect(p.acc).toBeCloseTo(base, 6)
      expect(p.a.mix).toBe(0)
    }
  })
  it('weights groups by their share of the population', () => {
    const p = operate('accuracy', A, B, 0.9)
    expect(p.acc).toBeCloseTo(0.9 * p.a.acc + 0.1 * p.b.acc, 12)
  })
})

describe('ROC curve', () => {
  it('runs from (0, 0) to (1, 1), stays above chance, and has the area the formula predicts', () => {
    const pts = rocCurve(1.5)
    expect(pts[0]).toEqual([0, 0])
    expect(pts[pts.length - 1]).toEqual([1, 1])
    expect(pts.every(([x, y]) => y >= x - 1e-12)).toBe(true)
    let area = 0
    for (let i = 1; i < pts.length; i++) area += ((pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1])) / 2
    expect(area).toBeCloseTo(auc(1.5), 3)
  })
})
