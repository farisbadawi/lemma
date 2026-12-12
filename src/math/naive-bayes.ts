// Naive Bayes: a word-count spam filter (multinomial model with Laplace smoothing) and Gaussian naive Bayes in 2D.

/**
 * Toy training set: 40 spam and 60 ham emails, and how often each of nine words appears in each class.
 * Totals are 91 (spam) and 191 (ham), so with α = 1 the smoothed probabilities are (n + 1)/100 and (n + 1)/200.
 */
export const VOCAB = ['free', 'winner', 'money', 'click', 'unsubscribe', 'thanks', 'project', 'meeting', 'lunch']
export const SPAM_COUNTS = [24, 11, 17, 17, 14, 5, 2, 1, 0]
export const HAM_COUNTS = [5, 1, 9, 7, 11, 49, 31, 39, 39]
export const N_SPAM_EMAILS = 40
export const N_HAM_EMAILS = 60

/** Laplace-smoothed word probabilities θ_w = (n_w + α) / (N + αV). With α = 0 an unseen word gets probability 0. */
export function wordProbs(counts: number[], alpha: number) {
  const N = counts.reduce((a, b) => a + b, 0)
  const den = N + alpha * counts.length
  return counts.map((n) => (den > 0 ? (n + alpha) / den : 1 / counts.length))
}

/** ln(a / b), with the limits a = 0 → −∞ and b = 0 → +∞ made explicit (0/0 counts as no evidence). */
export function logRatio(a: number, b: number) {
  if (a === 0 && b === 0) return 0
  if (a === 0) return -Infinity
  if (b === 0) return Infinity
  return Math.log(a / b)
}

/** Posterior probability from log-odds, safe at ±∞. */
export const fromLogOdds = (z: number) => (z === Infinity ? 1 : z === -Infinity ? 0 : z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)))

/**
 * Spam log-odds for an email containing the words flagged in `present`:
 *   ln P(spam|email)/P(ham|email) = ln P(spam)/P(ham) + Σ_{w in email} ln θ_{w,spam}/θ_{w,ham}.
 * Returns the prior term, one evidence term per present word (vocabulary order) and the running totals.
 */
export function spamLogOdds(present: boolean[], alpha: number, spam = SPAM_COUNTS, ham = HAM_COUNTS, nS = N_SPAM_EMAILS, nH = N_HAM_EMAILS) {
  const ps = wordProbs(spam, alpha)
  const ph = wordProbs(ham, alpha)
  const prior = Math.log(nS / nH)
  const terms = present.flatMap((on, i) => (on ? [{ i, e: logRatio(ps[i], ph[i]) }] : []))
  const cum: number[] = [prior]
  for (const t of terms) cum.push(cum[cum.length - 1] + t.e) // −∞ + ∞ would be NaN; see below
  const hasPos = terms.some((t) => t.e === Infinity)
  const hasNeg = terms.some((t) => t.e === -Infinity)
  const total = hasPos && hasNeg ? NaN : cum[cum.length - 1]
  return { ps, ph, prior, terms, cum, total, posterior: fromLogOdds(total) }
}

/* ---------- Gaussian naive Bayes in 2D ---------- */

export type CPt = { x: number; y: number; c: 0 | 1 }
export type GClass = { n: number; prior: number; mu: [number, number]; v: [number, number] }

/** Small variance floor so a class with identical coordinates still has a valid bell curve. */
export const VAR_FLOOR = 0.02

/** Fit one class: its share of the data, per-feature mean and per-feature variance (no covariance: that is the naive part). */
export function fitClass(pts: CPt[], c: 0 | 1, total: number): GClass {
  const P = pts.filter((p) => p.c === c)
  const n = P.length
  if (!n) return { n: 0, prior: 0, mu: [0, 0], v: [1, 1] }
  const mx = P.reduce((s, p) => s + p.x, 0) / n
  const my = P.reduce((s, p) => s + p.y, 0) / n
  const vx = P.reduce((s, p) => s + (p.x - mx) ** 2, 0) / n + VAR_FLOOR
  const vy = P.reduce((s, p) => s + (p.y - my) ** 2, 0) / n + VAR_FLOOR
  return { n, prior: n / total, mu: [mx, my], v: [vx, vy] }
}

export const fitGNB = (pts: CPt[]) => [fitClass(pts, 0, pts.length), fitClass(pts, 1, pts.length)] as [GClass, GClass]

/** ln of a 1D normal density. */
export const logNormal = (x: number, mu: number, v: number) => -0.5 * Math.log(2 * Math.PI * v) - (x - mu) ** 2 / (2 * v)

/**
 * Log-odds of class 1 against class 0 at point (x, y), split into its three additive pieces:
 * prior, evidence from feature 1 and evidence from feature 2.
 */
export function gnbLogOdds(m: [GClass, GClass], x: number, y: number) {
  const [a, b] = m
  if (!a.n || !b.n) return { prior: a.n ? -Infinity : Infinity, f1: 0, f2: 0, total: a.n ? -Infinity : Infinity }
  const prior = Math.log(b.prior / a.prior)
  const f1 = logNormal(x, b.mu[0], b.v[0]) - logNormal(x, a.mu[0], a.v[0])
  const f2 = logNormal(y, b.mu[1], b.v[1]) - logNormal(y, a.mu[1], a.v[1])
  return { prior, f1, f2, total: prior + f1 + f2 }
}

/** Correlation between the two features inside one class: what the naive model ignores. */
export function classCorrelation(pts: CPt[], c: 0 | 1) {
  const P = pts.filter((p) => p.c === c)
  const n = P.length
  if (n < 2) return 0
  const mx = P.reduce((s, p) => s + p.x, 0) / n
  const my = P.reduce((s, p) => s + p.y, 0) / n
  let sxy = 0
  let sxx = 0
  let syy = 0
  for (const p of P) {
    sxy += (p.x - mx) * (p.y - my)
    sxx += (p.x - mx) ** 2
    syy += (p.y - my) ** 2
  }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : 0
}
