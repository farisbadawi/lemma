// Functions, linear equations and inequalities for the functions lesson.

/** Example rules for the function machine. Undefined outputs are NaN. */
export const RULES = {
  lin: (x: number) => 2 * x + 1,
  sq: (x: number) => x * x,
  relu: (x: number) => Math.max(0, x),
  recip: (x: number) => (x === 0 ? NaN : 1 / x),
}
export type RuleKey = keyof typeof RULES

/** Small pieces to compose: f(g(x)). */
export const PIECES = {
  add1: (x: number) => x + 1,
  dbl: (x: number) => 2 * x,
  sq: (x: number) => x * x,
  sub3: (x: number) => x - 3,
}
export type PieceKey = keyof typeof PIECES
export const compose = (f: (x: number) => number, g: (x: number) => number) => (x: number) => f(g(x))

/** The linear equation a·x + b = c·x + d. */
export type Eq = { a: number; b: number; c: number; d: number }
/** One balance move, applied to both sides: subtract k·x, subtract k, or divide by k. */
export type Move = { kind: 'subx' | 'subc' | 'div'; k: number }

export const sides = (e: Eq, x: number) => [e.a * x + e.b, e.c * x + e.d]
/** The unique solution, or NaN when a = c (no solution or every x). */
export const solution = (e: Eq) => (e.a === e.c ? NaN : (e.d - e.b) / (e.a - e.c))

export function apply(e: Eq, s: Move): Eq {
  if (s.kind === 'subx') return { a: e.a - s.k, b: e.b, c: e.c - s.k, d: e.d }
  if (s.kind === 'subc') return { a: e.a, b: e.b - s.k, c: e.c, d: e.d - s.k }
  return { a: e.a / s.k, b: e.b / s.k, c: e.c / s.k, d: e.d / s.k }
}

/** The standard plan: gather x on one side, clear that side's constant, divide by the coefficient. */
export function plan(e: Eq): Move[] {
  const out: Move[] = []
  let q = e
  const push = (s: Move) => (out.push(s), (q = apply(q, s)))
  if (q.a === q.c) return out
  if (q.a !== 0 && q.c !== 0) push({ kind: 'subx', k: Math.min(q.a, q.c) })
  const xLeft = q.a !== 0
  const cst = xLeft ? q.b : q.d
  if (cst !== 0) push({ kind: 'subc', k: cst })
  const coef = xLeft ? q.a : q.c
  if (coef !== 1) push({ kind: 'div', k: coef })
  return out
}

/* ---------- inequalities a·x + b (rel) c ---------- */
export type Rel = '<' | '<=' | '>' | '>='
export const flip = (r: Rel): Rel => ({ '<': '>', '>': '<', '<=': '>=', '>=': '<=' } as const)[r]
export const holds = (l: number, r: number, rel: Rel) => (rel === '<' ? l < r : rel === '<=' ? l <= r : rel === '>' ? l > r : l >= r)

export type IneqSol = { kind: 'bound'; x: number; rel: Rel; flipped: boolean } | { kind: 'all' | 'none' }
/** Solve a·x + b (rel) c for x. Dividing by a negative a reverses the relation. */
export function solveIneq(a: number, b: number, c: number, rel: Rel): IneqSol {
  if (a === 0) return { kind: holds(b, c, rel) ? 'all' : 'none' }
  return { kind: 'bound', x: (c - b) / a, rel: a < 0 ? flip(rel) : rel, flipped: a < 0 }
}
