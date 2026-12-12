// Reinforcement learning on small worlds: a slippery gridworld (MDPs, value and policy iteration, Q-learning)
// and softmax policies (REINFORCE on a bandit and on a short corridor, actor-critic).
import { softmax } from './ml'
import { randn } from './prob'

/* ================= Gridworld ================= */

export type Cell = 'empty' | 'wall' | 'goal' | 'pit'
/** A grid of cells, row 0 at the top. State s is the cell index y·w + x. */
export type World = {
  w: number
  h: number
  cells: Cell[]
  start: number
  slip: number // probability the move goes sideways, split equally between the two perpendicular directions
  stepR: number // reward for landing on an ordinary cell
  goalR: number
  pitR: number
}
export const ACTIONS = ['up', 'right', 'down', 'left'] as const
export const ARROW = ['↑', '→', '↓', '←']
export const DX = [0, 1, 0, -1]
export const DY = [-1, 0, 1, 0]

/** Parse rows like 'S..#G': '.' empty, '#' wall, 'G' goal, 'P' pit, 'S' start (an empty cell). */
export function parseWorld(rows: string[], o: Partial<Pick<World, 'slip' | 'stepR' | 'goalR' | 'pitR'>> = {}): World {
  const h = rows.length
  const w = rows[0].length
  const cells: Cell[] = []
  let start = (h - 1) * w
  rows.forEach((row, y) =>
    [...row].forEach((ch, x) => {
      if (ch === 'S') start = y * w + x
      cells.push(ch === '#' ? 'wall' : ch === 'G' ? 'goal' : ch === 'P' ? 'pit' : 'empty')
    }),
  )
  return { w, h, cells, start, slip: o.slip ?? 0.2, stepR: o.stepR ?? -0.04, goalR: o.goalR ?? 1, pitR: o.pitR ?? -1 }
}

export const WORLDS = {
  classic: { l: 'Classic', rows: ['.....G', '.#.#.P', '.#....', 'S...#.'] },
  cliff: { l: 'Cliff', rows: ['......', '......', '......', 'SPPPPG'] },
  maze: { l: 'Maze', rows: ['..#..G', '.##.#.', '....#.', 'S#....'] },
}
export type WorldId = keyof typeof WORLDS

export const isTerminal = (W: World, s: number) => W.cells[s] === 'goal' || W.cells[s] === 'pit'
/** A state the agent can act in: not a wall and not terminal. */
export const isActive = (W: World, s: number) => W.cells[s] !== 'wall' && !isTerminal(W, s)
export const xy = (W: World, s: number) => [s % W.w, Math.floor(s / W.w)]

/** Deterministic move: the neighbouring cell, or the same cell when blocked by the edge or a wall. */
export function move(W: World, s: number, a: number) {
  const x = (s % W.w) + DX[a]
  const y = Math.floor(s / W.w) + DY[a]
  if (x < 0 || y < 0 || x >= W.w || y >= W.h) return s
  const s2 = y * W.w + x
  return W.cells[s2] === 'wall' ? s : s2
}

/** Reward for landing on cell s2 (you are paid for where you arrive). */
export const reward = (W: World, s2: number) => (W.cells[s2] === 'goal' ? W.goalR : W.cells[s2] === 'pit' ? W.pitR : W.stepR)

export type Outcome = { p: number; dir: number; s2: number; r: number; slip: boolean }
/** P(s', r | s, a): intended direction with 1 − slip, each perpendicular direction with slip/2. */
export function outcomes(W: World, s: number, a: number): Outcome[] {
  const list = [
    { p: 1 - W.slip, dir: a },
    { p: W.slip / 2, dir: (a + 3) % 4 },
    { p: W.slip / 2, dir: (a + 1) % 4 },
  ]
  return list
    .filter((o) => o.p > 0)
    .map((o) => {
      const s2 = move(W, s, o.dir)
      return { ...o, s2, r: reward(W, s2), slip: o.dir !== a }
    })
}

/** One-step lookahead: Q(s,a) = Σ p · (r + γ V(s')). Terminal states have V = 0. */
export function qValue(W: World, V: number[], s: number, a: number, gamma: number) {
  let q = 0
  for (const o of outcomes(W, s, a)) q += o.p * (o.r + gamma * (isTerminal(W, o.s2) ? 0 : V[o.s2]))
  return q
}
export const qValues = (W: World, V: number[], s: number, gamma: number) => [0, 1, 2, 3].map((a) => qValue(W, V, s, a, gamma))
export const zerosV = (W: World) => new Array<number>(W.cells.length).fill(0)
const maxIdx = (v: number[]) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0)

export type Policy = number[] // an action per cell (ignored for walls and terminals)

/** One synchronous sweep of the Bellman expectation backup for a fixed policy. */
export function evalSweep(W: World, V: number[], pi: Policy, gamma: number) {
  return V.map((_, s) => (isActive(W, s) ? qValue(W, V, s, pi[s], gamma) : 0))
}

/** Iterative policy evaluation until the largest change is below tol. */
export function evaluatePolicy(W: World, pi: Policy, gamma: number, tol = 1e-9, maxIter = 5000, V0?: number[]) {
  let V = V0 ? [...V0] : zerosV(W)
  let iters = 0
  for (; iters < maxIter; iters++) {
    const V2 = evalSweep(W, V, pi, gamma)
    const d = Math.max(0, ...V2.map((v, i) => Math.abs(v - V[i])))
    V = V2
    if (d < tol) {
      iters++
      break
    }
  }
  return { V, iters }
}

/** One sweep of value iteration: V(s) ← max_a Q(s,a). Returns the new values and the largest change Δ. */
export function viSweep(W: World, V: number[], gamma: number) {
  const V2 = V.map((_, s) => (isActive(W, s) ? Math.max(...qValues(W, V, s, gamma)) : 0))
  return { V: V2, delta: Math.max(0, ...V2.map((v, i) => Math.abs(v - V[i]))) }
}

export function valueIteration(W: World, gamma: number, tol = 1e-6, maxIter = 2000) {
  let V = zerosV(W)
  const deltas: number[] = []
  for (let k = 0; k < maxIter; k++) {
    const r = viSweep(W, V, gamma)
    V = r.V
    deltas.push(r.delta)
    if (r.delta < tol) break
  }
  return { V, deltas, sweeps: deltas.length }
}

/** Greedy policy: argmax_a Q(s,a). Ties keep the previous action (so policy iteration stops), else the lowest index. */
export function greedy(W: World, V: number[], gamma: number, prev?: Policy, eps = 1e-9): Policy {
  return V.map((_, s) => {
    if (!isActive(W, s)) return prev?.[s] ?? 0
    const q = qValues(W, V, s, gamma)
    const best = Math.max(...q)
    if (prev && q[prev[s]] >= best - eps) return prev[s]
    return q.findIndex((v) => v >= best - eps)
  })
}

/** Every action within eps of the best, for drawing tied arrows. */
export const bestActions = (q: number[], eps = 1e-6) => {
  const m = Math.max(...q)
  return q.map((v, a) => (v >= m - eps ? a : -1)).filter((a) => a >= 0)
}

/** Policy iteration: evaluate, improve, repeat until the policy is stable. Returns every (π, V^π) stage. */
export function policyIteration(W: World, gamma: number, pi0: Policy, maxIter = 50) {
  const stages: { pi: Policy; V: number[]; changed: number }[] = []
  let pi = [...pi0]
  for (let k = 0; k < maxIter; k++) {
    const { V } = evaluatePolicy(W, pi, gamma)
    const next = greedy(W, V, gamma, pi)
    const changed = next.filter((a, s) => isActive(W, s) && a !== pi[s]).length
    stages.push({ pi, V, changed })
    if (!changed) break
    pi = next
  }
  return stages
}

/* ---------- Sampling ---------- */

export function sampleOutcome(W: World, s: number, a: number, rand: () => number): Outcome {
  const os = outcomes(W, s, a)
  let u = rand()
  for (const o of os) {
    if (u < o.p) return o
    u -= o.p
  }
  return os[os.length - 1]
}

export type Step = { s: number; a: number; r: number; s2: number; slip: boolean }
/** Follow policy π from s0 until a terminal cell or maxSteps. */
export function rollout(W: World, pi: Policy, rand: () => number, maxSteps = 60, s0 = W.start) {
  const steps: Step[] = []
  let s = s0
  while (steps.length < maxSteps && isActive(W, s)) {
    const o = sampleOutcome(W, s, pi[s], rand)
    steps.push({ s, a: pi[s], r: o.r, s2: o.s2, slip: o.slip })
    s = o.s2
  }
  return { steps, done: isTerminal(W, s) }
}

/** G = r₀ + γ r₁ + γ² r₂ + … */
export const discountedReturn = (rs: number[], gamma: number) => rs.reduce((g, r, t) => g + Math.pow(gamma, t) * r, 0)

/* ================= Q-learning ================= */

export const zerosQ = (W: World) => W.cells.map(() => [0, 0, 0, 0])

/** ε-greedy: with probability ε a uniformly random action, otherwise a best action (ties broken at random). */
export function epsGreedy(q: number[], eps: number, rand: () => number) {
  if (rand() < eps) return { a: Math.floor(rand() * 4) % 4, explored: true }
  const best = bestActions(q, 1e-12)
  return { a: best[Math.floor(rand() * best.length) % best.length], explored: false }
}

/** The tabular Q-learning (TD) update for one transition. */
export function qUpdate(q: number[], a: number, r: number, qNext: number[] | null, alpha: number, gamma: number) {
  const maxNext = qNext ? Math.max(...qNext) : 0
  const target = r + gamma * maxNext
  const old = q[a]
  const td = target - old
  return { old, maxNext, target, td, next: old + alpha * td }
}

export type Transition = Step & { done: boolean; explored: boolean; old: number; maxNext: number; target: number; td: number; next: number }
export type QAgent = { Q: number[][]; s: number; t: number; G: number; episode: number; steps: number; returns: number[]; lengths: number[]; last: Transition | null; trail: number[] }
export const qInit = (W: World): QAgent => ({ Q: zerosQ(W), s: W.start, t: 0, G: 0, episode: 0, steps: 0, returns: [], lengths: [], last: null, trail: [W.start] })

/** One environment step with ε-greedy behaviour and a Q-learning update. Episodes end at a terminal cell or after maxT steps. */
export function qAgentStep(W: World, A: QAgent, p: { alpha: number; eps: number; gamma: number; maxT?: number }, rand: () => number): QAgent {
  const maxT = p.maxT ?? 100
  const s = isActive(W, A.s) ? A.s : W.start
  const { a, explored } = epsGreedy(A.Q[s], p.eps, rand)
  const o = sampleOutcome(W, s, a, rand)
  const done = isTerminal(W, o.s2)
  const u = qUpdate(A.Q[s], a, o.r, done ? null : A.Q[o.s2], p.alpha, p.gamma)
  const Q = A.Q.slice()
  Q[s] = A.Q[s].map((v, k) => (k === a ? u.next : v))
  const G = A.G + Math.pow(p.gamma, A.t) * o.r
  const last: Transition = { s, a, r: o.r, s2: o.s2, slip: o.slip, done, explored, ...u }
  const end = done || A.t + 1 >= maxT
  if (end)
    return { Q, s: W.start, t: 0, G: 0, episode: A.episode + 1, steps: A.steps + 1, returns: [...A.returns, G], lengths: [...A.lengths, A.t + 1], last, trail: [W.start] }
  return { ...A, Q, s: o.s2, t: A.t + 1, G, steps: A.steps + 1, last, trail: [...A.trail, o.s2].slice(-40) }
}

/** max_a Q(s,a) per cell (0 for walls and terminals). */
export const vFromQ = (W: World, Q: number[][]) => Q.map((q, s) => (isActive(W, s) ? Math.max(...q) : 0))

/* ================= Policy gradients ================= */

/** ∇_θ log softmax(θ)_a = e_a − π. */
export const gradLogSoftmax = (pi: number[], a: number) => pi.map((p, k) => (k === a ? 1 : 0) - p)

export function sampleIndex(p: number[], rand: () => number) {
  let u = rand()
  for (let i = 0; i < p.length; i++) {
    if (u < p[i]) return i
    u -= p[i]
  }
  return p.length - 1
}

export type Bandit = { means: number[]; sd: number }
export const BANDIT: Bandit = { means: [1, 2, 1.5], sd: 1 }

export type BanditStep = { a: number; r: number; b: number; pi: number[]; grad: number[]; adv: number; theta: number[] }
/** One REINFORCE step on a bandit: θ ← θ + α (r − b) (e_a − π). */
export function banditStep(theta: number[], B: Bandit, alpha: number, b: number, rand: () => number, offset = 0): BanditStep {
  const pi = softmax(theta)
  const a = sampleIndex(pi, rand)
  const r = B.means[a] + offset + B.sd * randn(rand)
  const adv = r - b
  const grad = gradLogSoftmax(pi, a).map((g) => adv * g)
  return { a, r, b, pi, grad, adv, theta: theta.map((t, k) => t + alpha * grad[k]) }
}

/** Learning curve of π(best arm) for one seeded run; the baseline is the running mean of rewards seen so far. */
export function banditRun(B: Bandit, o: { alpha: number; steps: number; baseline: boolean; offset?: number }, rand: () => number) {
  let theta = B.means.map(() => 0)
  const best = maxIdx(B.means)
  let mean = 0
  const curve = [softmax(theta)[best]]
  for (let t = 0; t < o.steps; t++) {
    const st = banditStep(theta, B, o.alpha, o.baseline ? mean : 0, rand, o.offset ?? 0)
    theta = st.theta
    mean += (st.r - mean) / (t + 1)
    curve.push(softmax(theta)[best])
  }
  return curve
}

/**
 * Exact mean and total variance of the one-sample gradient estimate g = (r − b)(e_a − π) at θ,
 * with a ~ π and r ~ N(μ_a + offset, sd²). The mean does not depend on b; the variance does.
 */
export function gradStats(theta: number[], B: Bandit, b: number, offset = 0) {
  const pi = softmax(theta)
  const n = pi.length
  const mean = new Array<number>(n).fill(0)
  let e2 = 0
  pi.forEach((pa, a) => {
    const d = gradLogSoftmax(pi, a)
    const m = B.means[a] + offset - b
    d.forEach((dk, k) => (mean[k] += pa * m * dk))
    e2 += pa * (m * m + B.sd * B.sd) * d.reduce((s, x) => s + x * x, 0)
  })
  return { pi, mean, variance: e2 - mean.reduce((s, x) => s + x * x, 0), expectedR: pi.reduce((s, p, a) => s + p * (B.means[a] + offset), 0) }
}

/* ---------- Short corridor with switched actions (Sutton and Barto, Example 13.1) ---------- */
// States 0, 1, 2 then the goal (3). Reward −1 per step. In state 1 the actions are reversed.
// The policy cannot see the state, so one probability p = π(right) is used everywhere.

export function corridorMove(s: number, right: boolean) {
  if (s === 1) return right ? 0 : 2
  if (right) return s + 1
  return Math.max(0, s - 1)
}

/** Exact expected return from the start, J(p) = (2p − 4) / (p(1 − p)), for γ = 1. */
export const corridorJ = (p: number) => (2 * p - 4) / (p * (1 - p))
/** Exact state values for the three non-terminal cells. */
export function corridorV(p: number) {
  const v1 = (p - 3) / (p * (1 - p))
  return [v1 - 1 / p, v1, -1 + (1 - p) * v1]
}
export const CORRIDOR_BEST = 2 - Math.SQRT2

export type CorridorEp = { states: number[]; acts: number[]; T: number }
/** One episode with π(right) = p; acts are 0 = left, 1 = right. Capped at maxT steps. */
export function corridorEpisode(p: number, rand: () => number, maxT = 1000): CorridorEp {
  const states: number[] = []
  const acts: number[] = []
  let s = 0
  while (s < 3 && states.length < maxT) {
    const a = rand() < p ? 1 : 0
    states.push(s)
    acts.push(a)
    s = corridorMove(s, a === 1)
  }
  return { states, acts, T: states.length }
}

export type PGMethod = 'reinforce' | 'baseline' | 'actor-critic'
/**
 * Train on one episode. θ = [θ_left, θ_right], π = softmax(θ). w holds a learned value per state (the critic or baseline).
 *  REINFORCE:     θ ← θ + α G_t ∇log π(a_t)
 *  with baseline: θ ← θ + α (G_t − w(s_t)) ∇log π(a_t),   w(s_t) ← w(s_t) + α_w (G_t − w(s_t))
 *  actor-critic:  δ_t = r + w(s_{t+1}) − w(s_t);  θ ← θ + α δ_t ∇log π(a_t),  w(s_t) ← w(s_t) + α_w δ_t
 */
export function corridorTrain(theta: number[], w: number[], method: PGMethod, alpha: number, alphaW: number, rand: () => number, maxT = 1000) {
  const ep = corridorEpisode(softmax(theta)[1], rand, maxT)
  let th = [...theta]
  const W = [...w]
  for (let t = 0; t < ep.T; t++) {
    const s = ep.states[t]
    const G = -(ep.T - t)
    let adv: number
    if (method === 'reinforce') adv = G
    else if (method === 'baseline') {
      adv = G - W[s]
      W[s] += alphaW * adv
    } else {
      const s2 = t + 1 < ep.T ? ep.states[t + 1] : 3
      adv = -1 + (s2 === 3 ? 0 : W[s2]) - W[s]
      W[s] += alphaW * adv
    }
    // Monte Carlo methods use the policy that generated the episode; actor-critic updates online.
    const pi = softmax(method === 'actor-critic' ? th : theta)
    const g = gradLogSoftmax(pi, ep.acts[t])
    th = th.map((x, k) => x + alpha * adv * g[k])
  }
  return { theta: th, w: W, ep, G: -ep.T }
}
