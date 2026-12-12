import { describe, expect, it } from 'vitest'
import { mulberry32 } from './prob'
import { softmax } from './ml'
import {
  BANDIT,
  CORRIDOR_BEST,
  WORLDS,
  banditRun,
  corridorEpisode,
  corridorJ,
  corridorTrain,
  corridorV,
  discountedReturn,
  epsGreedy,
  evaluatePolicy,
  gradLogSoftmax,
  gradStats,
  greedy,
  isActive,
  move,
  outcomes,
  parseWorld,
  policyIteration,
  qAgentStep,
  qInit,
  qUpdate,
  qValue,
  rollout,
  valueIteration,
  vFromQ,
  viSweep,
  zerosV,
  type PGMethod,
} from './rl'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const classic = (o = {}) => parseWorld(WORLDS.classic.rows, o)

describe('gridworld dynamics', () => {
  it('parses cells and the start', () => {
    const W = classic()
    expect(W.w).toBe(6)
    expect(W.h).toBe(4)
    expect(W.cells[5]).toBe('goal')
    expect(W.cells[11]).toBe('pit')
    expect(W.cells[7]).toBe('wall')
    expect(W.start).toBe(18)
  })
  it('walls and edges block movement', () => {
    const W = classic()
    expect(move(W, 18, 2)).toBe(18) // down off the grid
    expect(move(W, 18, 0)).toBe(12) // up
    expect(move(W, 6, 1)).toBe(6) // right into the wall at 7
    expect(move(W, 4, 1)).toBe(5) // into the goal
  })
  it('outcome probabilities sum to one and slip goes sideways', () => {
    const W = classic({ slip: 0.2 })
    const os = outcomes(W, 4, 1)
    close(os.reduce((s, o) => s + o.p, 0), 1)
    expect(os.map((o) => o.dir)).toEqual([1, 0, 2])
    expect(os[0].r).toBe(1)
    expect(outcomes(classic({ slip: 0 }), 4, 1)).toHaveLength(1)
  })
  it('hand-worked backup next to the goal', () => {
    const W = classic({ slip: 0.2 })
    // right from cell 4: 0.8 → goal (+1); 0.1 → up (blocked, stays, −0.04); 0.1 → down to 10 (−0.04)
    close(qValue(W, zerosV(W), 4, 1, 0.9), 0.8 - 0.008)
    // up from cell 4: 0.8 stays, 0.1 left, 0.1 right into the goal
    close(qValue(W, zerosV(W), 4, 0, 0.9), -0.032 - 0.004 + 0.1)
  })
})

describe('policy evaluation and the Bellman equation', () => {
  it('deterministic chain matches the hand computation', () => {
    const W = classic({ slip: 0 })
    const pi = W.cells.map(() => 1) // always right
    const { V } = evaluatePolicy(W, pi, 0.9)
    close(V[4], 1, 1e-8)
    close(V[3], -0.04 + 0.9 * 1, 1e-8)
    close(V[2], -0.04 + 0.9 * 0.86, 1e-8)
  })
  it('a policy that bumps into a wall forever is worth stepR / (1 − γ)', () => {
    const W = classic({ slip: 0 })
    const pi = W.cells.map(() => 1)
    const { V } = evaluatePolicy(W, pi, 0.9)
    close(V[6], -0.04 / 0.1, 1e-6) // cell 6 faces the wall at 7
  })
  it('V^π satisfies the Bellman expectation equation', () => {
    const W = classic({ slip: 0.3 })
    const pi = W.cells.map((_, s) => s % 4)
    const { V } = evaluatePolicy(W, pi, 0.85)
    W.cells.forEach((_, s) => isActive(W, s) && close(V[s], qValue(W, V, s, pi[s], 0.85), 1e-7))
  })
  it('the average sampled return approaches V(start)', () => {
    const W = classic({ slip: 0.2 })
    const pi = greedy(W, valueIteration(W, 0.9).V, 0.9)
    const { V } = evaluatePolicy(W, pi, 0.9)
    const r = mulberry32(7)
    let sum = 0
    const n = 4000
    for (let i = 0; i < n; i++) sum += discountedReturn(rollout(W, pi, r, 200).steps.map((x) => x.r), 0.9)
    close(sum / n, V[W.start], 0.02)
  })
  it('discounted return by hand', () => {
    close(discountedReturn([-0.04, -0.04, 1], 0.9), -0.04 - 0.036 + 0.81)
  })
})

describe('value and policy iteration', () => {
  it('value iteration converges to a fixed point of the optimality backup', () => {
    const W = classic()
    const { V, deltas } = valueIteration(W, 0.9, 1e-10)
    const again = viSweep(W, V, 0.9)
    expect(again.delta).toBeLessThan(1e-9)
    // contraction: each Δ is at most γ times the previous one (after the first sweep)
    for (let k = 2; k < deltas.length; k++) expect(deltas[k]).toBeLessThanOrEqual(0.9 * deltas[k - 1] + 1e-12)
    expect(V[4]).toBeGreaterThan(V[W.start])
  })
  it('policy iteration reaches the same values as value iteration, in a few steps', () => {
    const W = classic()
    const stages = policyIteration(W, 0.9, W.cells.map(() => 3))
    const last = stages[stages.length - 1]
    expect(last.changed).toBe(0)
    expect(stages.length).toBeLessThan(10)
    const { V } = valueIteration(W, 0.9, 1e-12)
    W.cells.forEach((_, s) => close(last.V[s], V[s], 1e-6))
  })
  it('improvement never lowers a value', () => {
    const W = parseWorld(WORLDS.maze.rows)
    const stages = policyIteration(W, 0.95, W.cells.map(() => 0))
    for (let k = 1; k < stages.length; k++) stages[k].V.forEach((v, s) => expect(v).toBeGreaterThanOrEqual(stages[k - 1].V[s] - 1e-7))
  })
})

describe('Q-learning', () => {
  it('TD update by hand', () => {
    const u = qUpdate([0, 0.5, 0, 0], 1, -0.04, [0.2, 0.7, 0.1, 0], 0.5, 0.9)
    close(u.target, -0.04 + 0.63)
    close(u.td, 0.59 - 0.5)
    close(u.next, 0.5 + 0.5 * 0.09)
    expect(qUpdate([0, 0, 0, 0], 2, 1, null, 0.1, 0.9).target).toBe(1)
  })
  it('ε-greedy picks the best action when ε = 0', () => {
    const r = mulberry32(3)
    for (let i = 0; i < 20; i++) expect(epsGreedy([0, 2, 1, -1], 0, r).a).toBe(1)
  })
  it('learns values close to value iteration on a deterministic world', () => {
    const W = classic({ slip: 0 })
    const r = mulberry32(11)
    let A = qInit(W)
    for (let i = 0; i < 60000; i++) A = qAgentStep(W, A, { alpha: 0.5, eps: 0.3, gamma: 0.9 }, r)
    const V = vFromQ(W, A.Q)
    const Vs = valueIteration(W, 0.9, 1e-10).V
    W.cells.forEach((_, s) => isActive(W, s) && close(V[s], Vs[s], 1e-3))
    expect(A.returns.length).toBeGreaterThan(100)
  })
})

describe('policy gradients', () => {
  it('∇ log softmax matches a finite difference', () => {
    const th = [0.3, -1, 0.8]
    const a = 2
    const g = gradLogSoftmax(softmax(th), a)
    const h = 1e-6
    th.forEach((_, k) => {
      const tp = th.map((v, i) => (i === k ? v + h : v))
      const tm = th.map((v, i) => (i === k ? v - h : v))
      close(g[k], (Math.log(softmax(tp)[a]) - Math.log(softmax(tm)[a])) / (2 * h), 1e-6)
    })
  })
  it('a baseline leaves the mean gradient unchanged and cuts the variance', () => {
    const th = [0, 0, 0]
    const a = gradStats(th, BANDIT, 0, 5)
    const b = gradStats(th, BANDIT, a.expectedR, 5)
    a.mean.forEach((m, k) => close(m, b.mean[k], 1e-12))
    expect(b.variance).toBeLessThan(a.variance / 5)
    // exact mean = E[r ∇log π]: at uniform π it is π_k (μ_k − μ̄)
    close(a.mean[1], (1 / 3) * (2 - 1.5), 1e-12)
  })
  it('REINFORCE on the bandit moves probability to the best arm', () => {
    const c = banditRun(BANDIT, { alpha: 0.1, steps: 400, baseline: true }, mulberry32(5))
    expect(c[c.length - 1]).toBeGreaterThan(0.8)
  })
  it('corridor value formula matches its Bellman equations and simulation', () => {
    const p = 0.4
    const [v0, v1, v2] = corridorV(p)
    close(v0, corridorJ(p))
    close(v0, -1 + p * v1 + (1 - p) * v0)
    close(v1, -1 + p * v0 + (1 - p) * v2)
    close(v2, -1 + (1 - p) * v1)
    const r = mulberry32(9)
    let s = 0
    for (let i = 0; i < 20000; i++) s -= corridorEpisode(p, r).T
    close(s / 20000, corridorJ(p), 0.4)
    close(corridorJ(CORRIDOR_BEST), -11.657, 1e-3)
  })
  it.each(['reinforce', 'baseline', 'actor-critic'] as PGMethod[])('%s climbs toward the best stochastic policy', (m) => {
    const r = mulberry32(21)
    let th = [1.1, -1.1]
    let w = [0, 0, 0]
    for (let e = 0; e < 1500; e++) ({ theta: th, w } = corridorTrain(th, w, m, m === 'reinforce' ? 2 ** -11 : 2 ** -9, 2 ** -5, r))
    const p = softmax(th)[1]
    expect(Math.abs(p - CORRIDOR_BEST)).toBeLessThan(0.15)
  })
})
