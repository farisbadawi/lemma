import { describe, expect, it } from 'vitest'
import { accuracy, avgVariance, bootstrap, forestVote, gini, growForest, growTree, leafP, makeData, multiplicity, pOutOfBag, testGrid, varianceStudy, vote, type Pt } from './ensembles'
import { mulberry32 } from './prob'

describe('bootstrap', () => {
  it('draws n indices with replacement; multiplicities sum to n', () => {
    const idx = bootstrap(10, mulberry32(1))
    expect(idx).toHaveLength(10)
    idx.forEach((i) => expect(i >= 0 && i < 10).toBe(true))
    expect(multiplicity(idx, 10).reduce((a, b) => a + b, 0)).toBe(10)
  })
  it('leaves out about 36.8% of points on average', () => {
    expect(pOutOfBag(10)).toBeCloseTo(0.9 ** 10, 12)
    expect(pOutOfBag(1e6)).toBeCloseTo(Math.exp(-1), 5)
    const r = mulberry32(7)
    let out = 0
    for (let k = 0; k < 2000; k++) out += multiplicity(bootstrap(50, r), 50).filter((c) => c === 0).length
    expect(out / (2000 * 50)).toBeCloseTo(pOutOfBag(50), 2)
  })
})

describe('trees', () => {
  it('gini: pure node 0, 50/50 node 0.5', () => {
    expect(gini(0, 4)).toBe(0)
    expect(gini(2, 4)).toBe(0.5)
  })
  it('a depth-1 tree finds the clean threshold between two groups', () => {
    const pts: Pt[] = [-2, -1.5, -1, 1, 1.5, 2].map((x) => ({ x, y: 0, label: (x > 0 ? 1 : 0) as 0 | 1 }))
    const t = growTree(pts, [0, 1, 2, 3, 4, 5], 1, 2, mulberry32(1))
    expect(t.leaf).toBe(false)
    if (!t.leaf) {
      expect(t.f).toBe(0)
      expect(t.t).toBe(0)
    }
    expect(leafP(t, -5, 0)).toBe(0)
    expect(leafP(t, 5, 0)).toBe(1)
  })
  it('respects bootstrap multiplicity (a repeated point outweighs a single one)', () => {
    const pts: Pt[] = [
      { x: 0, y: 0, label: 1 },
      { x: 0, y: 0, label: 0 },
    ]
    const t = growTree(pts, [0, 0, 1], 3, 2, mulberry32(1))
    expect(t.leaf).toBe(true)
    expect(leafP(t, 0, 0)).toBeCloseTo(2 / 3, 12)
    expect(vote(t, 0, 0)).toBe(1)
  })
})

describe('forests', () => {
  it('averaging many trees beats the average single tree on held-out data', () => {
    const train = makeData(60, 3)
    const test = makeData(400, 99)
    const f = growForest(train, 50, 6, 2, 5)
    const forest = accuracy((x, y) => forestVote(f.trees, x, y), test)
    const single = f.trees.reduce((a, t) => a + accuracy((x, y) => vote(t, x, y), test), 0) / 50
    expect(forest).toBeGreaterThan(single + 0.02)
  })
  it('forestVote is the fraction of trees voting 1', () => {
    const f = growForest(makeData(40, 1), 7, 3, 2, 2)
    const v = forestVote(f.trees, 0.3, 0.4)
    expect(v * 7).toBeCloseTo(f.trees.reduce((a, t) => a + vote(t, 0.3, 0.4), 0), 9)
  })
})

describe('variance of an average', () => {
  it('formula: B = 1 gives σ², B → ∞ gives the floor ρσ²', () => {
    expect(avgVariance(0.2, 0.3, 1)).toBeCloseTo(0.2, 12)
    expect(avgVariance(0.2, 0.3, 10)).toBeCloseTo(0.074, 12)
    expect(avgVariance(0.2, 0.3, 1e9)).toBeCloseTo(0.06, 6)
  })
  it('measured variance falls with B and tracks the formula; random feature subsets lower ρ', () => {
    const test = testGrid(12)
    const bag = varianceStudy({ R: 12, B: 40, n: 60, depth: 6, mtry: 2, seed: 3, test })
    const rf = varianceStudy({ R: 12, B: 40, n: 60, depth: 6, mtry: 1, seed: 3, test })
    expect(bag.curve[39]).toBeLessThan(bag.curve[0] * 0.5)
    expect(Math.abs(bag.curve[39] - avgVariance(bag.sigma2, bag.rho, 40))).toBeLessThan(0.02)
    expect(rf.rho).toBeLessThan(bag.rho)
  })
})
