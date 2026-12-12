import { describe, expect, it } from 'vitest'
import { angle, cosine, covariance, det2, dot, eigSym2, matmul, norm, project, solve } from './linalg'
import { bceFromLogit, bce, crossEntropy, entropy, fitLine, fitPoly, inertia, kl, lineGrad, lineMSE, logSumExp, logisticGrad, logisticLoss, pca2, sigmoid, softmax, softmaxNaive, assign, updateCentroids } from './ml'
import { FNS1, SURFACES, numDeriv, numGrad, optimize, relErr } from './optim'
import { backward, forward, initNet, loss, trainStep, dataset, type Net } from './nn'
import { bayesTest } from './prob'
import { attention } from './attention'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('linear algebra (hand-worked)', () => {
  it('dot, norm, cosine, angle', () => {
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32)
    expect(norm([3, 4])).toBe(5)
    expect(norm([3, -4], 1)).toBe(7)
    expect(norm([3, -4], Infinity)).toBe(4)
    close(cosine([1, 0], [1, 1]), Math.SQRT1_2)
    close(angle([1, 0], [0, 2]), Math.PI / 2)
    expect(cosine([0, 0], [1, 1])).toBeNaN()
    close(angle([1, 1e-17], [1, 0]), 0) // clamped: no NaN from rounding
  })
  it('projection of (2,3) onto (1,0) is (2,0); residual is orthogonal', () => {
    expect(project([2, 3], [1, 0])).toEqual([2, 0])
    const p = project([3, 1], [1, 2])
    close(dot([3 - p[0], 1 - p[1]], [1, 2]), 0)
    expect(project([1, 1], [0, 0])).toEqual([0, 0])
  })
  it('matmul and shape errors', () => {
    expect(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])).toEqual([[19, 22], [43, 50]])
    expect(() => matmul([[1, 2]], [[1, 2]])).toThrow(/shape/)
    expect(det2([[1, 2], [3, 4]])).toBe(-2)
  })
  it('solve with pivoting and singular detection', () => {
    const x = solve([[0, 1], [2, 1]], [3, 5])!
    close(x[0], 1); close(x[1], 3)
    expect(solve([[1, 2], [2, 4]], [1, 2])).toBeNull()
  })
  it('symmetric 2×2 eigen-decomposition: [[2,1],[1,2]] → 3, 1', () => {
    const { values, vectors } = eigSym2([[2, 1], [1, 2]])
    close(values[0], 3); close(values[1], 1)
    close(Math.abs(vectors[0][0]), Math.SQRT1_2)
    close(dot(vectors[0], vectors[1]), 0)
    expect(eigSym2([[1, 0], [0, 5]]).vectors[0]).toEqual([0, 1])
  })
  it('covariance uses n−1', () => {
    const C = covariance([[0, 0], [2, 2]])
    expect(C).toEqual([[2, 2], [2, 2]])
  })
})

describe('stable primitives', () => {
  it('sigmoid is symmetric and does not overflow', () => {
    close(sigmoid(0), 0.5)
    close(sigmoid(2) + sigmoid(-2), 1)
    expect(sigmoid(-1000)).toBe(0)
    expect(sigmoid(1000)).toBe(1)
  })
  it('softmax sums to 1, survives huge logits, temperature sharpens', () => {
    const p = softmax([1, 2, 3])
    close(p.reduce((a, b) => a + b), 1)
    close(p[2], Math.exp(3) / (Math.exp(1) + Math.exp(2) + Math.exp(3)))
    expect(softmaxNaive([1000, 1001]).some(Number.isNaN)).toBe(true)
    const big = softmax([1000, 1001])
    close(big[1], sigmoid(1))
    expect(softmax([1, 2], 0.1)[1]).toBeGreaterThan(softmax([1, 2], 10)[1])
    close(logSumExp([0, 0]), Math.log(2))
  })
  it('BCE from logits equals BCE from probabilities', () => {
    for (const z of [-3, -0.5, 0, 2]) for (const y of [0, 1]) close(bceFromLogit(z, y), bce(sigmoid(z), y), 1e-9)
    expect(isFinite(bceFromLogit(800, 0))).toBe(true)
  })
})

describe('information theory', () => {
  it('fair coin has 1 bit, certain outcome 0 bits', () => {
    close(entropy([0.5, 0.5]), 1)
    close(entropy([1, 0]), 0)
    close(entropy([0.25, 0.25, 0.25, 0.25]), 2)
  })
  it('H(p,q) = H(p) + KL(p‖q), KL ≥ 0 and 0 iff equal', () => {
    const p = [0.7, 0.2, 0.1]
    const q = [0.4, 0.4, 0.2]
    close(crossEntropy(p, q), entropy(p) + kl(p, q))
    expect(kl(p, q)).toBeGreaterThan(0)
    close(kl(p, p), 0)
    expect(kl([0.5, 0.5], [1, 0])).toBe(Infinity)
  })
})

describe('regression', () => {
  const pts = [{ x: 0, y: 1 }, { x: 1, y: 3 }, { x: 2, y: 5 }]
  it('exact line y = 2x + 1 has zero loss and zero gradient', () => {
    const f = fitLine(pts)!
    close(f.w, 2); close(f.b, 1)
    close(lineMSE(pts, 2, 1), 0)
    const g = lineGrad(pts, 2, 1)
    close(g.gw, 0); close(g.gb, 0)
  })
  it('analytic MSE gradient matches finite differences', () => {
    const g = lineGrad(pts, 0.3, -0.2)
    const n = numGrad(([w, b]) => lineMSE(pts, w, b), [0.3, -0.2])
    expect(relErr(g.gw, n[0])).toBeLessThan(1e-6)
    expect(relErr(g.gb, n[1])).toBeLessThan(1e-6)
  })
  it('degenerate inputs', () => {
    expect(fitLine([{ x: 1, y: 1 }])).toBeNull()
    expect(fitLine([{ x: 1, y: 1 }, { x: 1, y: 2 }])).toBeNull()
  })
  it('normal equation recovers a quadratic', () => {
    const q = [-2, -1, 0, 1, 2].map((x) => ({ x, y: 1 - x + 0.5 * x * x }))
    const th = fitPoly(q, 2)!
    close(th[0], 1, 1e-8); close(th[1], -1, 1e-8); close(th[2], 0.5, 1e-8)
  })
})

describe('logistic regression', () => {
  const pts = [{ x: -1, y: 0, label: 0 as const }, { x: 1, y: 0.5, label: 1 as const }, { x: 0.2, y: -1, label: 0 as const }]
  it('gradient matches finite differences', () => {
    const p = { w1: 0.4, w2: -0.3, b: 0.1 }
    const g = logisticGrad(pts, p)
    const n = numGrad(([w1, w2, b]) => logisticLoss(pts, { w1, w2, b }), [p.w1, p.w2, p.b])
    expect(relErr(g.w1, n[0])).toBeLessThan(1e-6)
    expect(relErr(g.b, n[2])).toBeLessThan(1e-6)
  })
  it('loss at zero weights is ln 2', () => close(logisticLoss(pts, { w1: 0, w2: 0, b: 0 }), Math.LN2))
})

describe('calculus and optimizers', () => {
  it('library derivatives match central differences', () => {
    for (const f of FNS1) for (const x of [-1.3, 0.4, 2.1]) close(f.df(x), numDeriv(f.f, x), 1e-6)
  })
  it('surface gradients match finite differences', () => {
    for (const s of SURFACES) {
      const g = s.grad([0.7, -0.4])
      const n = numGrad(s.f, [0.7, -0.4])
      g.forEach((gi, i) => close(gi, n[i], 1e-5))
    }
  })
  it('GD on x² with η = 0.1 shrinks by 0.8 per step; η = 1.1 diverges', () => {
    const bowl = { grad: (p: number[]) => p.map((v) => 2 * v) }
    const path = optimize(bowl, [1], { kind: 'gd', lr: 0.1 }, 3)
    close(path[3][0], 0.512)
    const div = optimize(bowl, [1], { kind: 'gd', lr: 1.1 }, 10)
    expect(Math.abs(div[10][0])).toBeGreaterThan(1)
    const osc = optimize(bowl, [1], { kind: 'gd', lr: 1 }, 2)
    expect(osc.map((p) => p[0])).toEqual([1, -1, 1])
  })
  it('first Adam step has magnitude ≈ η regardless of gradient scale', () => {
    const s = { grad: (p: number[]) => p.map((v) => 1000 * v) }
    const path = optimize(s, [1], { kind: 'adam', lr: 0.1 }, 1)
    close(path[1][0], 0.9, 1e-6)
  })
  it('all optimizers reach the bowl minimum', () => {
    const bowl = SURFACES[0]
    for (const kind of ['gd', 'momentum', 'rmsprop', 'adam'] as const) {
      const lr = kind === 'gd' ? 0.1 : kind === 'momentum' ? 0.05 : 0.05
      const end = optimize(bowl, [2, 1], { kind, lr }, 600).at(-1)!
      expect(Math.hypot(end[0], end[1])).toBeLessThan(0.05)
    }
  })
})

describe('neural network', () => {
  it('backprop matches finite differences for every parameter', () => {
    for (const act of ['tanh', 'sigmoid', 'relu'] as const) {
      const net = initNet(3, act, 3)
      net.b1 = [0.11, -0.07, 0.05] // avoid relu kinks at exactly 0
      const x = [0.6, -1.2]
      const y = 1
      const g = backward(net, forward(net, x), y)
      const L = (n: Net) => loss(n, [x], [y])
      const h = 1e-6
      for (let j = 0; j < 3; j++) {
        for (let k = 0; k < 2; k++) {
          const a = structuredClone(net); a.W1[j][k] += h
          const b = structuredClone(net); b.W1[j][k] -= h
          close(g.W1[j][k], (L(a) - L(b)) / (2 * h), 1e-6)
        }
        const a = structuredClone(net); a.W2[j] += h
        const b = structuredClone(net); b.W2[j] -= h
        close(g.W2[j], (L(a) - L(b)) / (2 * h), 1e-6)
      }
    }
  })
  it('training reduces loss on XOR', () => {
    const { X, Y } = dataset('xor', 60)
    let net = initNet(6, 'tanh', 2)
    const l0 = loss(net, X, Y)
    for (let i = 0; i < 400; i++) net = trainStep(net, X, Y, 0.5)
    expect(loss(net, X, Y)).toBeLessThan(l0 * 0.5)
  })
})

describe('unsupervised', () => {
  it('PCA on points along y = x explains 100% variance', () => {
    const r = pca2([[0, 0], [1, 1], [2, 2], [3, 3]])
    close(r.explained, 1)
    close(r.reconErr, 0)
    close(Math.abs(r.vectors[0][0]), Math.SQRT1_2)
  })
  it('k-means steps never increase inertia', () => {
    const X = [[0, 0], [0, 1], [5, 5], [6, 5], [5, 6]]
    let C = [[0, 0], [0, 1]]
    let a = assign(X, C)
    let prev = inertia(X, a, C)
    for (let i = 0; i < 5; i++) {
      C = updateCentroids(X, a, C)
      const afterUpdate = inertia(X, a, C)
      expect(afterUpdate).toBeLessThanOrEqual(prev + 1e-12)
      a = assign(X, C)
      const afterAssign = inertia(X, a, C)
      expect(afterAssign).toBeLessThanOrEqual(afterUpdate + 1e-12)
      prev = afterAssign
    }
    close(prev, 4 / 3 + 0.5)
  })
  it('empty cluster keeps its centroid', () => {
    expect(updateCentroids([[0, 0]], [0], [[0, 0], [9, 9]])[1]).toEqual([9, 9])
  })
})

describe('probability and attention', () => {
  it('Bayes: 1% prevalence, 90% sensitivity, 91% specificity → ~9.2%', () => {
    close(bayesTest(0.01, 0.9, 0.91).posterior, 0.009 / (0.009 + 0.0891), 1e-12)
  })
  it('attention rows sum to 1, causal mask zeroes the future', () => {
    const X = [[1, 0], [0, 1], [1, 1]]
    const I = [[1, 0], [0, 1]]
    const r = attention(X, I, I, I, { causal: true })
    r.weights.forEach((row) => close(row.reduce((a, b) => a + b), 1))
    expect(r.weights[0][1]).toBe(0)
    expect(r.weights[0][0]).toBe(1)
    // token 2 attends to (1,0),(0,1) equally: scores 0/√2 each → out = mean
    close(r.out[1][0], r.weights[1][0])
  })
})
