import { describe, expect, it } from 'vitest'
import { CHAINS, PATHS, SURF, jacNum, layer, nearestT, nudge, pathRate } from './chain'
import { numDeriv } from './optim'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('1D chain rule', () => {
  it('f′(g(x))·g′(x) matches the numerical derivative of the composition', () => {
    for (const c of CHAINS)
      for (const x of [-1.3, -0.2, 0.4, 1.1, 1.9]) {
        const n = nudge(c, x, 0.01)
        close(n.exact, numDeriv((t) => c.f.f(c.g.f(t)), x), 1e-6)
      }
  })
  it('the ratios multiply exactly for any finite nudge', () => {
    const n = nudge(CHAINS[0], 1.2, 0.3)
    close(n.rY * n.rU, n.rT, 1e-12)
  })
  it('worked examples: σ(2x − 1) at 0.5 has slope 0.5; sin(x²) at 1.2 has slope 2.4 cos 1.44', () => {
    close(nudge(CHAINS[1], 0.5, 0.01).exact, 0.5, 1e-12)
    close(nudge(CHAINS[0], 1.2, 0.01).exact, 2.4 * Math.cos(1.44), 1e-12)
    close(nudge(CHAINS[1], 0.5, 1e-4).rT, 0.5, 1e-4)
  })
  it('a flat inner stage gives no Δy/Δu ratio but a zero total slope', () => {
    const n = nudge(CHAINS[2], Math.PI / 2 - 0.05, 0.1) // symmetric about the peak of sin
    expect(n.rY).toBeNaN()
    close(nudge(CHAINS[2], Math.PI / 2, 0.01).exact, 0, 1e-12)
  })
})

describe('chain rule along a path', () => {
  it('∇f · p′(t) equals the derivative of f(p(t))', () => {
    for (const path of PATHS)
      for (const t of [0.3, 1, 2.2]) {
        const r = pathRate(path, t)
        close(r.rate, numDeriv((s) => SURF.f(path.p(s)), t), 1e-5)
      }
  })
  it('worked example: the line at t = 1 gives (2, 4)·(1, 0.5) = 4', () => {
    const r = pathRate(PATHS[0], 1)
    expect(r.p).toEqual([1, 1])
    expect(r.g).toEqual([2, 4])
    close(r.rate, 4, 1e-12)
  })
  it('circle at t = 0 runs along a contour, so df/dt = 0', () => {
    close(pathRate(PATHS[1], 0).rate, 0, 1e-12)
  })
  it('nearestT recovers the parameter of a point on the path', () => {
    const [x, y] = PATHS[1].p(2)
    close(nearestT(PATHS[1], x, y, 2000), 2, 0.01)
  })
})

describe('Jacobians multiply', () => {
  it('J of tanh(Wx) equals diag(1 − tanh²)·W and the numerical Jacobian', () => {
    for (const x of [
      [0.3, -0.7],
      [1.5, 0.4],
      [-1, 2],
    ]) {
      const L = layer(x)
      const N = jacNum((v) => layer(v).y, x)
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) close(L.J[i][j], N[i][j], 1e-7)
    }
  })
  it('jacNum puts outputs on rows and inputs on columns', () => {
    const J = jacNum(([a, b]) => [a * b, a + 3 * b, a * a], [2, 5])
    const want = [
      [5, 2],
      [1, 3],
      [4, 0],
    ]
    for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) close(J[i][j], want[i][j], 1e-6)
  })
})
