import { describe, expect, it } from 'vitest'
import { gap, gdPath, histogram, makeHouses, meanStd, mse, olsFit, sliceProblem, standardize, stepsToConverge } from './scaling'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const H = makeHouses()

describe('standardization', () => {
  it('gives mean 0 and standard deviation 1', () => {
    const z = standardize(H.map((h) => h.size))
    const { mu, sigma } = meanStd(z)
    close(mu, 0, 1e-12)
    close(sigma, 1, 1e-12)
  })
  it('worked example: house 2 (179 m², 4 rooms)', () => {
    const s = meanStd(H.map((h) => h.size))
    const r = meanStd(H.map((h) => h.rooms))
    expect(H[1]).toEqual({ size: 179, rooms: 4, price: 414 })
    close(s.mu, 119.95, 1e-9)
    close(s.sigma, 36.3, 0.005)
    close((179 - s.mu) / s.sigma, 1.63, 0.005)
    close(r.mu, 2.875, 1e-9)
    close(r.sigma, 1.47, 0.005)
    close((4 - r.mu) / r.sigma, 0.77, 0.005)
  })
  it('a constant feature standardizes to zeros instead of dividing by zero', () => {
    expect(standardize([3, 3, 3])).toEqual([0, 0, 0])
  })
  it('histogram counts', () => {
    expect(histogram([0.1, 0.5, 1.2, 2.9, 3.5], 0, 1, 3)).toEqual([2, 1, 1])
  })
})

describe('the loss slice gradient descent sees', () => {
  const modes: [number, number][] = [
    [0, 0],
    [0, 1],
    [1, 1],
  ]
  it('the quadratic form matches the loss computed from the data', () => {
    for (const [c, s] of modes) {
      const P = sliceProblem(H, c, s)
      for (const w of [[0, 0], [P.wStar[0] * 0.5, P.wStar[1] * 1.7], [P.wStar[0] + 0.3, -2]]) close(mse(H, P.z, w, P.bStar) - P.Lstar, gap(P.A, P.wStar, w), 1e-6 * (1 + P.Lstar))
    }
  })
  it('rescaling only reparameterizes: every mode makes identical predictions', () => {
    const fit = olsFit(H)
    for (const [c, s] of modes) {
      const P = sliceProblem(H, c, s)
      for (const h of H.slice(0, 5)) close(P.wStar[0] * P.z(h)[0] + P.wStar[1] * P.z(h)[1] + P.bStar, fit.w[0] * h.size + fit.w[1] * h.rooms + fit.b, 1e-8)
    }
  })
  it('standardized Hessian is twice the correlation matrix, κ = (1+ρ)/(1−ρ), and b* is the mean price', () => {
    const P = sliceProblem(H, 1, 1)
    close(P.A[0][0], 1, 1e-12)
    close(P.A[1][1], 1, 1e-12)
    const rho = P.A[0][1]
    close(P.kappa, (1 + Math.abs(rho)) / (1 - Math.abs(rho)), 1e-9)
    close(P.bStar, meanStd(H.map((h) => h.price)).mu, 1e-9)
  })
  it('raw features are badly conditioned and slow; standardized are fast', () => {
    const steps = modes.map(([c, s]) => {
      const P = sliceProblem(H, c, s)
      return { k: P.kappa, n: stepsToConverge(P.A, P.wStar, [0, 0], 1 / P.lmax, 1e-3 * P.Lstar) }
    })
    expect(steps[0].k).toBeGreaterThan(5000)
    expect(steps[0].n).toBeGreaterThan(10000)
    expect(steps[1].n).toBeLessThan(steps[0].n / 50)
    expect(steps[2].k).toBeLessThan(8)
    expect(steps[2].n).toBeLessThan(30)
  })
  it('gradient descent converges on the standardized problem', () => {
    const P = sliceProblem(H, 1, 1)
    const path = gdPath(P.A, P.wStar, [0, 0], 1 / P.lmax, 60)
    const end = path[path.length - 1]
    close(end[0], P.wStar[0], 1e-3)
    close(end[1], P.wStar[1], 1e-3)
  })
})
