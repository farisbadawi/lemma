import { describe, expect, it } from 'vitest'
import { matmul, matvec, norm, solve, transpose } from './linalg'
import { mulberry32 } from './prob'
import { cond2, featureHessian, gdQuad, nearlyParallel, perturb, sing2, solutionEllipse, worstNudge } from './conditioning'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('condition number', () => {
  it('diag(10, 0.1) has κ = 100; scaled identity and rotations have κ = 1', () => {
    close(cond2([[10, 0], [0, 0.1]]), 100)
    close(cond2([[0.001, 0], [0, 0.001]]), 1)
    close(cond2([[0.8, -0.6], [0.6, 0.8]]), 1)
    expect(cond2([[1, 2], [2, 4]])).toBe(Infinity)
  })
  it('nearly parallel lines with ε = 0.01 have κ ≈ 402', () => {
    const [s1, s2] = sing2(nearlyParallel(0.01))
    close(s1 * s2, 0.01, 1e-12) // |det| = σ1σ2
    close(cond2(nearlyParallel(0.01)), 402.0, 0.1)
  })
  it('forming AᵀA squares the condition number', () => {
    const A = [[2, 1], [1.5, 0.9]]
    close(cond2(matmul(transpose(A), A)), cond2(A) ** 2, 1e-6 * cond2(A) ** 2)
  })
})

describe('sensitivity of Ax = b', () => {
  it('worked example: nudging b₂ by 0.01 moves x from (1, 1) to (0, 2)', () => {
    const A = nearlyParallel(0.01)
    const p = perturb(A, [2, 2.01], [0, 0.01])!
    close(p.x[0], 1, 1e-9)
    close(p.x[1], 1, 1e-9)
    close(p.xp[0], 0, 1e-9)
    close(p.xp[1], 2, 1e-9)
    close(p.relX, 1, 1e-9)
    close(p.relB, 0.01 / Math.hypot(2, 2.01), 1e-12)
    expect(p.relX).toBeLessThanOrEqual(p.bound)
  })
  it('the bound relX ≤ κ·relB holds for random nudges', () => {
    const r = mulberry32(4)
    const A = nearlyParallel(0.05)
    const b = matvec(A, [1, 1])
    for (let i = 0; i < 200; i++) {
      const p = perturb(A, b, [(r() - 0.5) * 0.1, (r() - 0.5) * 0.1])!
      expect(p.relX).toBeLessThanOrEqual(p.bound * (1 + 1e-9))
    }
  })
  it('the worst nudge is amplified by exactly 1/σmin', () => {
    const A = nearlyParallel(0.05)
    const u = worstNudge(A)
    const d = solve(A, u)!
    close(norm(d), 1 / sing2(A)[1], 1e-6)
    const e = solutionEllipse(A, [1, 1], 0.01)
    const far = Math.max(...e.map((p) => Math.hypot(p[0] - 1, p[1] - 1)))
    close(far, 0.01 / sing2(A)[1], 1e-3 * far)
  })
})

describe('ill-conditioned loss surfaces', () => {
  it('gradient descent needs far more steps as κ grows; standardizing fixes scale but not correlation', () => {
    const steps = (s: number, rho: number) => gdQuad(featureHessian(s, rho), [2, 1]).length - 1
    expect(steps(1, 0)).toBeLessThanOrEqual(2)
    expect(steps(10, 0)).toBeGreaterThan(300)
    expect(steps(1, 0.9)).toBeGreaterThan(50)
    close(cond2(featureHessian(1, 0.9)), 19, 1e-9)
  })
  it('a 0.35% nudge moves the nearly parallel solution by 100% of its size, as the prediction says', () => {
    const [b, db] = [[2, 2.01], [0, 0.01]]
    const A = nearlyParallel(0.01)
    const x = solve(A, b)!
    const moved = solve(A, [b[0] + db[0], b[1] + db[1]])!.map((v, i) => v - x[i])
    close(norm(db) / norm(b), 0.0035, 1e-4)
    close(norm(moved) / norm(x), 1, 1e-6)
  })
})
