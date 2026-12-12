import { describe, expect, it } from 'vitest'
import { Tape, example } from './autodiff'
import { numGrad } from './optim'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('reverse-mode autodiff', () => {
  it('worked example: f = (xy + sin x)·y at (1, 2)', () => {
    const t = example(1, 2)
    const vals = t.nodes.map((n) => n.value)
    close(vals[5], (2 + Math.sin(1)) * 2)
    const adj = t.backward()
    close(adj[0], 2 * (2 + Math.cos(1))) // ∂f/∂x = y(y + cos x)
    close(adj[1], 2 + Math.sin(1) + 2) // ∂f/∂y = xy + sin x + xy
    expect(adj[5]).toBe(1)
    close(adj[4], 2) // c̄ = y
  })
  it('matches central differences on random points', () => {
    for (const [x, y] of [
      [0.3, -1.2],
      [-2, 0.7],
      [1.7, 2.4],
    ]) {
      const t = example(x, y)
      const g = numGrad(([a, b]) => (a * b + Math.sin(a)) * b, [x, y])
      const adj = t.backward()
      close(adj[0], g[0], 1e-6)
      close(adj[1], g[1], 1e-6)
    }
  })
  it('a node used twice accumulates both contributions (x·x has slope 2x)', () => {
    const t = new Tape()
    const x = t.input('x', 3)
    t.mul(x, x)
    expect(t.backward()[x]).toBe(6)
  })
  it('handles a small neuron with every unary op', () => {
    const t = new Tape()
    const w = t.input('w', 0.4)
    const x = t.input('x', 1.5)
    const b = t.input('b', -0.2)
    const z = t.add(t.mul(w, x), b)
    const p = t.un('sigmoid', z)
    const l = t.un('log', p)
    const e = t.add(t.un('tanh', z), t.un('exp', t.un('cos', t.un('sq', t.sub(z, l)))))
    const out = t.add(l, e)
    const f = ([W, X, B]: number[]) => {
      const Z = W * X + B
      const L = Math.log(1 / (1 + Math.exp(-Z)))
      return L + Math.tanh(Z) + Math.exp(Math.cos((Z - L) ** 2))
    }
    const g = numGrad(f, [0.4, 1.5, -0.2])
    const adj = t.backward(out)
    ;[w, x, b].forEach((id, i) => close(adj[id], g[i], 1e-6))
  })
  it('setInputs re-runs the forward pass and the step trace ends at the full gradient', () => {
    const t = example(1, 2)
    t.setInputs({ x: -0.5, y: 1.3 })
    close(t.v(5), (-0.5 * 1.3 + Math.sin(-0.5)) * 1.3)
    const steps = t.backwardSteps()
    expect(steps.map((s) => s.node)).toEqual([5, 4, 3, 2])
    const last = steps[steps.length - 1].adj
    const adj = t.backward()
    adj.forEach((v, i) => close(last[i], v))
  })
})

describe('forward mode', () => {
  it('one sweep per input reproduces each gradient component', () => {
    const t = example(0.8, -1.1)
    const adj = t.backward()
    close(t.tangents(0)[5], adj[0])
    close(t.tangents(1)[5], adj[1])
  })
})
