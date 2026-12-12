// A tiny automatic differentiation engine: a tape of elementary operations, a reverse-mode sweep
// (adjoints ∂out/∂node for every node at once) and a forward-mode sweep (tangents for one input).
import { sigmoid } from './ml'

export type UnOp = 'sin' | 'cos' | 'exp' | 'log' | 'tanh' | 'sigmoid' | 'sq'
export type Op = 'input' | 'const' | 'add' | 'sub' | 'mul' | UnOp
export type Node = { id: number; op: Op; args: number[]; name: string; value: number }

/** Each unary op: its value and its derivative (given the input a and the output value). */
const UN: Record<UnOp, { f: (a: number) => number; d: (a: number, out: number) => number }> = {
  sin: { f: Math.sin, d: (a) => Math.cos(a) },
  cos: { f: Math.cos, d: (a) => -Math.sin(a) },
  exp: { f: Math.exp, d: (_, o) => o },
  log: { f: Math.log, d: (a) => 1 / a },
  tanh: { f: Math.tanh, d: (_, o) => 1 - o * o },
  sigmoid: { f: sigmoid, d: (_, o) => o * (1 - o) },
  sq: { f: (a) => a * a, d: (a) => 2 * a },
}

export type BackStep = { node: number; sends: { to: number; local: number; incoming: number }[]; adj: number[] }

export class Tape {
  nodes: Node[] = []

  private push(op: Op, args: number[], name: string, value: number) {
    const id = this.nodes.length
    this.nodes.push({ id, op, args, name: name || `v${id}`, value })
    return id
  }
  v = (i: number) => this.nodes[i].value
  input = (name: string, value: number) => this.push('input', [], name, value)
  constant = (value: number) => this.push('const', [], String(value), value)
  add = (a: number, b: number, name = '') => this.push('add', [a, b], name, this.v(a) + this.v(b))
  sub = (a: number, b: number, name = '') => this.push('sub', [a, b], name, this.v(a) - this.v(b))
  mul = (a: number, b: number, name = '') => this.push('mul', [a, b], name, this.v(a) * this.v(b))
  un = (op: UnOp, a: number, name = '') => this.push(op, [a], name, UN[op].f(this.v(a)))

  /** Re-run the forward pass in creation order (a valid topological order) with new input values. */
  setInputs(vals: Record<string, number>) {
    for (const n of this.nodes) {
      const [a, b] = n.args.map(this.v)
      if (n.op === 'input') n.value = vals[n.name] ?? n.value
      else if (n.op === 'add') n.value = a + b
      else if (n.op === 'sub') n.value = a - b
      else if (n.op === 'mul') n.value = a * b
      else if (n.op !== 'const') n.value = UN[n.op].f(a)
    }
  }

  /** Local partial derivatives ∂node/∂arg, one per argument, at the current values. */
  local(i: number): number[] {
    const n = this.nodes[i]
    const [a, b] = n.args.map(this.v)
    if (n.op === 'add') return [1, 1]
    if (n.op === 'sub') return [1, -1]
    if (n.op === 'mul') return [b, a]
    if (n.op === 'input' || n.op === 'const') return []
    return [UN[n.op].d(a, n.value)]
  }

  /** Reverse mode: one backward sweep gives ∂out/∂node for every node. */
  backward(out = this.nodes.length - 1): number[] {
    const adj: number[] = this.nodes.map(() => 0)
    adj[out] = 1 // seed: ∂out/∂out = 1
    for (let i = out; i >= 0; i--) {
      const loc = this.local(i)
      this.nodes[i].args.forEach((a, k) => (adj[a] += loc[k] * adj[i])) // accumulate: a node may feed several others
    }
    return adj
  }

  /** The same sweep, recorded step by step (only nodes that pass something back are listed). */
  backwardSteps(out = this.nodes.length - 1): BackStep[] {
    const adj: number[] = this.nodes.map(() => 0)
    adj[out] = 1
    const steps: BackStep[] = []
    for (let i = out; i >= 0; i--) {
      const n = this.nodes[i]
      if (!n.args.length) continue
      const loc = this.local(i)
      const sends = n.args.map((a, k) => ({ to: a, local: loc[k], incoming: adj[i] }))
      sends.forEach((s) => (adj[s.to] += s.local * s.incoming))
      steps.push({ node: i, sends, adj: [...adj] })
    }
    return steps
  }

  /** Forward mode: tangents ∂node/∂seed for every node, in one forward sweep. */
  tangents(seed: number): number[] {
    const dot: number[] = this.nodes.map((_, i) => (i === seed ? 1 : 0))
    for (let i = 0; i < this.nodes.length; i++) {
      const n = this.nodes[i]
      if (!n.args.length) continue
      const loc = this.local(i)
      dot[i] = n.args.reduce((s, a, k) => s + loc[k] * dot[a], 0)
    }
    return dot
  }
}

/** The lesson's example: f(x, y) = (x·y + sin x)·y. Node ids: x 0, y 1, a 2, b 3, c 4, f 5. */
export function example(x: number, y: number) {
  const t = new Tape()
  const X = t.input('x', x)
  const Y = t.input('y', y)
  const A = t.mul(X, Y, 'a')
  const B = t.un('sin', X, 'b')
  const C = t.add(A, B, 'c')
  t.mul(C, Y, 'f')
  return t
}
