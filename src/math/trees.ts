// Decision trees on 2D, two-class data: impurity, information gain, greedy growth and accuracy.

export type CPt = { x: number; y: number; c: 0 | 1 }
export type Crit = 'entropy' | 'gini'
export type Axis = 0 | 1
export type Box = [number, number, number, number] // x0, x1, y0, y1

/** Binary entropy in bits of the red share p: −p log₂ p − (1−p) log₂(1−p). */
export const H2 = (p: number) => (p <= 0 || p >= 1 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p))
/** Gini impurity of the red share p: 1 − p² − (1−p)² = 2p(1−p). */
export const G2 = (p: number) => 2 * p * (1 - p)
export const imp = (p: number, k: Crit) => (k === 'entropy' ? H2(p) : G2(p))

const coord = (p: CPt, a: Axis) => (a === 0 ? p.x : p.y)
export const count = (P: CPt[]) => {
  const n1 = P.reduce((s, p) => s + p.c, 0)
  return { n: P.length, n0: P.length - n1, n1, p: P.length ? n1 / P.length : 0 }
}

/** Split on coord < t. Gain = I(parent) − (n_L/n) I(L) − (n_R/n) I(R). */
export function split(P: CPt[], a: Axis, t: number, k: Crit) {
  const L = P.filter((p) => coord(p, a) < t)
  const R = P.filter((p) => coord(p, a) >= t)
  const par = count(P)
  const l = count(L)
  const r = count(R)
  const wl = par.n ? l.n / par.n : 0
  const wr = par.n ? r.n / par.n : 0
  const iP = imp(par.p, k)
  const iL = imp(l.p, k)
  const iR = imp(r.p, k)
  const child = wl * iL + wr * iR
  return { par, l, r, wl, wr, iP, iL, iR, child, gain: iP - child }
}

/** Candidate thresholds: midpoints between consecutive distinct coordinates. */
export function candidates(P: CPt[], a: Axis) {
  const v = [...new Set(P.map((p) => coord(p, a)))].sort((x, y) => x - y)
  return v.slice(1).map((x, i) => (x + v[i]) / 2)
}

/** Gain at every candidate threshold on one axis (the curve is constant between neighbouring data values). */
export const gainCurve = (P: CPt[], a: Axis, k: Crit) => candidates(P, a).map((t) => ({ t, gain: split(P, a, t, k).gain }))

/** Best single split over both axes; ties keep the first found (axis x₁ first, smaller threshold first). */
export function bestSplit(P: CPt[], k: Crit) {
  let best: { a: Axis; t: number; gain: number } | null = null
  for (const a of [0, 1] as Axis[])
    for (const { t, gain } of gainCurve(P, a, k)) if (!best || gain > best.gain + 1e-12) best = { a, t, gain }
  return best
}

export type Node = { id: number; depth: number; box: Box; n0: number; n1: number; split?: { a: Axis; t: number; gain: number; order: number }; kids?: [Node, Node] }

/**
 * Greedy growth, breadth first: every node at depth d is considered before depth d + 1.
 * A node splits when it is impure, below maxDepth, and the best split has positive gain.
 * `order` numbers the splits in the order they are made, so a stepper can replay the growth.
 */
export function grow(P: CPt[], maxDepth: number, k: Crit, box: Box = [-3, 3, -3, 3]): Node {
  let id = 0
  let order = 0
  const make = (Q: CPt[], depth: number, b: Box): Node => {
    const c = count(Q)
    return { id: id++, depth, box: b, n0: c.n0, n1: c.n1 }
  }
  const root = make(P, 0, box)
  const queue: [Node, CPt[]][] = [[root, P]]
  while (queue.length) {
    const [node, Q] = queue.shift()!
    if (node.depth >= maxDepth || node.n0 === 0 || node.n1 === 0) continue
    const b = bestSplit(Q, k)
    if (!b || b.gain <= 1e-12) continue
    node.split = { ...b, order: order++ }
    const L = Q.filter((p) => coord(p, b.a) < b.t)
    const R = Q.filter((p) => coord(p, b.a) >= b.t)
    const [x0, x1, y0, y1] = node.box
    const bl: Box = b.a === 0 ? [x0, b.t, y0, y1] : [x0, x1, y0, b.t]
    const br: Box = b.a === 0 ? [b.t, x1, y0, y1] : [x0, x1, b.t, y1]
    node.kids = [make(L, node.depth + 1, bl), make(R, node.depth + 1, br)]
    queue.push([node.kids[0], L], [node.kids[1], R])
  }
  return root
}

/** The tree as it looked after the first `steps` splits (splits with order ≥ steps are undone). */
export function prune(n: Node, steps: number): Node {
  if (!n.split || n.split.order >= steps) return { ...n, split: undefined, kids: undefined }
  return { ...n, kids: [prune(n.kids![0], steps), prune(n.kids![1], steps)] }
}

export const nodes = (n: Node): Node[] => [n, ...(n.kids ? [...nodes(n.kids[0]), ...nodes(n.kids[1])] : [])]
export const leaves = (n: Node): Node[] => (n.kids ? [...leaves(n.kids[0]), ...leaves(n.kids[1])] : [n])
export const nSplits = (n: Node) => nodes(n).filter((m) => m.split).length

/** Majority vote of the leaf containing (x, y); an exact tie predicts blue (0). */
export function predict(n: Node, x: number, y: number): 0 | 1 {
  let m = n
  while (m.kids && m.split) m = (m.split.a === 0 ? x : y) < m.split.t ? m.kids[0] : m.kids[1]
  return m.n1 > m.n0 ? 1 : 0
}

export const accuracy = (n: Node, P: CPt[]) => (P.length ? P.filter((p) => predict(n, p.x, p.y) === p.c).length / P.length : 0)
