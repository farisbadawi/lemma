// Message passing on a small graph: adjacency, mean aggregation, hop distances and over-smoothing.

export type Edge = [number, number]

/** Symmetric 0/1 adjacency matrix of an undirected graph with n nodes. */
export function adjacency(n: number, edges: Edge[]): number[][] {
  const A = Array.from({ length: n }, () => new Array(n).fill(0))
  for (const [i, j] of edges) if (i !== j) A[i][j] = A[j][i] = 1
  return A
}

/** Â = D̃⁻¹(A + I): each row averages a node with its neighbours (mean of neighbours plus self). Rows sum to 1. */
export function meanAdj(A: number[][]): number[][] {
  return A.map((row, i) => {
    const deg = row.reduce((s, v) => s + v, 0) + 1
    return row.map((v, j) => (v + (i === j ? 1 : 0)) / deg)
  })
}

/** Â = D̃^(−1/2)(A + I)D̃^(−1/2): the symmetric normalization used by GCN. */
export function symAdj(A: number[][]): number[][] {
  const d = A.map((row) => row.reduce((s, v) => s + v, 0) + 1)
  return A.map((row, i) => row.map((v, j) => (v + (i === j ? 1 : 0)) / Math.sqrt(d[i] * d[j])))
}

export const matmul = (X: number[][], Y: number[][]) => X.map((row) => Y[0].map((_, j) => row.reduce((s, v, k) => s + v * Y[k][j], 0)))

/** One message-passing layer: H′ = Â H W, optionally followed by ReLU. H is n × d, W is d × d′. */
export function propagate(Ahat: number[][], H: number[][], W: number[][], relu = false): number[][] {
  const out = matmul(matmul(Ahat, H), W)
  return relu ? out.map((r) => r.map((v) => Math.max(0, v))) : out
}

/** Breadth-first hop distances from `src` (Infinity when unreachable). */
export function hops(n: number, edges: Edge[], src: number): number[] {
  const nb: number[][] = Array.from({ length: n }, () => [])
  for (const [i, j] of edges) if (i !== j) (nb[i].push(j), nb[j].push(i))
  const d = new Array(n).fill(Infinity)
  d[src] = 0
  const q = [src]
  while (q.length) {
    const u = q.shift()!
    for (const v of nb[u]) if (d[v] === Infinity) (d[v] = d[u] + 1, q.push(v))
  }
  return d
}

/**
 * Relative spread of node features: sqrt(Σᵢ‖hᵢ − h̄‖² / Σᵢ‖hᵢ‖²). 0 means every node holds the same vector;
 * it ignores overall scale, so multiplying by a weight does not change it.
 */
export function spread(H: number[][]): number {
  const n = H.length
  const d = H[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, c) => H.reduce((s, h) => s + h[c], 0) / n)
  let num = 0
  let den = 0
  for (const h of H)
    for (let c = 0; c < d; c++) {
      num += (h[c] - mean[c]) ** 2
      den += h[c] ** 2
    }
  return den > 1e-300 ? Math.sqrt(num / den) : 0
}

/** Features after each of k layers: [H⁽⁰⁾, H⁽¹⁾, …, H⁽ᵏ⁾]. */
export function history(Ahat: number[][], H0: number[][], W: number[][], k: number, relu = false): number[][][] {
  const out = [H0]
  for (let i = 0; i < k; i++) out.push(propagate(Ahat, out[i], W, relu))
  return out
}

/** Toggle an undirected edge. */
export function toggleEdge(edges: Edge[], i: number, j: number): Edge[] {
  const has = edges.some(([a, b]) => (a === i && b === j) || (a === j && b === i))
  return has ? edges.filter(([a, b]) => !((a === i && b === j) || (a === j && b === i))) : [...edges, [i, j]]
}
