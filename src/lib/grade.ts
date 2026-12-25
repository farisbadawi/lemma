/** Is a typed number close enough? `tol` is a share of the answer. Below 1 it is also capped at 3% of the answer, so 0 never passes for 0.0115. */
export function isClose(x: number, answer: number, tol = 0.01) {
  const a = Math.abs(answer)
  const room = a === 0 ? Math.min(tol, 0.005) : a < 1 ? Math.min(tol, 0.03 * a) : tol * a
  return Math.abs(x - answer) <= room + 1e-12
}

/** Practice, placement and final tests ask for 3 decimals. Two correct significant digits also pass, but 0 never passes for a small answer. */
export function isAnswer(x: number, answer: number) {
  const a = Math.abs(answer)
  return Math.abs(x - answer) <= Math.max(0.00051, Math.min(0.0051, 0.02 * a), 0.0005 * a)
}
