// Marching squares: iso-lines of f(x, y) on a grid, returned as line segments in data coordinates.
import type { Dom, Scale } from './Plot'

export function contours(f: (x: number, y: number) => number, dom: Dom, levels: number[], n = 70) {
  const [x0, x1, y0, y1] = dom
  const nx = n
  const ny = Math.round((n * (y1 - y0)) / (x1 - x0))
  const dx = (x1 - x0) / nx
  const dy = (y1 - y0) / ny
  const v: number[][] = []
  for (let j = 0; j <= ny; j++) {
    v.push([])
    for (let i = 0; i <= nx; i++) v[j].push(f(x0 + i * dx, y0 + j * dy))
  }
  return levels.map((L) => {
    const segs: number[][] = []
    const lerp = (a: number, b: number) => (L - a) / (b - a)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const a = v[j][i] // bottom-left
        const b = v[j][i + 1] // bottom-right
        const c = v[j + 1][i + 1] // top-right
        const d = v[j + 1][i] // top-left
        const X = x0 + i * dx
        const Y = y0 + j * dy
        const pts: number[][] = []
        if (a < L !== b < L) pts.push([X + lerp(a, b) * dx, Y])
        if (b < L !== c < L) pts.push([X + dx, Y + lerp(b, c) * dy])
        if (d < L !== c < L) pts.push([X + lerp(d, c) * dx, Y + dy])
        if (a < L !== d < L) pts.push([X, Y + lerp(a, d) * dy])
        if (pts.length === 2) segs.push([...pts[0], ...pts[1]])
        else if (pts.length === 4) segs.push([...pts[0], ...pts[1]], [...pts[2], ...pts[3]])
      }
    return { level: L, segs }
  })
}

export const segPath = (s: Scale, segs: number[][]) => segs.map(([a, b, c, d]) => `M${s.x(a).toFixed(1)} ${s.y(b).toFixed(1)}L${s.x(c).toFixed(1)} ${s.y(d).toFixed(1)}`).join('')

/** Levels spaced geometrically between the min and max of f on the domain, which suits bowl-shaped losses. */
export function geoLevels(min: number, max: number, k = 12) {
  const lo = Math.max(1e-3, min)
  const out: number[] = []
  for (let i = 1; i <= k; i++) out.push(min + (lo * Math.pow(max / lo, i / k) - lo))
  return out
}
