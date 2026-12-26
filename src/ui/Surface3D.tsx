// A scalar field z = f(x, y) in [0, 1] as a sunlit block you can turn, with paths and points lying on it.
import { useEffect, useRef, useState } from 'react'
import { cssRGB } from '../lib/theme'
import { REDUCED } from './motion'
import { FIGURE, LOOKS, createRelief, type Dom, type Look } from './relief'

export type Overlay = { paths?: { pts: number[][]; color: string }[]; points?: { p: number[]; color: string }[] }
type Props = Overlay & { f: (x: number, y: number) => number; fkey: string; dom: Dom; colors?: [string, string, string?]; width: number; height: number }

const cache = new Map<string, string>()
function hexOf(c: string) {
  if (c.startsWith('#')) return c
  let v = cache.get(c)
  if (!v) cache.set(c, (v = '#' + cssRGB(c.replace(/^var\((.*)\)$/, '$1')).map((n) => Math.round(n).toString(16).padStart(2, '0')).join('')))
  return v
}
const mix = (a: string, b: string, t: number) => '#' + [1, 3, 5].map((i) => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t).toString(16).padStart(2, '0')).join('')
/** Low to high in the figure's own colours; a plain loss gets the green valleys and pale hills of the home page. */
function rampOf(colors?: Props['colors']): string[] {
  if (!colors || colors[0].includes('paper')) return LOOKS.light.ramp
  const [a, b] = [hexOf(colors[0]), hexOf(colors[1])]
  const m = colors[2] ? (colors[2].includes('paper') ? '#d9d7dc' : hexOf(colors[2])) : mix(a, b, 0.5)
  return [0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (t < 0.5 ? mix(a, m, t * 2) : mix(m, b, t * 2 - 1)))
}
const N = 88

export function Surface3D(props: Props) {
  const host = useRef<HTMLDivElement>(null)
  const live = useRef(props)
  live.current = props
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const box = host.current!
    const canvas = document.createElement('canvas')
    box.append(canvas)
    const r = createRelief(canvas, { zs: 0.72, step: 0.1, block: true, meshN: [N * 2 - 1, N * 2 - 1], range: [0, 0.72] })
    if (!r) return setFailed(true)
    const view = { yaw: 0.6, tilt: 0.66, grab: null as null | { x: number; y: number }, spin: 0 }
    let [raf, key, cords, visible] = [0, '', '', true]
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting))
    io.observe(canvas)
    const down = (e: PointerEvent) => {
      view.grab = { x: e.clientX, y: e.clientY }
      canvas.setPointerCapture(e.pointerId)
    }
    const move = (e: PointerEvent) => {
      if (!view.grab) return
      view.spin = -(e.clientX - view.grab.x) * 0.008
      view.yaw += view.spin
      view.tilt = Math.max(0.2, Math.min(1.4, view.tilt + (e.clientY - view.grab.y) * 0.005))
      view.grab = { x: e.clientX, y: e.clientY }
    }
    const up = () => (view.grab = null)
    canvas.addEventListener('pointerdown', down)
    canvas.addEventListener('pointermove', move)
    canvas.addEventListener('pointerup', up)
    canvas.addEventListener('pointercancel', up)
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      if (!visible) return
      const { f, fkey, dom, colors, paths, points } = live.current
      const [x0, x1, y0, y1] = dom
      // Everything is drawn over the square from -1 to 1, so one camera suits every figure.
      const to = (p: number[]) => [((p[0] - x0) / (x1 - x0)) * 2 - 1, ((p[1] - y0) / (y1 - y0)) * 2 - 1]
      const fresh = key !== fkey
      if (fresh) {
        key = fkey
        r.setField({ f: (u, v) => { const z = f(x0 + ((u + 1) / 2) * (x1 - x0), y0 + ((v + 1) / 2) * (y1 - y0)); return Number.isFinite(z) ? Math.max(0, Math.min(1, z)) : 0 }, dom: [-1, 1, -1, 1], nx: N * 2, ny: N * 2 })
      }
      const drawn = (paths ?? []).map((q) => ({ color: hexOf(q.color), radius: 0.011, straight: true, pts: q.pts.filter((p) => p.every(Number.isFinite)).map(to).filter((p) => Math.abs(p[0]) <= 1 && Math.abs(p[1]) <= 1) }))
      const stamp = drawn.map((d) => d.color + d.pts.length + (d.pts.at(-1) ?? '') + (d.pts[0] ?? '')).join('|')
      if (fresh || stamp !== cords) ((cords = stamp), r.setCords(drawn.filter((d) => d.pts.length > 1)))
      if (!view.grab) ((view.yaw += view.spin), (view.spin *= 0.94))
      const look: Look = { ...FIGURE, ramp: rampOf(colors) }
      const on = (p: number[]) => Math.abs(p[0]) <= 1 && Math.abs(p[1]) <= 1
      r.draw({ at: [0, 0, 0.2], yaw: view.yaw + (REDUCED || view.grab ? 0 : 0.12 * Math.sin(now / 3800)), tilt: view.tilt, dist: Math.max(5.1, (5.1 * 1.15 * canvas.clientHeight) / Math.max(1, canvas.clientWidth)), fov: 0.56 }, look, {
        dark: 0.5,
        balls: [
          ...drawn.filter((d) => d.pts.length).map((d) => ({ p: d.pts.at(-1) as [number, number], color: d.color, r: 0.04 })),
          ...(points ?? []).map((q) => ({ p: to(q.p) as [number, number], color: hexOf(q.color), r: 0.032 })).filter((q) => on(q.p)),
        ],
      })
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      io.disconnect()
      r.dispose()
      canvas.remove()
    }
  }, [])
  return (
    <div ref={host} className="surface" role="img" aria-label="Three-dimensional view of the surface. Drag to turn it." style={{ width: props.width, height: props.height }}>
      {failed && <p>This device cannot draw the 3D view. The flat map shows the same values.</p>}
    </div>
  )
}
