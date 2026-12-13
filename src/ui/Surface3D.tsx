// A scalar field z = f(x, y) in [0, 1] drawn as a rotatable 3D surface (canvas, painter's algorithm).
// Drag to rotate and tilt; it sways gently when idle. Optional glowing paths and points lie on the surface.
import { useEffect, useRef } from 'react'
import { cssRGB } from '../lib/theme'
import { REDUCED } from './motion'

export type Overlay = { paths?: { pts: number[][]; color: string }[]; points?: { p: number[]; color: string }[] }
type Props = Overlay & { f: (x: number, y: number) => number; fkey: string; dom: [number, number, number, number]; colors?: [string, string, string?]; width: number; height: number }

const cache = new Map<string, number[]>()
function rgbOf(c: string): number[] {
  let v = cache.get(c)
  if (!v) {
    v = c.startsWith('#') ? [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)) : cssRGB(c.replace(/^var\((.*)\)$/, '$1'))
    cache.set(c, v)
  }
  return v
}
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * t)

export function Surface3D(props: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  const live = useRef(props)
  live.current = props
  useEffect(() => {
    const c = ref.current!
    const ctx = c.getContext('2d')!
    const N = 40
    const view = { yaw: 0.75, tilt: 0.52, drag: false, lx: 0, ly: 0, vel: 0 }
    let grid: { key: string; z: Float32Array } | null = null
    let visible = true
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting))
    io.observe(c)
    const down = (e: PointerEvent) => {
      view.drag = true
      view.lx = e.clientX
      view.ly = e.clientY
      c.setPointerCapture(e.pointerId)
    }
    const move = (e: PointerEvent) => {
      if (!view.drag) return
      view.vel = (e.clientX - view.lx) * 0.008
      view.yaw += view.vel
      view.tilt = Math.max(0.18, Math.min(0.92, view.tilt + (e.clientY - view.ly) * 0.004))
      view.lx = e.clientX
      view.ly = e.clientY
    }
    const up = () => (view.drag = false)
    c.addEventListener('pointerdown', down)
    c.addEventListener('pointermove', move)
    c.addEventListener('pointerup', up)
    c.addEventListener('pointercancel', up)
    let raf = 0
    const t0 = performance.now()
    const quads = Array.from({ length: N * N }, (_, q) => q)
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      if (!visible) return
      const { f, fkey, dom, colors, paths, points, width: W, height: H } = live.current
      const [x0, x1, y0, y1] = dom
      const clamp = (v: number) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0)
      if (!grid || grid.key !== fkey) {
        const z = new Float32Array((N + 1) * (N + 1))
        for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) z[j * (N + 1) + i] = clamp(f(x0 + ((x1 - x0) * i) / N, y0 + ((y1 - y0) * j) / N))
        grid = { key: fkey, z }
      }
      const dpr = Math.min(2, devicePixelRatio || 1)
      if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) (c.width = Math.round(W * dpr)), (c.height = Math.round(H * dpr))
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, W, H)
      if (!view.drag) {
        view.yaw += view.vel
        view.vel *= 0.94
      }
      const yaw = view.yaw + (REDUCED || view.drag ? 0 : 0.22 * Math.sin((now - t0) * 0.0004))
      const ca = Math.cos(yaw)
      const sa = Math.sin(yaw)
      const m = Math.max(x1 - x0, y1 - y0) / 2
      const sc = Math.min(W, H * 1.3) / 2.65
      const rise = Math.sqrt(1 - view.tilt * view.tilt) * 0.95
      const P = (x: number, y: number, z: number) => {
        const ux = (x - (x0 + x1) / 2) / m
        const uy = (y - (y0 + y1) / 2) / m
        const xr = ux * ca - uy * sa
        const yr = ux * sa + uy * ca
        return [W / 2 + sc * xr, H * 0.63 + sc * (-yr * view.tilt - z * rise), yr]
      }
      const S: number[][] = new Array((N + 1) * (N + 1))
      for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) S[j * (N + 1) + i] = P(x0 + ((x1 - x0) * i) / N, y0 + ((y1 - y0) * j) / N, grid.z[j * (N + 1) + i])
      const lowIsPaper = !colors || colors[0].includes('paper')
      const A = lowIsPaper ? [58, 215, 154] : rgbOf(colors![0])
      const B = lowIsPaper ? [169, 139, 255] : rgbOf(colors![1])
      const Mid = lowIsPaper ? [92, 157, 255] : colors![2] ? (colors![2]!.includes('paper') ? [150, 150, 162] : rgbOf(colors![2]!)) : null
      const ramp = (t: number) => (Mid ? (t < 0.5 ? mix(A, Mid, t * 2) : mix(Mid, B, t * 2 - 1)) : mix(A, B, t))
      quads.sort((a, b) => S[Math.floor(b / N) * (N + 1) + (b % N)][2] - S[Math.floor(a / N) * (N + 1) + (a % N)][2])
      ctx.lineWidth = 1
      ctx.lineJoin = 'round'
      for (const q of quads) {
        const a = Math.floor(q / N) * (N + 1) + (q % N)
        const idx = [a, a + 1, a + N + 2, a + N + 1]
        const t = (grid.z[idx[0]] + grid.z[idx[1]] + grid.z[idx[2]] + grid.z[idx[3]]) / 4
        const [r, g, b] = ramp(t)
        const near = 0.5 + 0.5 * Math.min(1, Math.max(0, (1.3 - S[a][2]) / 2.6))
        ctx.beginPath()
        idx.forEach((v, k) => (k ? ctx.lineTo(S[v][0], S[v][1]) : ctx.moveTo(S[v][0], S[v][1])))
        ctx.closePath()
        ctx.fillStyle = `rgb(${11 + r * 0.11 * near},${11 + g * 0.11 * near},${15 + b * 0.12 * near})`
        ctx.fill()
        ctx.strokeStyle = `rgba(${r | 0},${g | 0},${b | 0},${0.62 * near})`
        ctx.stroke()
      }
      const zf = (x: number, y: number) => clamp(f(x, y)) + 0.015
      ctx.lineCap = 'round'
      for (const path of paths ?? []) {
        if (path.pts.length < 1) continue
        const [r, g, b] = rgbOf(path.color)
        ctx.shadowColor = `rgb(${r},${g},${b})`
        ctx.shadowBlur = 14
        ctx.strokeStyle = `rgb(${r},${g},${b})`
        ctx.lineWidth = 2.6
        ctx.beginPath()
        let last = [0, 0]
        path.pts.forEach((p, k) => {
          if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) return
          last = P(p[0], p[1], zf(p[0], p[1]))
          k ? ctx.lineTo(last[0], last[1]) : ctx.moveTo(last[0], last[1])
        })
        ctx.stroke()
        ctx.fillStyle = '#fff'
        ctx.beginPath()
        ctx.arc(last[0], last[1], 4.5, 0, 7)
        ctx.fill()
        ctx.shadowBlur = 0
      }
      for (const pt of points ?? []) {
        const [r, g, b] = rgbOf(pt.color)
        const q = P(pt.p[0], pt.p[1], zf(pt.p[0], pt.p[1]))
        ctx.shadowColor = `rgb(${r},${g},${b})`
        ctx.shadowBlur = 16
        ctx.fillStyle = `rgb(${r},${g},${b})`
        ctx.beginPath()
        ctx.arc(q[0], q[1], 6, 0, 7)
        ctx.fill()
        ctx.shadowBlur = 0
        ctx.strokeStyle = '#fff'
        ctx.lineWidth = 2
        ctx.stroke()
      }
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      io.disconnect()
      c.removeEventListener('pointerdown', down)
      c.removeEventListener('pointermove', move)
      c.removeEventListener('pointerup', up)
      c.removeEventListener('pointercancel', up)
    }
  }, [])
  return <canvas ref={ref} role="img" aria-label="Three-dimensional view of the surface. Drag to rotate." style={{ display: 'block', width: props.width, height: props.height, cursor: 'grab', touchAction: 'none' }} />
}
