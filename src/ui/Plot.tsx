import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode, type PointerEvent as RPE } from 'react'
import { cssRGB, useTheme } from '../lib/theme'
import { useGlide } from './motion'
import { Surface3D, type Overlay } from './Surface3D'

export type Dom = [number, number, number, number]
export type Scale = { x: (v: number) => number; y: (v: number) => number; ix: (p: number) => number; iy: (p: number) => number; w: number; h: number; dom: Dom; pad: typeof PAD }
const PAD = { l: 38, r: 12, t: 12, b: 28 }

/** "Nice" tick values: steps of 1, 2 or 5 × 10ⁿ. */
export function ticks(a: number, b: number, n = 6) {
  const raw = (b - a) / n
  const p = Math.pow(10, Math.floor(Math.log10(raw)))
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}
const tickLabel = (v: number) => (Math.abs(v) < 1e-9 ? '0' : Math.abs(v) >= 1000 ? v.toExponential(0) : String(+v.toPrecision(3))).replace('-', '−')

type HeatSpec = Overlay & { key: string; f: (x: number, y: number) => number; colors?: [string, string, string?]; alpha?: number }

type PlotProps = {
  dom: Dom
  aspect?: number // width / height; 'equal' units when omitted and `equal` set
  equal?: boolean
  maxH?: number
  xlabel?: string
  ylabel?: string
  axes?: boolean
  grid?: boolean
  heat?: HeatSpec
  onBackground?: (x: number, y: number, e: RPE<SVGSVGElement>) => void
  children: (s: Scale) => ReactNode
  label: string
}

/** Spare height beside a tall control panel. The plot grows into it, so the stage has no empty bands. */
function useSpare(wrap: { current: HTMLDivElement | null }) {
  const [extra, setExtra] = useState(0)
  useLayoutEffect(() => {
    const el = wrap.current!
    const stage = el.closest<HTMLElement>('.fig-stage')
    const side = stage?.parentElement?.querySelector<HTMLElement>(':scope > .fig-side')
    if (!stage || !side) return
    const measure = () => {
      const S = stage.getBoundingClientRect(), D = side.getBoundingClientRect()
      const last = side.lastElementChild?.getBoundingClientRect(), first = stage.firstElementChild?.getBoundingClientRect(), end = stage.lastElementChild?.getBoundingClientRect()
      if (!last || !first || !end) return
      const plots = [...stage.querySelectorAll<HTMLElement>('[data-grow]')]
      const own = end.bottom - first.top + 2 * parseFloat(getComputedStyle(stage).paddingTop) - plots.reduce((t, p) => t + +p.dataset.grow!, 0)
      const want = last.bottom - D.top + parseFloat(getComputedStyle(side).paddingBottom)
      const next = D.top > S.bottom - 8 ? 0 : Math.max(0, Math.floor((want - own) / Math.max(1, plots.length)))
      setExtra((old) => (Math.abs(next - old) > 24 || (next === 0 && old > 0) ? next : old)) // ignore small changes, so nothing jitters while dragging
    }
    const ro = new ResizeObserver(measure)
    ro.observe(stage)
    for (const c of side.children) ro.observe(c)
    return () => ro.disconnect()
  }, [wrap])
  return extra
}

export function Plot({ dom, aspect = 1.6, equal, maxH = 520, xlabel, ylabel, axes = true, grid = true, heat, onBackground, children, label }: PlotProps) {
  const wrap = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(640)
  useLayoutEffect(() => {
    const el = wrap.current!
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.floor(e.contentRect.width))))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const extra = useSpare(wrap)
  const [x0, x1, y0, y1] = dom
  const a = equal ? (x1 - x0) / (y1 - y0) : aspect
  let H = Math.round(W / a)
  let Wd = W
  const cap = maxH + extra
  if (H > cap) {
    H = cap
    if (equal) Wd = Math.round(H * a)
  } else if (!equal) H = Math.max(H, Math.min(H + extra, Math.round(W * 0.86)))
  useLayoutEffect(() => {
    // How much taller than its natural size this plot is now, so the next measurement can subtract it.
    const natural = Math.min(Math.round(W / a), maxH)
    wrap.current!.dataset.grow = String(Math.max(0, H - natural))
  })
  const pad = axes ? PAD : { l: 6, r: 6, t: 6, b: 6 }
  const w = Wd - pad.l - pad.r
  const h = H - pad.t - pad.b
  const s: Scale = {
    x: (v) => pad.l + ((v - x0) / (x1 - x0)) * w,
    y: (v) => pad.t + (1 - (v - y0) / (y1 - y0)) * h,
    ix: (p) => x0 + ((p - pad.l) / w) * (x1 - x0),
    iy: (p) => y0 + (1 - (p - pad.t) / h) * (y1 - y0),
    w,
    h,
    dom,
    pad,
  }
  const svg = useRef<SVGSVGElement>(null)
  const [three, setThree] = useState(false) // any scalar field can be flipped into a rotatable 3D surface
  const clip = 'c' + useId().replace(/:/g, '')
  const xt = ticks(x0, x1, Math.max(3, Math.round(w / 80)))
  const yt = ticks(y0, y1, Math.max(3, Math.round(h / 60)))
  return (
    <div ref={wrap} style={{ position: 'relative', width: '100%', display: 'flex', justifyContent: 'center' }}>
      <div style={{ position: 'relative', width: Wd, height: H }}>
        {heat && !three && <Heat spec={heat} s={s} W={Wd} H={H} />}
        {heat && three && <Surface3D f={heat.f} fkey={heat.key} dom={dom} colors={heat.colors} paths={heat.paths} points={heat.points} width={Wd} height={H} />}
        {heat && (
          <button className="plot-3d" aria-pressed={three} onClick={() => setThree(!three)} title={three ? 'Back to the flat map' : 'View as a 3D surface'}>
            {three ? '2D' : '3D'}
          </button>
        )}
        {heat && three && <span className="plot-3d-hint">Height and colour show the same value. Drag to turn it.</span>}
        <svg
          ref={svg}
          className="plot"
          width={Wd}
          height={H}
          viewBox={`0 0 ${Wd} ${H}`}
          role="img"
          aria-label={label}
          style={{ position: 'relative', display: three && heat ? 'none' : undefined }}
          onPointerDown={(e) => {
            if (!onBackground || e.target !== e.currentTarget && !(e.target as Element).classList.contains('bg')) return
            const r = svg.current!.getBoundingClientRect()
            onBackground(s.ix(e.clientX - r.left), s.iy(e.clientY - r.top), e)
          }}
        >
          <rect className="bg" x={pad.l} y={pad.t} width={w} height={h} fill={heat ? "transparent" : "var(--sheet)"} />
          {grid && (
            <g aria-hidden="true">
              {xt.map((t) => (
                <line key={'x' + t} className="gridline" x1={s.x(t)} x2={s.x(t)} y1={pad.t} y2={pad.t + h} />
              ))}
              {yt.map((t) => (
                <line key={'y' + t} className="gridline" y1={s.y(t)} y2={s.y(t)} x1={pad.l} x2={pad.l + w} />
              ))}
            </g>
          )}
          {axes && (
            <g aria-hidden="true">
              {y0 <= 0 && y1 >= 0 && <line className="axis" x1={pad.l} x2={pad.l + w} y1={s.y(0)} y2={s.y(0)} />}
              {x0 <= 0 && x1 >= 0 && <line className="axis" y1={pad.t} y2={pad.t + h} x1={s.x(0)} x2={s.x(0)} />}
              <rect x={pad.l} y={pad.t} width={w} height={h} fill="none" stroke="var(--rule)" />
              {xt.map((t) => (
                <text key={'xt' + t} x={s.x(t)} y={pad.t + h + 17} textAnchor="middle">
                  {tickLabel(t)}
                </text>
              ))}
              {yt.map((t) => (
                <text key={'yt' + t} x={pad.l - 7} y={s.y(t) + 3.5} textAnchor="end">
                  {tickLabel(t)}
                </text>
              ))}
              {xlabel && (
                <text className="axislabel" x={pad.l + w - 4} y={pad.t + h - 7} textAnchor="end">
                  {xlabel}
                </text>
              )}
              {ylabel && (
                <text className="axislabel" x={pad.l + 7} y={pad.t + 16}>
                  {ylabel}
                </text>
              )}
            </g>
          )}
          <defs>
            <clipPath id={clip}>
              <rect x={pad.l} y={pad.t} width={w} height={h} />
            </clipPath>
          </defs>
          <g clipPath={`url(#${clip})`}>{children(s)}</g>
        </svg>
      </div>
    </div>
  )
}

/** Low-resolution scalar field drawn on a canvas under the SVG (smoothly upscaled). */
function Heat({ spec, s, W, H }: { spec: HeatSpec; s: Scale; W: number; H: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const theme = useTheme()
  const RES = 4
  const cw = Math.ceil(s.w / RES)
  const ch = Math.ceil(s.h / RES)
  useEffect(() => {
    const c = ref.current!
    const ctx = c.getContext('2d')!
    const img = ctx.createImageData(cw, ch)
    const [ca, cb, cm] = spec.colors ?? ['--cb', '--ca']
    const A = cssRGB(ca)
    const B = cssRGB(cb)
    const Mid = cm ? cssRGB(cm) : null
    const bg = cssRGB('--paper')
    const alpha = spec.alpha ?? 0.35
    for (let j = 0; j < ch; j++)
      for (let i = 0; i < cw; i++) {
        const x = s.ix(s.pad.l + (i + 0.5) * RES)
        const y = s.iy(s.pad.t + (j + 0.5) * RES)
        const t = Math.max(0, Math.min(1, spec.f(x, y)))
        let col: number[]
        if (Mid) col = t < 0.5 ? mix(A, Mid, t * 2) : mix(Mid, B, (t - 0.5) * 2)
        else col = mix(A, B, t)
        const k = (j * cw + i) * 4
        img.data[k] = bg[0] + (col[0] - bg[0]) * alpha
        img.data[k + 1] = bg[1] + (col[1] - bg[1]) * alpha
        img.data[k + 2] = bg[2] + (col[2] - bg[2]) * alpha
        img.data[k + 3] = 255
      }
    ctx.putImageData(img, 0, 0)
  }, [spec.key, cw, ch, theme, W, H]) // eslint-disable-line react-hooks/exhaustive-deps
  return <canvas ref={ref} width={cw} height={ch} aria-hidden="true" style={{ position: 'absolute', left: s.pad.l, top: s.pad.t, width: s.w, height: s.h, imageRendering: 'auto' }} />
}
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * t)

/* ---------- Draggable handle (pointer + keyboard) ---------- */
type HandleProps = { s: Scale; x: number; y: number; onMove: (x: number, y: number) => void; color?: string; r?: number; label: string; onEnd?: () => void; shape?: 'circle' | 'square' | 'diamond' }
export function Handle({ s, x, y, onMove, color = 'var(--ca)', r = 7, label, onEnd, shape = 'circle' }: HandleProps) {
  const drag = useRef(false)
  const [active, setActive] = useState(false)
  const toData = (e: RPE<SVGGElement>) => {
    const svg = (e.currentTarget as SVGGElement).ownerSVGElement!
    const rc = svg.getBoundingClientRect()
    const [x0, x1, y0, y1] = s.dom
    const ex = (x1 - x0) * 0.015
    const ey = (y1 - y0) * 0.015
    return [Math.max(x0 + ex, Math.min(x1 - ex, s.ix(e.clientX - rc.left))), Math.max(y0 + ey, Math.min(y1 - ey, s.iy(e.clientY - rc.top)))]
  }
  const stepX = (s.dom[1] - s.dom[0]) / 100
  const stepY = (s.dom[3] - s.dom[2]) / 100
  // Glide in pixel space when the position jumps (presets, steps); follow exactly while dragging.
  const [px, py] = useGlide([s.x(x), s.y(y)], 22)
  return (
    <g
      className={'handle' + (active ? ' dragging' : '')}
      tabIndex={0}
      role="slider"
      aria-label={label}
      aria-valuetext={`${label}: x ${x.toFixed(2)}, y ${y.toFixed(2)}`}
      style={{ color }}
      onPointerDown={(e) => {
        e.stopPropagation()
        drag.current = true
        setActive(true)
        ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        if (!drag.current) return
        const [a, b] = toData(e)
        onMove(a, b)
      }}
      onPointerUp={() => {
        drag.current = false
        setActive(false)
        onEnd?.()
      }}
      onKeyDown={(e) => {
        const k = e.shiftKey ? 10 : 1
        const d: Record<string, [number, number]> = { ArrowLeft: [-stepX, 0], ArrowRight: [stepX, 0], ArrowUp: [0, stepY], ArrowDown: [0, -stepY] }
        if (d[e.key]) {
          e.preventDefault()
          onMove(x + d[e.key][0] * k, y + d[e.key][1] * k)
        }
      }}
    >
      <circle className="ring" cx={px} cy={py} r={r + 6} />
      {shape === 'circle' && <circle className="core" cx={px} cy={py} r={r} fill={color} stroke="var(--sheet)" strokeWidth={2} />}
      {shape === 'square' && <rect className="core" x={px - r} y={py - r} width={2 * r} height={2 * r} rx={2} fill={color} stroke="var(--sheet)" strokeWidth={2} />}
      {shape === 'diamond' && <path className="core" d={`M${px} ${py - r - 2}L${px + r + 2} ${py}L${px} ${py + r + 2}L${px - r - 2} ${py}Z`} fill={color} stroke="var(--sheet)" strokeWidth={2} />}
    </g>
  )
}

/** Arrow from (x0,y0) to (x1,y1) in data coordinates. */
export function Arrow({ s, from, to, color = 'var(--ink)', width = 2.2, dash, head = 9 }: { s: Scale; from: number[]; to: number[]; color?: string; width?: number; dash?: string; head?: number }) {
  const [ax, ay, bx, by] = useGlide([s.x(from[0]), s.y(from[1]), s.x(to[0]), s.y(to[1])], 22)
  const len = Math.hypot(bx - ax, by - ay)
  if (len < 0.5) return null
  const ux = (bx - ax) / len
  const uy = (by - ay) / len
  const hl = Math.min(head, len * 0.6)
  const ex = bx - ux * hl * 0.8
  const ey = by - uy * hl * 0.8
  return (
    <g>
      <line x1={ax} y1={ay} x2={ex} y2={ey} stroke={color} strokeWidth={width} strokeLinecap="round" strokeDasharray={dash} />
      <path d={`M${bx} ${by} L${bx - ux * hl - uy * hl * 0.45} ${by - uy * hl + ux * hl * 0.45} L${bx - ux * hl + uy * hl * 0.45} ${by - uy * hl - ux * hl * 0.45} Z`} fill={color} />
    </g>
  )
}

/** Polyline path in data coordinates, skipping non-finite points. */
export function pathOf(s: Scale, pts: number[][]) {
  let d = ''
  let pen = false
  for (const [x, y] of pts) {
    if (!isFinite(x) || !isFinite(y) || Math.abs(y) > 1e6) {
      pen = false
      continue
    }
    d += `${pen ? 'L' : 'M'}${s.x(x).toFixed(1)} ${s.y(y).toFixed(1)}`
    pen = true
  }
  return d
}

/** Sample a function into a path, clipping y to a slightly enlarged domain so the curve leaves the frame cleanly. */
export function fnPath(s: Scale, f: (x: number) => number, n = 240) {
  const [x0, x1, y0, y1] = s.dom
  const m = (y1 - y0) * 0.5
  const pts: number[][] = []
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n
    const y = f(x)
    pts.push([x, y < y0 - m || y > y1 + m ? NaN : y])
  }
  return pathOf(s, pts)
}
