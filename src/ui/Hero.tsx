// The landscape at the top of the home page: a loss surface in sunlight, with three optimizers rolling down it.
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { HERO_DOM as DOM, LOWEST, STEPS, hills, race } from '../content/landscapes'
import { useTheme } from '../lib/theme'
import type { OptKind } from '../math/optim'
import { Slider } from './controls'
import { REDUCED } from './motion'
import { LOOKS, along, between, createRelief, type Cam, type Relief } from './relief'

const RUN: { k: OptKind; name: string; c: string }[] = [
  { k: 'gd', name: 'Gradient descent', c: '#ff5a36' },
  { k: 'momentum', name: 'Momentum', c: '#ffb01f' },
  { k: 'adam', name: 'Adam', c: '#2f6bff' },
]
const TOUCH = typeof matchMedia !== 'undefined' && matchMedia('(hover: none)').matches
/** Steps shown each second. Slow enough to watch one ball overshoot and come back. */
const PACE = 7
export function Hero({ children }: { children: ReactNode }) {
  const host = useRef<HTMLDivElement>(null)
  const tag = useRef<HTMLSpanElement>(null)
  const relief = useRef<Relief | null>(null)
  const [flat, setFlat] = useState(false)
  const [rate, setRate] = useState(0.05)
  const [at, setAt] = useState([4.55, 0.62])
  const [step, setStep] = useState(0)
  const [touched, setTouched] = useState(false)
  const result = useMemo(() => race(at, rate, RUN.map((q) => q.k)), [at, rate])
  const theme = useTheme()
  // Everything the drawing loop reads, kept out of React so 60 frames a second cost no renders.
  const live = useRef({ result, t: 0, hold: 1.4, look: theme === 'dark' ? 1 : 0, want: theme === 'dark' ? 1 : 0, ring: undefined as number | undefined, px: 0, py: 0, mx: 0, my: 0, turn: 0, grab: null as null | { x: number; y: number; turn: number; moved: boolean } })
  live.current.want = theme === 'dark' ? 1 : 0

  useEffect(() => {
    const s = live.current
    const box = host.current!
    const canvas = document.createElement('canvas')
    box.prepend(canvas)
    const r = createRelief(canvas, { zs: 1, step: 0.1, meshN: [420, 310], fog: [8.4, 12.4], range: [0.2, 2.7] })
    if (!r) return setFlat(true)
    relief.current = r
    r.setField({ f: hills, dom: DOM, nx: 760, ny: 560 })
    r.setCords(s.result.runs.map((q, i) => ({ pts: q.path, color: RUN[i].c, radius: 0.015 })))
    let raf = 0
    let was = performance.now()
    const born = was
    let shown = -1
    let seen = true
    let dpr = Math.min(2, devicePixelRatio || 1)
    let slow = 0
    const io = new IntersectionObserver(([e]) => (seen = e.isIntersecting))
    io.observe(canvas)
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      const dt = Math.min(0.05, (now - was) / 1000)
      if (now - was > 30 && now - born > 2500) slow++
      else slow = Math.max(0, slow - 0.5)
      if (slow > 24 && dpr > 1) ((dpr = Math.max(1, dpr - 0.35)), (slow = 0)) // a weaker graphics chip gets fewer pixels, not fewer frames
      was = now
      if (!seen || document.hidden) return
      if (s.hold > 0) s.hold -= dt
      else s.t = Math.min(s.result.end, s.t + dt * PACE)
      if (REDUCED) s.t = s.result.end
      s.look += Math.sign(s.want - s.look) * Math.min(Math.abs(s.want - s.look), REDUCED ? 1 : dt / 1.5)
      s.mx += (s.px - s.mx) * Math.min(1, dt * 2.2)
      s.my += (s.py - s.my) * Math.min(1, dt * 2.2)
      const k = s.look * s.look * (3 - 2 * s.look)
      const look = between(LOOKS.light, LOOKS.dark, k)
      const rise = REDUCED ? 1 : Math.min(1, (now - born) / 2600)
      const up = 1 - (1 - rise) ** 3
      look.sun = [look.sun[0], look.sun[1], look.sun[2] * (0.22 + 0.78 * up)] // the page opens at sunrise
      look.power *= 0.72 + 0.28 * up
      const wide = canvas.clientWidth > 900
      const cam: Cam = wide
        ? { at: [1.7, 0.1, 0.7], yaw: s.turn + 0.16 + s.mx * 0.06, tilt: 0.8 - s.my * 0.03, dist: 8, fov: 0.62, shift: [0.12, -0.3] }
        : { at: [2.5, -0.1, 0.8], yaw: s.turn + s.mx * 0.05, tilt: 0.66, dist: 7.2, fov: 0.62, shift: [0, 0] }
      r.reveal(s.t)
      r.draw(cam, look, {
        dpr,
        ring: s.ring,
        balls: s.result.runs.flatMap((q, i) => (q.out && s.t >= q.path.length - 1 ? [] : [{ p: along(q.path, Math.min(s.t, q.path.length - 1)), color: RUN[i].c, r: 0.08 }])),
      })
      const n = Math.floor(s.t)
      if (n !== shown) setStep((shown = n))
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      io.disconnect()
      relief.current = null
      r.dispose()
      canvas.remove()
    }
  }, [])

  const first = useRef(true)
  useEffect(() => {
    if (first.current) return void (first.current = false)
    live.current.result = result
    relief.current?.setCords(result.runs.map((q, i) => ({ pts: q.path, color: RUN[i].c, radius: 0.015 })))
  }, [result])

  const drop = (p: number[]) => {
    Object.assign(live.current, { t: 0, hold: 0.5 })
    setAt(p)
    setTouched(true)
  }
  const spot = (e: React.PointerEvent) => {
    const b = host.current!.getBoundingClientRect()
    return { x: e.clientX - b.left, y: e.clientY - b.top, w: b.width, h: b.height }
  }
  const running = step < result.end
  const loss = result.runs.map((q) => {
    if (q.out && step >= q.path.length - 1) return Infinity
    const [x, y] = q.path[Math.min(step, q.path.length - 1)]
    return hills(x, y)
  })
  const verdict = () => {
    if (running) return touched ? `Step ${step}. Same start and same learning rate for all three.` : `Three training methods, one starting point. ${TOUCH ? 'Tap' : 'Click'} the land to choose another.`
    const left = RUN.filter((_, i) => result.runs[i].out).map((q) => q.name)
    if (left.length) return `${left.join(' and ')} overshot and left the map. Lower the learning rate.`
    const deep = RUN.filter((_, i) => loss[i] - LOWEST < 0.03).map((q) => q.name)
    if (deep.length === 3) return 'All three found the deepest valley. Try dropping them further left.'
    if (deep.length) return `${deep.join(' and ')} found the deepest valley. The rest stopped short of it.`
    return 'None of them found the deepest valley from there. Where you start matters.'
  }
  return (
    <section className="hero">
      <div
        ref={host}
        className={flat ? 'hero-land flat' : 'hero-land'}
        role="img"
        aria-label="A sunlit landscape with several valleys. Height is the loss. Three optimizers roll downhill from the point you choose."
        onPointerDown={(e) => {
          const q = spot(e)
          live.current.grab = { x: q.x, y: q.y, turn: live.current.turn, moved: false }
        }}
        onPointerMove={(e) => {
          const s = live.current
          const q = spot(e)
          s.px = (q.x / q.w) * 2 - 1
          s.py = (q.y / q.h) * 2 - 1
          if (s.grab && Math.hypot(q.x - s.grab.x, q.y - s.grab.y) > 7) s.grab.moved = true
          if (s.grab?.moved) s.turn = Math.max(-0.7, Math.min(0.7, s.grab.turn - ((q.x - s.grab.x) / q.w) * 1.6))
          const p = e.pointerType === 'mouse' && !s.grab?.moved ? relief.current?.pick(q.x, q.y) : null
          const near = p && p[1] < 4.2
          s.ring = near ? hills(p[0], p[1]) : undefined
          const t = tag.current!
          t.style.opacity = near ? '1' : '0'
          if (near) {
            t.style.translate = `${q.x + 16}px ${q.y - 34}px`
            t.textContent = `loss ${hills(p[0], p[1]).toFixed(2)}`
          }
        }}
        onPointerUp={(e) => {
          const s = live.current
          const q = spot(e)
          if (s.grab && !s.grab.moved) {
            const p = relief.current?.pick(q.x, q.y)
            if (p && p[1] < 6) drop(p)
          }
          s.grab = null
        }}
        onPointerLeave={() => {
          Object.assign(live.current, { ring: undefined, grab: null, px: 0, py: 0 })
          tag.current!.style.opacity = '0'
        }}
        onPointerCancel={() => (live.current.grab = null)}
      >
        <span ref={tag} className="hero-tag" />
      </div>
      <div className="hero-text">{children}</div>
      <div className="hero-bar">
        <ul>
          {RUN.map((q, i) => (
            <li key={q.k}>
              <i style={{ background: q.c }} />
              {q.name}
              <b>{Number.isFinite(loss[i]) ? `loss ${loss[i].toFixed(2)}` : 'left the map'}</b>
            </li>
          ))}
        </ul>
        <Slider
          label="Step size (learning rate)"
          tex={false}
          log
          min={0.005}
          max={1.5}
          digits={3}
          value={rate}
          onChange={(v) => {
            setRate(v)
            setTouched(true)
            Object.assign(live.current, { t: STEPS, hold: 0 }) // show the whole route at once, so it bends as the slider moves
          }}
        />
        <p role="status">{verdict()}</p>
        <button className="btn" onClick={() => drop([...at])}>Drop again</button>
      </div>
    </section>
  )
}
