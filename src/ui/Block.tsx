// A free-standing block of land that you can turn, and that melts from one shape into the next.
import { useEffect, useRef, useState } from 'react'
import { useTheme } from '../lib/theme'
import { REDUCED } from './motion'
import { LOOKS, between, createRelief, type Dom, type Relief } from './relief'

const DOM: Dom = [-1, 1, -1, 1]
/** Heights run from 0 to 1. A new `key` means a new shape. */
export type Shape = { key: string; f: (x: number, y: number) => number; what: string; yaw?: number; tilt?: number }

export function Block({ shape, onPoint, onChoose }: { shape: Shape; onPoint?: (at: [number, number] | null) => void; onChoose?: (at: [number, number]) => void }) {
  const host = useRef<HTMLDivElement>(null)
  const [flat, setFlat] = useState(false)
  const theme = useTheme()
  const live = useRef({ shape, shown: '', look: theme === 'dark' ? 1 : 0, want: 0, yaw: shape.yaw ?? 0.62, tilt: shape.tilt ?? 0.62, grab: null as null | { x: number; y: number }, moved: 0, spin: 0, own: false, still: false, r: null as Relief | null })
  live.current.shape = shape
  live.current.want = theme === 'dark' ? 1 : 0
  useEffect(() => {
    const s = live.current
    const canvas = document.createElement('canvas')
    host.current!.prepend(canvas)
    const r = (s.r = createRelief(canvas, { zs: 0.62, step: 0.1, block: true, meshN: [223, 223], range: [0, 0.62] }))
    if (!r) return setFlat(true)
    s.shown = ''
    let [raf, was, morph, seen, calm] = [0, performance.now(), 1, false, 0]
    const io = new IntersectionObserver(([e]) => (seen = e.isIntersecting), { rootMargin: '200px' })
    io.observe(canvas)
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      const dt = Math.min(0.05, (now - was) / 1000)
      was = now
      if (!seen || document.hidden) return
      if (s.shown !== s.shape.key && (morph >= 1 || !s.shown)) {
        r.setField({ f: s.shape.f, dom: DOM, nx: 224, ny: 224 }, !!s.shown && !REDUCED)
        morph = s.shown && !REDUCED ? 0 : 1
        s.shown = s.shape.key
      }
      morph = Math.min(1, morph + dt / 0.95)
      r.setMorph(morph < 0.5 ? 4 * morph ** 3 : 1 - (-2 * morph + 2) ** 3 / 2)
      s.look += Math.sign(s.want - s.look) * Math.min(Math.abs(s.want - s.look), REDUCED ? 1 : dt / 1.5)
      if (!s.grab) ((s.yaw += s.spin), (s.spin *= 0.94))
      if (!s.own) {
        // Turn to the side this shape is best seen from, unless you have turned it yourself.
        const { yaw = 0.62, tilt = 0.6 } = s.shape
        s.yaw += (yaw - s.yaw) * Math.min(1, dt * 3)
        s.tilt += (tilt - s.tilt) * Math.min(1, dt * 3)
      }
      if (!s.still) calm += dt // hold still under the pointer, so that what you point at does not slide away
      const look = between(LOOKS.light, LOOKS.dark, s.look)
      look.sun = [look.sun[0], look.sun[1] - 0.5, look.sun[2] * (1 + 0.5 * s.look)] // light the near sides of the block too
      look.power *= 1 + 0.7 * s.look
      look.fillPower *= 1 + 0.9 * s.look
      r.draw({ at: [0, 0, 0.16], yaw: s.yaw + (REDUCED ? 0 : 0.14 * Math.sin(calm / 4.2)), tilt: s.tilt, dist: 5.7, fov: 0.56 }, look, { dark: 0.3 + 0.4 * s.look })
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      io.disconnect()
      r.dispose()
      s.r = null
      canvas.remove()
    }
  }, [])
  const at = (e: React.PointerEvent) => {
    const b = e.currentTarget.querySelector('canvas')?.getBoundingClientRect()
    return b && live.current.r ? live.current.r.pick(e.clientX - b.left, e.clientY - b.top) : null
  }
  return (
    <div
      ref={host}
      className={flat ? 'block flat' : 'block'}
      role="img"
      aria-label={shape.what}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        live.current.grab = { x: e.clientX, y: e.clientY }
        live.current.moved = 0
      }}
      onPointerMove={(e) => {
        const s = live.current
        if (!s.grab) return onPoint && ((s.still = true), onPoint(at(e)))
        s.moved += Math.abs(e.clientX - s.grab.x) + Math.abs(e.clientY - s.grab.y)
        if (s.moved < 5) return
        s.own = true
        s.spin = -(e.clientX - s.grab.x) * 0.007
        s.yaw += s.spin
        s.tilt = Math.max(0.25, Math.min(1.25, s.tilt + (e.clientY - s.grab.y) * 0.004))
        s.grab = { x: e.clientX, y: e.clientY }
      }}
      onPointerUp={(e) => {
        const spot = live.current.grab && live.current.moved < 5 && at(e)
        live.current.grab = null
        if (spot) onChoose?.(spot)
      }}
      onPointerCancel={() => (live.current.grab = null)}
      onPointerLeave={() => ((live.current.still = false), onPoint?.(null))}
    />
  )
}
