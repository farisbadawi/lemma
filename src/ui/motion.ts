// Motion primitives. Everything respects prefers-reduced-motion.
import { useEffect, useRef, useState } from 'react'

const system = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
/** True when the device asks for less motion, or the learner chose Calm in the settings. Importers see the current value. */
export let REDUCED = system
export const setCalm = (on: boolean) => void (REDUCED = system || on)

/** Smooth deceleration used for every glide in the app. */
export const easeOut = (k: number) => 1 - (1 - k) ** 3

/**
 * Glide between values when they JUMP (a preset, a step, a reset) and follow exactly when they
 * move a little (dragging, fine slider moves). `jump` is the per-component distance that counts as a jump.
 * Interpolation is computed during render, so dragging never lags a frame behind the pointer.
 */
export function useGlide(target: number[], jump: number, ms = 460): number[] {
  const [, force] = useState(0)
  const r = useRef({ from: target, to: target, t0: -1e9, shown: target })
  const s = r.current
  const valid = target.every(Number.isFinite)
  if (target.length !== s.to.length || !s.shown.every(Number.isFinite)) Object.assign(s, { from: target, to: target, t0: -1e9 })
  else if (valid && !REDUCED && target.some((v, i) => Math.abs(v - s.to[i]) > jump)) Object.assign(s, { from: s.shown, to: target, t0: performance.now() })
  else s.to = target
  const k = Math.min(1, (performance.now() - s.t0) / ms)
  s.shown = k >= 1 || !valid ? target : target.map((v, i) => s.from[i] + (v - s.from[i]) * easeOut(k))
  const animating = k < 1
  useEffect(() => {
    if (!animating) return
    const id = requestAnimationFrame(() => force((n) => n + 1))
    return () => cancelAnimationFrame(id)
  })
  return s.shown
}

/** Count up to a number once when it first appears (for headline stats). */
export function useCountUp(value: number, ms = 900) {
  const [v, setV] = useState(REDUCED ? value : 0)
  useEffect(() => {
    if (REDUCED) return setV(value)
    let raf = 0
    const t0 = performance.now()
    const from = 0
    const tick = (t: number) => {
      const k = Math.min(1, Math.max(0, t - t0) / ms)
      setV(Math.round(from + (value - from) * easeOut(k)))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value, ms])
  return v
}

/** Curves draw themselves when a figure first enters the viewport. */
export function drawIn(root: Element) {
  if (REDUCED) return
  const els = [...root.querySelectorAll<SVGGeometryElement>('.fig-stage svg path[fill="none"], .fig-stage svg polyline')].slice(0, 90)
  els.forEach((el, i) => {
    if (el.hasAttribute('pathLength')) return
    el.setAttribute('pathLength', '1')
    const a = el.animate([{ strokeDasharray: '1', strokeDashoffset: '1' }, { strokeDasharray: '1', strokeDashoffset: '0' }], { duration: 1200, delay: Math.min(i * 16, 420), easing: 'cubic-bezier(0.16, 1, 0.3, 1)', fill: 'backwards' })
    a.finished.catch(() => {}).finally(() => el.removeAttribute('pathLength'))
  })
}

const NUM = /-?\d+(?:\.\d+)?/g
/** Text whose numbers roll to their new values (structure must stay the same, e.g. "(1.00, 2.00)"). */
export function useRollingText(text: string, ms = 380): string {
  const [shown, setShown] = useState(text)
  const cur = useRef(text)
  useEffect(() => {
    const from = cur.current
    const a = from.match(NUM)
    const b = text.match(NUM)
    const same = a && b && a.length === b.length && from.replace(NUM, '#') === text.replace(NUM, '#')
    const set = (s: string) => ((cur.current = s), setShown(s))
    if (!same || REDUCED || document.documentElement.classList.contains('interacting')) return set(text)
    const A = a.map(Number)
    const B = b.map(Number)
    const dec = b.map((s) => (s.split('.')[1] ?? '').length)
    let raf = 0
    const t0 = performance.now()
    const tick = (t: number) => {
      const k = Math.min(1, Math.max(0, t - t0) / ms)
      let i = 0
      set(k >= 1 ? text : text.replace(NUM, () => (A[i] + (B[i] - A[i]) * easeOut(k)).toFixed(dec[i++])))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [text, ms])
  return shown
}

/* ---------- Reward feedback: chime, haptics, confetti ---------- */
let ac: AudioContext | null = null
export const soundOn = () => localStorage.getItem('lemma:sound') !== 'off'
/** A short, soft chime: two notes for a correct answer, a rising arpeggio for a finished goal. */
export function chime(kind: 'ok' | 'done') {
  navigator.vibrate?.(kind === 'ok' ? 12 : [14, 50, 22])
  if (!soundOn()) return
  try {
    ac ??= new AudioContext()
    const ctx = ac
    const notes = kind === 'ok' ? [659.25, 987.77] : [523.25, 659.25, 783.99, 1046.5]
    notes.forEach((f, i) => {
      const o = ctx.createOscillator()
      const g = ctx.createGain()
      const t = ctx.currentTime + i * 0.085
      o.type = 'sine'
      o.frequency.value = f
      g.gain.setValueAtTime(0, t)
      g.gain.linearRampToValueAtTime(0.09, t + 0.012)
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.34)
      o.connect(g).connect(ctx.destination)
      o.start(t)
      o.stop(t + 0.36)
    })
  } catch {
    /* audio unavailable: silent */
  }
}
export function celebrate() {
  if (REDUCED) return
  const c = document.createElement('canvas')
  Object.assign(c.style, { position: 'fixed', inset: '0', width: '100%', height: '100%', pointerEvents: 'none', zIndex: '200' })
  c.width = innerWidth
  c.height = innerHeight
  document.body.appendChild(c)
  const ctx = c.getContext('2d')!
  const cols = ['#ff6b4f', '#5c9dff', '#f3b94d', '#3ad79a', '#a98bff']
  const P = Array.from({ length: 120 }, () => ({ x: innerWidth / 2 + (Math.random() - 0.5) * 140, y: innerHeight * 0.74, vx: (Math.random() - 0.5) * 15, vy: -Math.random() * 18 - 6, r: Math.random() * 5 + 3, c: cols[Math.floor(Math.random() * 5)], a: Math.random() * 6, s: (Math.random() - 0.5) * 0.4 }))
  const t0 = performance.now()
  const tick = (t: number) => {
    const k = (t - t0) / 2000
    ctx.clearRect(0, 0, c.width, c.height)
    for (const p of P) {
      p.vy += 0.42
      p.vx *= 0.99
      p.x += p.vx
      p.y += p.vy
      p.a += p.s
      ctx.save()
      ctx.globalAlpha = Math.max(0, 1 - k * k)
      ctx.translate(p.x, p.y)
      ctx.rotate(p.a)
      ctx.fillStyle = p.c
      ctx.fillRect(-p.r, -p.r / 2.4, p.r * 2, p.r / 1.2)
      ctx.restore()
    }
    if (k < 1) requestAnimationFrame(tick)
    else c.remove()
  }
  requestAnimationFrame(tick)
}
