// Motion primitives. Everything respects prefers-reduced-motion.
import { useEffect, useRef, useState } from 'react'

export const REDUCED = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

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
      const k = Math.min(1, (t - t0) / ms)
      setV(Math.round(from + (value - from) * easeOut(k)))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value, ms])
  return v
}
