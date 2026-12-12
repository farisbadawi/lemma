import { useSyncExternalStore } from 'react'

type Theme = 'light' | 'dark'
const subs = new Set<() => void>()
const mq = typeof matchMedia !== 'undefined' ? matchMedia('(prefers-color-scheme: dark)') : null

function current(): Theme {
  const t = document.documentElement.dataset.theme
  return t === 'dark' || t === 'light' ? t : mq?.matches ? 'dark' : 'light'
}
function apply(t: Theme) {
  document.documentElement.dataset.theme = t
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', t === 'dark' ? '#121417' : '#f5f3ed')
}
if (typeof document !== 'undefined') apply(current())

/**
 * Switch theme. With an origin point the new theme spreads as a circular wave from that point
 * (View Transitions API); without support or with reduced motion it switches instantly.
 */
export function setTheme(t: Theme, origin?: { x: number; y: number }) {
  const run = () => {
    localStorage.setItem('lemma:theme', JSON.stringify(t))
    apply(t)
    subs.forEach((f) => f())
  }
  const doc = document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void>; finished: Promise<void> } }
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
  if (!origin || !doc.startViewTransition || reduced) return run()
  const { x, y } = origin
  const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
  const root = document.documentElement
  root.classList.add('theme-vt')
  const vt = doc.startViewTransition(run)
  vt.ready.then(() => {
    root.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r * 0.55}px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
      { duration: 900, easing: 'cubic-bezier(0.65, 0, 0.35, 1)', pseudoElement: '::view-transition-new(root)' },
    )
  })
  vt.finished.finally(() => root.classList.remove('theme-vt'))
}
export const useTheme = () =>
  useSyncExternalStore(
    (f) => (subs.add(f), () => subs.delete(f)),
    current,
  )

/** Resolve a CSS custom property (e.g. '--ca') to [r, g, b] for canvas drawing. */
export function cssRGB(name: string): [number, number, number] {
  const el = document.createElement('i')
  el.style.color = `var(${name})`
  document.body.appendChild(el)
  const m = getComputedStyle(el).color.match(/[\d.]+/g)!.map(Number)
  el.remove()
  return [m[0], m[1], m[2]]
}
