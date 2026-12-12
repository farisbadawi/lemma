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

export function setTheme(t: Theme) {
  localStorage.setItem('lemma:theme', JSON.stringify(t))
  apply(t)
  subs.forEach((f) => f())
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
