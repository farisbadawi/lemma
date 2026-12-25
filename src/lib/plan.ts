// What to study next: your path, minus what you have finished or already know, plus reviews that are due.
import { useMemo } from 'react'
import { BOOK, nextAfter, pathById, routeFor } from '../content/paths'
import { useProgress } from './store'

export function usePlan() {
  const p = useProgress((x) => x)
  const route = useMemo(() => routeFor(p.path, p.custom), [p.path, p.custom])
  const finished = (id: string) => !!p.done[id] || !!p.known[id]
  const due = BOOK.filter((id) => (p.done[id] || p.reviews[id]) && (p.reviews[id]?.due ?? 0) <= Date.now()).sort((a, b) => (p.reviews[b]?.misses ?? 0) - (p.reviews[a]?.misses ?? 0))
  const title = p.path === 'custom' && p.custom.length ? 'Your own path' : (pathById[p.path] ?? pathById.start).title
  return { p, route, title, due, finished, next: nextAfter(undefined, route, finished), after: (id: string) => nextAfter(id, route, finished), left: route.filter((id) => !finished(id)) }
}
