// Local-first persistence. One small external store for learning progress, plus a hook for experiment settings.
import { useCallback, useEffect, useState, useSyncExternalStore } from 'react'

export type Review = { skills?: number; retry?: number; level: number; due: number; misses: number; seed: number }
export type Progress = {
  reviews: Record<string, Review>
  assisted: Record<string, boolean>
  notes: Record<string, string>
  snapshots: Record<string, string>
  path: string
  passed: Record<string, string[]> // lessonId → check ids answered correctly
  done: Record<string, number> // lessonId → completion timestamp
  bookmarks: string[]
  last?: string
  scroll: Record<string, number>
  days: Record<string, number> // local date → checks solved that day (drives the streak and daily ring)
}

const KEY = 'lemma:progress:v1'
const empty: Progress = { reviews: {}, assisted: {}, notes: {}, snapshots: {}, path: 'found', passed: {}, done: {}, bookmarks: [], scroll: {}, days: {} }

export const DAILY_GOAL = 5
export const dayKey = (d = new Date()) => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10)
/** Consecutive active days ending today (or yesterday, so a streak survives until midnight). */
export function streakOf(days: Record<string, number>) {
  const d = new Date()
  if (!days[dayKey(d)]) d.setDate(d.getDate() - 1)
  let n = 0
  while (days[dayKey(d)]) {
    n++
    d.setDate(d.getDate() - 1)
  }
  return n
}

function load(): Progress {
  try {
    return { ...empty, ...JSON.parse(localStorage.getItem(KEY) || '{}') }
  } catch {
    return empty
  }
}

let state = typeof localStorage === 'undefined' ? empty : load()
const subs = new Set<() => void>()
function set(next: Partial<Progress>) {
  state = { ...state, ...next }
  try {
    localStorage.setItem(KEY, JSON.stringify(state))
  } catch {
    /* storage full or disabled: progress stays in memory for this session */
  }
  subs.forEach((f) => f())
}

export function useProgress<T>(sel: (p: Progress) => T): T {
  return useSyncExternalStore(
    (f) => (subs.add(f), () => subs.delete(f)),
    () => sel(state),
  )
}

/** Every check rendered by a lesson registers here, so completion means "all checks correct". */
export const registry: Record<string, Set<string>> = {}
export function registerCheck(lesson: string, id: string) {
  ;(registry[lesson] ??= new Set()).add(id)
}

export const progress = {
  update: set,
  assist(id: string) {
    set({ assisted: { ...state.assisted, [id]: true } })
  },
  review(id: string, correct: boolean, seed: number, stage: number) {
    const prev = state.reviews[id]
    const skills = correct ? (prev?.skills ?? 0) | (1 << stage) : (prev?.skills ?? 0) & ~(1 << stage)
    const level = correct ? Math.min(5, (prev?.level ?? 0) + Number(!prev || prev.due <= Date.now())) : 0
    const due = correct && prev && prev.due > Date.now() ? prev.due : Date.now() + [0, 1, 3, 7, 14, 30][level] * 86400000
    const k = dayKey()
    const count = correct && (!prev || prev.due <= Date.now())
    set({
      reviews: { ...state.reviews, [id]: { skills, retry: correct ? undefined : stage, level, due, seed, misses: (prev?.misses ?? 0) + Number(!correct) } },
      days: count ? { ...state.days, [k]: (state.days[k] ?? 0) + 1 } : state.days,
    })
  },
  pass(lesson: string, id: string) {
    const prev = state.passed[lesson] ?? []
    const passed = prev.includes(id) ? prev : [...prev, id]
    const k = dayKey()
    const days = prev.includes(id) ? state.days : { ...state.days, [k]: (state.days[k] ?? 0) + 1 }
    const all = registry[lesson]
    const complete = all && [...all].every((c) => passed.includes(c))
    set({ days, passed: { ...state.passed, [lesson]: passed }, done: complete && !state.done[lesson] ? { ...state.done, [lesson]: Date.now() } : state.done })
  },
  /** Mark a lesson done without solving its checks (for topics the learner already knows). */
  complete(id: string) {
    if (!state.done[id]) set({ done: { ...state.done, [id]: Date.now() } })
  },
  toggleBookmark(id: string) {
    set({ bookmarks: state.bookmarks.includes(id) ? state.bookmarks.filter((b) => b !== id) : [...state.bookmarks, id] })
  },
  visit(id: string) {
    set({ last: id })
  },
  saveScroll(id: string, y: number) {
    state = { ...state, scroll: { ...state.scroll, [id]: y } }
    try {
      localStorage.setItem(KEY, JSON.stringify(state))
    } catch {
      /* ignore */
    }
  },
  scrollOf: (id: string) => state.scroll[id] ?? 0,
  resetLesson(id: string) {
    const passed = { ...state.passed }
    const done = { ...state.done }
    delete passed[id]
    delete done[id]
    const assisted = { ...state.assisted },
      reviews = { ...state.reviews }
    delete assisted[id]
    delete reviews[id]
    set({ passed, done, assisted, reviews })
  },
  resetAll: () => set({ ...empty }),
}

/** useState that survives reloads. Used for experiment settings in visualizers. */
export function usePersistent<T>(key: string, initial: T): [T, (v: T | ((p: T) => T)) => void, () => void] {
  const k = 'lemma:x:' + key
  const [v, setV] = useState<T>(() => {
    try {
      const s = localStorage.getItem(k)
      return s ? { ...(initial as object), ...JSON.parse(s) } : initial
    } catch {
      return initial
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem(k, JSON.stringify(v))
    } catch {
      /* ignore */
    }
  }, [k, v])
  const reset = useCallback(() => setV(initial), []) // eslint-disable-line react-hooks/exhaustive-deps
  return [v, setV, reset]
}
