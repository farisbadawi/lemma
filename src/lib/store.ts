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
  custom: string[] // goal lessons of a path you built yourself
  level: 0 | 1 | 2 // reading level for every lesson
  known: Record<string, boolean> // skipped because you already know it (never counted as completed)
  goal: number // checks per day
  prefs: { first: 'try' | 'read'; figures: 'dark' | 'light'; text: 0 | 1 | 2; calm: boolean }
  mastery: Record<string, Partial<Record<Task, number>>> // lessonId → mastery task → when it was passed
  exams: Record<string, { score: number; of: number; at: number }> // path id → best final test
  games: Record<string, { best: number; of: number; won: boolean; at: number }> // game id → best result
  set: boolean // the learner has chosen a path
}
export type Task = 'explain' | 'derive' | 'mistake' | 'code'

const KEY = 'lemma:progress:v1'
const empty: Progress = { reviews: {}, assisted: {}, notes: {}, snapshots: {}, path: 'start', passed: {}, done: {}, bookmarks: [], scroll: {}, days: {}, custom: [], level: 1, known: {}, goal: 5, prefs: { first: 'read', figures: 'dark', text: 1, calm: false }, mastery: {}, exams: {}, games: {}, set: false }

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

/** Fill in anything an older save does not have, and rename the three original paths. */
export function upgrade(old: Partial<Progress>): Progress {
  const path = ({ found: 'start', core: 'quick' } as Record<string, string>)[old.path ?? ''] ?? old.path ?? empty.path
  return { ...empty, ...old, path, prefs: { ...empty.prefs, ...old.prefs } }
}
function load(): Progress {
  try {
    return upgrade(JSON.parse(localStorage.getItem(KEY) || '{}'))
  } catch {
    return empty
  }
}

let state = typeof localStorage === 'undefined' ? empty : load()
const subs = new Set<() => void>()
const keep = () => {
  clearTimeout(resting)
  resting = 0
  try {
    localStorage.setItem(KEY, JSON.stringify(state))
  } catch {
    /* ignore */
  }
}
let resting = 0
if (typeof window !== 'undefined') window.addEventListener('pagehide', () => resting && keep())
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

/** Mastery is a high bar on purpose: every mastery task passed, and right again in three reviews spread over at least four days. */
export const MASTERY_REVIEWS = 3
export function masteryOf(p: Progress, id: string, tasks: Task[]) {
  const passed = tasks.filter((t) => p.mastery[id]?.[t])
  const reviews = Math.min(MASTERY_REVIEWS, p.reviews[id]?.level ?? 0)
  return { passed, reviews, mastered: !!p.done[id] && passed.length === tasks.length && reviews >= MASTERY_REVIEWS }
}

/** Every check rendered by a lesson registers here, so completion means "all checks correct". */
export const registry: Record<string, Set<string>> = {}
export function registerCheck(lesson: string, id: string) {
  ;(registry[lesson] ??= new Set()).add(id)
}

/** Derivations shown by a lesson, so the learner can be asked to rebuild one. */
export const derivations: Record<string, [string, unknown][][]> = {}
export function registerRows(lesson: string, rows: [string, unknown][]) {
  const all = (derivations[lesson] ??= [])
  if (!all.some((r) => r[0][0] === rows[0][0] && r.length === rows.length)) all.push(rows)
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
  /** Skip a lesson you already know. It leaves your path but is never counted as completed. */
  know(ids: string[], yes = true) {
    const known = { ...state.known }
    ids.forEach((id) => (yes ? (known[id] = true) : delete known[id]))
    set({ known })
  },
  prefer(p: Partial<Progress['prefs']>) {
    set({ prefs: { ...state.prefs, ...p } })
  },
  master(id: string, task: Task) {
    const m = state.mastery[id] ?? {}
    if (!m[task]) set({ mastery: { ...state.mastery, [id]: { ...m, [task]: Date.now() } } })
  },
  exam(path: string, score: number, of: number) {
    const best = state.exams[path]
    if (!best || score / of >= best.score / best.of) set({ exams: { ...state.exams, [path]: { score, of, at: Date.now() } } })
  },
  /** Keep the best result. The first win of the day counts towards the daily goal. */
  game(id: string, best: number, of: number, won: boolean) {
    const was = state.games[id]
    const k = dayKey()
    const fresh = won && !(was?.won && dayKey(new Date(was.at)) === k)
    set({
      games: { ...state.games, [id]: { best: Math.max(best, was?.best ?? 0), of, won: won || !!was?.won, at: won || !was ? Date.now() : was.at } },
      days: fresh ? { ...state.days, [k]: (state.days[k] ?? 0) + 1 } : state.days,
    })
  },
  toggleBookmark(id: string) {
    set({ bookmarks: state.bookmarks.includes(id) ? state.bookmarks.filter((b) => b !== id) : [...state.bookmarks, id] })
  },
  visit(id: string) {
    set({ last: id })
  },
  saveScroll(id: string, y: number) {
    state = { ...state, scroll: { ...state.scroll, [id]: y } }
    // Writing to disk on every frame makes scrolling stutter, so it happens a couple of times a second at most.
    resting ||= window.setTimeout(keep, 400)
  },
  scrollOf: (id: string) => state.scroll[id] ?? 0,
  resetLesson(id: string) {
    const passed = { ...state.passed }
    const done = { ...state.done }
    delete passed[id]
    delete done[id]
    const assisted = { ...state.assisted },
      reviews = { ...state.reviews },
      mastery = { ...state.mastery }
    delete assisted[id]
    delete reviews[id]
    delete mastery[id]
    set({ passed, done, assisted, reviews, mastery })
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
