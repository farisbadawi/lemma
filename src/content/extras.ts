// Mastery material for each lesson (src/content/extras.json), loaded only when a lesson or test needs it.
export type Extra = {
  idea: string
  answer: string
  points: string[]
  mistake: { setup: string; lines: string[]; wrong: number; why: string; fix: string }
  sources: { title: string; by: string; year: string | number; url: string }[]
}
export const EXTRAS: Record<string, Extra | undefined> = {}
let loading: Promise<void> | null = null
export const loadExtras = () => 
  (loading ??= import('./extras.json').then(
    (m) => void Object.assign(EXTRAS, m.default),
    (e) => ((loading = null), Promise.reject(e)),
  ))
