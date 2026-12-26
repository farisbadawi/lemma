// The plain-words opening of every lesson (src/content/plain.json): the idea, a small example, the main equation read aloud, and every symbol explained.
export type Plain = {
  say: string[]
  eg: string
  eq: [tex: string, aloud: string]
  key: [tex: string, aloud: string, means: string][]
  words: [word: string, means: string][]
}
export const PLAIN: Record<string, Plain | undefined> = {}
let loading: Promise<void> | null = null
export const loadPlain = () =>
  (loading ??= import('./plain.json').then(
    (m) => void Object.assign(PLAIN, m.default),
    (e) => ((loading = null), Promise.reject(e)),
  ))
