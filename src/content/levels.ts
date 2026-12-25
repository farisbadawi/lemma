// Reading levels. The same lesson, at three depths. Nothing is removed for good: folded parts open with one click.
export type Level = 0 | 1 | 2
export const LEVELS: { id: Level; name: string; line: string; detail: string }[] = [
  { id: 0, name: 'Intuition', line: 'See how it works', detail: 'Figures and plain words. Derivations stay folded and there is nothing to calculate.' },
  { id: 1, name: 'Working', line: 'Be able to use it', detail: 'Adds the formulas, a worked example, derivations and calculation questions.' },
  { id: 2, name: 'Rigorous', line: 'Be able to prove it', detail: 'Opens every optional proof and puts the mastery tasks in front of you.' },
]
