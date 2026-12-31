// The road to mastery: one list of steps for every lesson, and the single best thing to do next.
import { byId } from '../content/curriculum'
import { MASTERY_REVIEWS, masteryOf, type Progress, type Task } from './store'

/** Lessons with a Python task. Kept here so that pages can count steps without loading the tasks; a test compares it with content/code.ts. */
export const CODED = new Set('vectors matrices derivatives bayes linear-regression gradient-descent logistic-regression entropy backprop attention kmeans pca conv lm qlearning diffusion'.split(' '))
/** Subjects about how things work rather than about maths. They have no derivation to rebuild; each lesson has a game to win instead. */
export const NO_PROOF = new Set(['ai', 'hw', 'sw'])
export const tasksFor = (id: string): Task[] => (NO_PROOF.has(byId[id]?.track) ? ['explain', 'mistake'] : CODED.has(id) ? ['explain', 'derive', 'mistake', 'code'] : ['explain', 'derive', 'mistake'])
export const TASKS: Record<Task, { name: string; line: string }> = {
  explain: { name: 'Explain it', line: 'Answer the opening question in your own words' },
  derive: { name: 'Rebuild the derivation', line: 'Put the argument back together, line by line' },
  mistake: { name: 'Find the mistake', line: 'One line of a worked argument is wrong' },
  code: { name: 'Write the code', line: 'Real Python, checked by tests' },
}
export const PASS_MARK = 10

/** How far a lesson is from mastered: its questions, its tasks and three spaced reviews, each worth one step. */
export function stepsOf(p: Progress, id: string) {
  const tasks = tasksFor(id)
  const { passed, reviews, mastered } = masteryOf(p, id, tasks)
  const of = 1 + tasks.length + MASTERY_REVIEWS
  return { learned: !!p.done[id], tasks, passed, reviews, mastered, of, n: Number(!!p.done[id]) + passed.length + reviews }
}

export type Next = { kind: 'review' | 'learn' | 'task' | 'test' | 'wait' | 'done'; title: string; why: string; go: string; to?: string; ids?: string[] }
/** Reviews first, because they are the only step that can be too late. Then finish what is open, then move on. */
export function nextStep(p: Progress, route: string[], due: string[], now = Date.now()): Next {
  const mine = route.filter((id) => !p.known[id])
  if (due.length) {
    const ids = due.slice(0, 5)
    return { kind: 'review', ids, title: due.length === 1 ? `Review ${byId[due[0]].title}` : `Review ${due.length} lessons`, why: 'One question for each lesson, from memory. Recalling something just as it starts to fade is what makes it stick.', go: ids.length === 1 ? 'Start the review' : `Review ${ids.length} now` }
  }
  const open = p.last && byId[p.last]?.ready && !p.done[p.last] && !p.known[p.last] && p.passed[p.last]?.length ? p.last : undefined
  if (open) return { kind: 'learn', title: `Finish ${byId[open].title}`, why: 'You have answered some of its questions already.', go: 'Continue the lesson', to: `/learn/${open}` }
  for (const id of mine) {
    if (!p.done[id]) continue
    const t = tasksFor(id).find((x) => !p.mastery[id]?.[x])
    if (t) return { kind: 'task', title: `${TASKS[t].name}: ${byId[id].title}`, why: `${TASKS[t].line}. You have finished this lesson, and this is its next step to mastery.`, go: 'Do this task', to: `/learn/${id}?do=${t}` }
  }
  const lesson = mine.find((id) => !p.done[id])
  if (lesson) return { kind: 'learn', title: byId[lesson].title, why: byId[lesson].summary, go: p.done[mine[0]] ? 'Start the next lesson' : 'Start the first lesson', to: `/learn/${lesson}` }
  if ((p.exams[p.path]?.score ?? 0) < PASS_MARK && mine.length) return { kind: 'test', title: 'Take the final test', why: `Twelve questions drawn from your whole path. You pass with ${PASS_MARK}.`, go: 'Go to the test', to: `/test/${p.path}` }
  const waiting = mine.filter((id) => !stepsOf(p, id).mastered).map((id) => p.reviews[id]?.due ?? now)
  if (waiting.length) return { kind: 'wait', title: 'Nothing left to do today', why: `Your next review is on ${new Date(Math.min(...waiting)).toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' })}. The gap is part of the method, so there is no need to go early.`, go: 'Look ahead on the map', to: '/map' }
  return { kind: 'done', title: 'You have mastered this path', why: 'Reviews still come back now and then, so it stays that way.', go: 'Choose another path', to: '/start' }
}
