// Learning paths. A path names the lessons you want to reach; every prerequisite is filled in automatically.
import { TOPICS, TRACKS, byId } from './curriculum'

export type Path = { id: string; title: string; goal: string; goals: string[]; exact?: boolean }

const inTracks = (...tracks: string[]) => TOPICS.filter((t) => tracks.includes(t.track)).map((t) => t.id)

export const PATHS: Path[] = [
  { id: 'zero', title: 'Complete AI literacy', goal: 'From a light switch to a chatbot. How computers work, how AI runs on them, what the jargon means and how to use it well.', goals: inTracks('hw', 'sw', 'ai') },
  { id: 'literacy', title: 'Understand and use AI', goal: 'What a chatbot is, why it makes things up, how to ask well, and what to check before you trust it. No maths needed.', goals: ['whatisai', 'tokens', 'chatbot', 'hallucination', 'prompting', 'rag', 'agents', 'evals', 'safety'] },
  { id: 'computer', title: 'How computers run AI', goal: 'Switches, processors, memory, GPUs and the software that ties them together.', goals: ['aistack', 'os', 'algorithms', 'internet', 'datacentre'] },
  { id: 'start', title: 'From zero to a neural network', goal: 'Start at arithmetic. Finish able to train a small network and explain every number in it.', goals: ['backprop'] },
  { id: 'quick', title: 'The short version', goal: 'Six lessons, straight to the point. Best if algebra and graphs already feel easy.', goals: ['vectors', 'derivatives', 'linear-regression', 'gradient-descent', 'logistic-regression', 'backprop'], exact: true },
  { id: 'lm', title: 'How language models work', goal: 'Follow a sentence through embeddings, attention and a transformer until it predicts the next word.', goals: ['lm'] },
  { id: 'vision', title: 'How computers see', goal: 'Build up from a single convolution to the deep residual networks used on images.', goals: ['resnet'] },
  { id: 'images', title: 'How image generators work', goal: 'Understand autoencoders, GANs and diffusion, and how noise is turned into a picture.', goals: ['gan', 'diffusion'] },
  { id: 'data', title: 'Practical data science', goal: 'Prepare messy data, choose a model, measure it honestly and notice when it stops working.', goals: ['data', 'boosting', 'metrics', 'testing', 'bootstrap', 'shift', 'fairness', 'explain'] },
  { id: 'course', title: 'A university machine learning course', goal: 'The classical syllabus: regression, trees, kernels, clustering, mixtures and generalization.', goals: ['normal-eq', 'logistic-regression', 'naive-bayes', 'knn', 'cv', 'l1l2', 'trees', 'ensembles', 'boosting', 'svm', 'kmeans', 'gmm', 'pca', 'metrics', 'backprop'] },
  { id: 'rl', title: 'Learning by trial and error', goal: 'Rewards, values and policies: how a program learns to act without being shown the answer.', goals: ['policy-grad'] },
  { id: 'maths', title: 'Just the maths', goal: 'Linear algebra, calculus, probability, optimization and information theory, in full.', goals: inTracks('found', 'linalg', 'calc', 'prob', 'opt', 'info') },
  { id: 'all', title: 'The whole book', goal: 'Every lesson, one subject at a time, with prerequisites first.', goals: TOPICS.map((t) => t.id) },
]
export const pathById = Object.fromEntries(PATHS.map((p) => [p.id, p])) as Record<string, Path>

/** The lessons a set of goals needs, prerequisites first, each lesson once. */
export function routeTo(goals: string[]): string[] {
  const out: string[] = []
  const seen = new Set<string>()
  const visit = (id: string) => {
    if (seen.has(id) || !byId[id]) return
    seen.add(id)
    byId[id].prereqs.forEach(visit)
    out.push(id)
  }
  goals.forEach(visit)
  return out
}
/** The whole book, subject by subject. Also decides what follows a lesson that is not on your path. */
export const BOOK = routeTo(TRACKS.flatMap((tr) => TOPICS.filter((t) => t.track === tr.id).map((t) => t.id)))

export function routeFor(path: string, custom: string[] = []): string[] {
  if (path === 'custom' && custom.length) return routeTo(custom)
  const p = pathById[path] ?? pathById.start
  return p.id === 'all' ? BOOK : p.exact ? p.goals : routeTo(p.goals)
}
export const minutesOf = (ids: string[]) => ids.reduce((s, id) => s + (byId[id].minutes ?? 25), 0)
export const hours = (ids: string[]) => {
  const h = minutesOf(ids) / 60
  return h < 10 ? `${(Math.round(h * 2) / 2).toString().replace('.5', '½').replace(/^0½/, '½')} hours` : `${Math.round(h)} hours`
}

/** Next lesson after `id`: the next unfinished one on your path, otherwise the next one in the book. */
export function nextAfter(id: string | undefined, route: string[], finished: (id: string) => boolean): string | undefined {
  const from = (list: string[]) => {
    const i = id ? list.indexOf(id) : -1
    return [...list.slice(i + 1), ...list.slice(0, Math.max(0, i))].find((x) => x !== id && !finished(x))
  }
  if (!id || route.includes(id)) return from(route) ?? from(BOOK)
  return from(BOOK)
}
