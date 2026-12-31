// What the computer and AI literacy figures compute. Pure functions, tested in computer.test.ts.
import { mulberry32 } from './prob'

/* ---------- Bits and gates ---------- */
export const bitsOf = (n: number, w = 8) => Array.from({ length: w }, (_, i) => (n >> (w - 1 - i)) & 1)
export const fromBits = (b: number[]) => b.reduce((s, x) => s * 2 + x, 0)
export type Gate = 'AND' | 'OR' | 'XOR' | 'NAND' | 'NOR'
export const GATES: Record<Gate, (a: number, b: number) => number> = {
  AND: (a, b) => a & b,
  OR: (a, b) => a | b,
  XOR: (a, b) => a ^ b,
  NAND: (a, b) => 1 - (a & b),
  NOR: (a, b) => 1 - (a | b),
}
/** The quiz “Three gates”: inputs A and B both reach gates 0 and 1, whose outputs meet in gate 2. */
export const TABLES: [string, number[]][] = [['Both on', [0, 0, 0, 1]], ['Neither on', [1, 0, 0, 0]], ['At least one on', [0, 1, 1, 1]], ['Exactly one on', [0, 1, 1, 0]], ['Both the same', [1, 0, 0, 1]]]
export const PAIRS = [[0, 0], [0, 1], [1, 0], [1, 1]]
export const KIT: Gate[] = ['AND', 'OR', 'NAND', 'NOR']
export const FRESH: Gate[] = ['OR', 'NAND', 'OR'] // always on, so no table is solved before you start
export const circuit = (g: Gate[]) => PAIRS.map(([a, b]) => GATES[g[2]](GATES[g[0]](a, b), GATES[g[1]](a, b)))
/** Add two binary numbers the way a chip does: one column at a time from the right, passing a carry along. */
export function addBits(a: number[], b: number[]) {
  const sum = a.map(() => 0)
  const carry = a.map(() => 0) // the carry coming out of each column
  let c = 0
  for (let i = a.length - 1; i >= 0; i--) {
    const half = a[i] ^ b[i]
    sum[i] = half ^ c
    c = (a[i] & b[i]) | (half & c)
    carry[i] = c
  }
  return { sum, carry, out: c }
}

/* ---------- A processor with three registers ---------- */
export type Ins = { op: 'LOAD' | 'ADD' | 'DEC' | 'JNZ' | 'STORE' | 'STOP'; r?: number; x?: number }
export type Cpu = { pc: number; stage: number; regs: number[]; mem: number[]; ticks: number; ran: number; done: boolean }
export const STAGES = ['Fetch', 'Decode', 'Execute', 'Write back']
export const boot = (mem: number[]): Cpu => ({ pc: 0, stage: 0, regs: [0, 0, 0], mem: [...mem], ticks: 0, ran: 0, done: false })
/** One clock tick. The result lands on the last stage, when it is written back. */
export function tick(s: Cpu, prog: Ins[]): Cpu {
  if (s.done) return s
  if (s.stage < 3) return { ...s, stage: s.stage + 1, ticks: s.ticks + 1 }
  const { op, r = 0, x = 0 } = prog[s.pc]
  const regs = [...s.regs]
  const mem = [...s.mem]
  let pc = s.pc + 1
  if (op === 'LOAD') regs[r] = mem[x]
  if (op === 'ADD') regs[r] += regs[x]
  if (op === 'DEC') regs[r] -= 1
  if (op === 'STORE') mem[x] = regs[r]
  if (op === 'JNZ' && regs[r] !== 0) pc = x
  const done = op === 'STOP'
  return { pc: done ? s.pc : pc, stage: 0, regs, mem, ticks: s.ticks + 1, ran: s.ran + 1, done }
}
export const PROGRAMS: Record<'add' | 'mul', Ins[]> = {
  add: [{ op: 'LOAD', r: 0, x: 0 }, { op: 'LOAD', r: 1, x: 1 }, { op: 'ADD', r: 0, x: 1 }, { op: 'STORE', r: 0, x: 2 }, { op: 'STOP' }],
  mul: [{ op: 'LOAD', r: 0, x: 0 }, { op: 'LOAD', r: 1, x: 1 }, { op: 'LOAD', r: 2, x: 2 }, { op: 'ADD', r: 2, x: 0 }, { op: 'DEC', r: 1 }, { op: 'JNZ', r: 1, x: 3 }, { op: 'STORE', r: 2, x: 2 }, { op: 'STOP' }],
}

/* ---------- Memory ---------- */
export const NS = { hit: 5, miss: 100 }
/** Visit every cell of an n by n table stored row by row. The cache keeps the most recently used lines of n values. */
export function walk(n: number, lines: number, by: 'row' | 'col') {
  const kept: number[] = []
  return Array.from({ length: n * n }, (_, k) => {
    const at = by === 'row' ? k : (k % n) * n + Math.floor(k / n)
    const line = Math.floor(at / n)
    const i = kept.indexOf(line)
    if (i >= 0) kept.splice(i, 1)
    kept.push(line)
    if (kept.length > lines) kept.shift()
    return { at, hit: i >= 0 }
  })
}
export const walkTime = (w: { hit: boolean }[]) => w.reduce((s, x) => s + (x.hit ? NS.hit : NS.miss), 0)

/* ---------- Many workers ---------- */
/** Time for a job when a share of it must be done in order by one worker and the rest is split between all of them. */
export const jobTime = (work: number, serial: number, workers: number, speed: number) => (serial * work) / speed + ((1 - serial) * work) / (workers * speed)
export const CHIPS = { cpu: { workers: 8, speed: 4 }, gpu: { workers: 512, speed: 1 } }

/* ---------- Model size, speed and training ---------- */
/** Billions of parameters and bits per parameter in, gigabytes out. */
export const modelGB = (billions: number, bits: number) => (billions * bits) / 8
/** Writing one token reads every parameter once, so memory speed sets a ceiling. */
export const maxTokens = (gb: number, gbPerSec: number) => gbPerSec / gb
export const trainOps = (params: number, tokens: number) => 6 * params * tokens
export const DAY = 86400
export function trainRun(params: number, tokens: number, chips: number, perChip = 1e15, used = 0.4, watts = 700) {
  const days = trainOps(params, tokens) / (chips * perChip * used) / DAY
  return { ops: trainOps(params, tokens), days, mwh: (chips * watts * days * 24) / 1e6 }
}

/* ---------- A compiler and the machine that runs its output ---------- */
export type Code = { op: 'PUSH' | '+' | '-' | '*' | '/'; n?: number }
export function compile(src: string): Code[] {
  const toks = src.replace(/[×]/g, '*').replace(/[÷]/g, '/').replace(/[−]/g, '-').match(/\d+(\.\d+)?|[-+*/()]|\S/g) ?? []
  let i = 0
  const out: Code[] = []
  const atom = () => {
    const t = toks[i++]
    if (t === '(') {
      sum()
      if (toks[i++] !== ')') throw Error('A bracket is not closed')
    } else if (t !== undefined && /^\d/.test(t)) out.push({ op: 'PUSH', n: Number(t) })
    else throw Error(t === undefined ? 'The line stops too early' : `Did not expect “${t}” here`)
  }
  const chain = (ops: string, next: () => void) => () => {
    next()
    while (toks[i] && ops.includes(toks[i])) {
      const op = toks[i++] as Code['op']
      next()
      out.push({ op })
    }
  }
  const product = chain('*/', atom)
  const sum: () => void = chain('+-', product)
  sum()
  if (i < toks.length) throw Error(`Did not expect “${toks[i]}” here`)
  return out
}
/** The stack after each instruction. */
export function runCode(code: Code[]): number[][] {
  const st: number[] = []
  return code.map(({ op, n }) => {
    if (op === 'PUSH') st.push(n!)
    else {
      const b = st.pop()!
      const a = st.pop()!
      st.push(op === '+' ? a + b : op === '-' ? a - b : op === '*' ? a * b : a / b)
    }
    return [...st]
  })
}

/* ---------- Sharing one processor ---------- */
export type Turn = { who: number; from: number; to: number } // who is −1 while switching
export function schedule(work: number[], slice: number, cost = 1): Turn[] {
  const left = [...work]
  const queue = work.map((_, i) => i)
  const out: Turn[] = []
  let t = 0
  let last = -1
  while (queue.length) {
    const who = queue.shift()!
    if (last >= 0 && last !== who) (out.push({ who: -1, from: t, to: t + cost }), (t += cost))
    const run = Math.min(slice, left[who])
    out.push({ who, from: t, to: t + run })
    t += run
    left[who] -= run
    last = who
    if (left[who] > 0) queue.push(who)
  }
  return out
}

/* ---------- Searching ---------- */
/** Every look a halving search takes to find position `goal` in a sorted list of n. */
export function halving(n: number, goal: number) {
  let [lo, hi] = [0, n - 1]
  const looks: { lo: number; hi: number; mid: number }[] = []
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2)
    looks.push({ lo, hi, mid })
    if (mid === goal) break
    if (mid < goal) lo = mid + 1
    else hi = mid - 1
  }
  return looks
}
export const worstHalving = (n: number) => Math.floor(Math.log2(n)) + 1

/* ---------- Network ---------- */
export const KM_PER_MS = 200 // light in glass fibre
export const roundTrip = (km: number) => (2 * km) / KM_PER_MS

/* ---------- Learning a rule from examples ---------- */
export type Mail = { links: number; caps: number; spam: boolean }
export const MAIL: Mail[] = (() => {
  const r = mulberry32(11)
  return Array.from({ length: 44 }, (_, i) => {
    const spam = i % 2 === 0
    const s = 1.5 + r() * 7
    const c = spam ? 10.6 - s + r() * 3.4 : 8.6 - s - r() * 5
    return { links: s, caps: Math.max(0.3, Math.min(9.7, c)), spam }
  })
})()
/** Logistic regression by plain gradient descent, starting from a flat rule. */
export function learnRule(steps: number, lr = 0.12) {
  let [a, b, c] = [0.9, -0.5, 0]
  for (let k = 0; k < steps; k++) {
    let [da, db, dc] = [0, 0, 0]
    for (const m of MAIL) {
      const e = 1 / (1 + Math.exp(-(a * (m.links - 5) + b * (m.caps - 5) + c))) - Number(m.spam)
      da += e * (m.links - 5)
      db += e * (m.caps - 5)
      dc += e
    }
    a -= (lr * da) / MAIL.length
    b -= (lr * db) / MAIL.length
    c -= (lr * dc) / MAIL.length
  }
  return { a, b, c }
}
export const says = (w: { a: number; b: number; c: number }, m: { links: number; caps: number }) => w.a * (m.links - 5) + w.b * (m.caps - 5) + w.c > 0
export const slips = (f: (m: Mail) => boolean) => MAIL.filter((m) => f(m) !== m.spam).length

/* ---------- Tokens: byte pair encoding ---------- */
export const CORPUS =
  'the cat sat on the mat and the other cat sat on the hat. the model reads the text and the model writes the next token. learning means the model is changing. training the model is teaching the model to guess the next word. the reader is reading and the writer is writing. there is nothing in there that the model has seen in the world, only the words that others have written. computers count, compare and copy. thinking about something is not the same thing as saying something. unhappy and unusual words are broken into parts, and parts are joined into words.'
const pieces = (text: string) => text.match(/ ?[^\s]+|\s/g) ?? []
const join = (word: string[], a: string, b: string) => {
  const out: string[] = []
  for (let i = 0; i < word.length; i++) word[i] === a && word[i + 1] === b ? (out.push(a + b), i++) : out.push(word[i])
  return out
}
/** Repeatedly glue together the pair of neighbours that appears most often. */
export function learnMerges(text: string, n: number): [string, string][] {
  let words = pieces(text).map((w) => [...w])
  const merges: [string, string][] = []
  while (merges.length < n) {
    const count = new Map<string, number>()
    for (const w of words) for (let i = 0; i + 1 < w.length; i++) count.set(w[i] + '\u0000' + w[i + 1], (count.get(w[i] + '\u0000' + w[i + 1]) ?? 0) + 1)
    let best = ''
    let most = 1
    for (const [k, v] of count) if (v > most) [best, most] = [k, v]
    if (!best) break
    const [a, b] = best.split('\u0000')
    merges.push([a, b])
    words = words.map((w) => join(w, a, b))
  }
  return merges
}
export const tokenize = (text: string, merges: [string, string][]) => pieces(text).flatMap((w) => merges.reduce((p, [a, b]) => (p.length > 1 ? join(p, a, b) : p), [...w]))

/* ---------- Three stages of making a chatbot ---------- */
export const REPLIES = [
  { t: 'What is the capital of Spain? What is the capital of Italy?', note: 'carries on the quiz', web: 50, demo: 0 },
  { t: 'Paris.', note: 'right and curt', web: 20, demo: 30 },
  { t: 'The capital of France is Paris. It has been for most of the last thousand years.', note: 'right and helpful', web: 10, demo: 45 },
  { t: 'It is definitely Lyon, no question about it!', note: 'wrong but confident', web: 12, demo: 20 },
  { t: 'Look it up yourself.', note: 'rude', web: 8, demo: 5 },
]
const share = (w: number[]) => ((s) => w.map((x) => x / s))(w.reduce((a, b) => a + b, 0))
/** Stage 0 copies the web. Stage 1 leans on written examples. Stage 2 also multiplies by e^(strength × rating). */
export function replyOdds(stage: number, ratings: number[], strength: number) {
  const base = REPLIES.map((r) => (stage === 0 ? r.web : 0.1 * r.web + r.demo))
  return share(base.map((w, i) => (stage === 2 ? w * Math.exp(strength * ratings[i]) : w)))
}

/* ---------- Guess or admit it ---------- */
/** One hundred questions, with confidence spread evenly and honest: 70% sure means right 70% of the time. A wrong answer costs `fine`. */
export function exam(fine: number, seed = 3) {
  const r = mulberry32(seed)
  return Array.from({ length: 100 }, (_, i) => {
    const sure = (i + 0.5) / 100
    const right = r() < sure
    return { sure, right, said: sure - (1 - sure) * fine > 0 }
  })
}

/* ---------- What a prompt leaves open ---------- */
export const ASPECTS = [
  { k: 'Reader', options: ['a customer', 'your boss', 'a child', 'an engineer'], say: 'The reader is a customer who has never used the product.' },
  { k: 'Length', options: ['one line', 'a paragraph', 'a full page', 'five pages'], say: 'Keep it to one paragraph.' },
  { k: 'Shape', options: ['plain text', 'a list', 'a table'], say: 'Write plain text with no lists.' },
  { k: 'Tone', options: ['warm', 'formal'], say: 'Sound warm, like a helpful shop owner.' },
] as const
export const WANT = [0, 1, 0, 0]
export const allReplies = () => ASPECTS.reduce<number[][]>((acc, a) => acc.flatMap((x) => a.options.map((_, i) => [...x, i])), [[]])
export const fits = (reply: number[], told: boolean[]) => reply.every((v, i) => !told[i] || v === WANT[i])

/* ---------- Finding the right page ---------- */
export const DOCS = [
  { t: 'Borrowing', d: 'Members may borrow up to ten books for three weeks.' },
  { t: 'Late returns', d: 'A book returned late costs twenty cents for each day.' },
  { t: 'Opening hours', d: 'The library opens at nine and closes at eight. On Sunday it is closed.' },
  { t: 'Rooms', d: 'Study rooms are free. Reserve one online for up to two hours.' },
  { t: 'Joining', d: 'To join, bring proof of address. A card is free for residents.' },
  { t: 'Printing', d: 'Printing costs ten cents for each page. Pay with your card.' },
]
const STOP = new Set('a an the is it at and or to of for on in with i my do does can how what when much are be if your you up may one'.split(' '))
// A tiny hand-made table standing in for a learned embedding: words with the same meaning share an entry.
const MEANS: Record<string, string> = { loan: 'borrow', lend: 'borrow', borrowing: 'borrow', take: 'borrow', fine: 'cost', fee: 'cost', costs: 'cost', price: 'cost', pay: 'cost', overdue: 'late', novel: 'book', books: 'book', open: 'hour', opens: 'hour', opening: 'hour', hours: 'hour', weekend: 'sunday', closes: 'hour', closed: 'hour', shut: 'hour', sign: 'join', joining: 'join', member: 'join', members: 'join', membership: 'join', register: 'join', print: 'printing', copies: 'printing', booking: 'reserve', rooms: 'room', returned: 'return', returns: 'return', days: 'day', cents: 'cost' }
const words = (s: string, meaning: boolean) => (s.toLowerCase().match(/[a-z]+/g) ?? []).filter((w) => !STOP.has(w)).map((w) => (meaning ? (MEANS[w] ?? w) : w))
/** Cosine similarity between word counts, with common words counting for less. */
export function search(query: string, meaning: boolean) {
  const docs = DOCS.map((x) => words(x.t + ' ' + x.d, meaning))
  const idf = (w: string) => Math.log((1 + docs.length) / (1 + docs.filter((d) => d.includes(w)).length)) + 1
  const vec = (ws: string[]) => {
    const v = new Map<string, number>()
    ws.forEach((w) => v.set(w, (v.get(w) ?? 0) + idf(w)))
    return v
  }
  const len = (v: Map<string, number>) => Math.sqrt([...v.values()].reduce((s, x) => s + x * x, 0))
  const q = vec(words(query, meaning))
  return docs
    .map((d, i) => {
      const v = vec(d)
      const dot = [...q].reduce((s, [w, x]) => s + x * (v.get(w) ?? 0), 0)
      return { i, score: dot ? dot / (len(q) * len(v)) : 0 }
    })
    .sort((a, b) => b.score - a.score || a.i - b.i)
}

/* ---------- Long jobs ---------- */
export const chain = (p: number, steps: number, retry: boolean) => (retry ? 1 - (1 - p) ** 2 : p) ** steps
/** For each of 100 runs, the step it failed on, or 0 if it finished. */
export function agentRuns(p: number, steps: number, retry: boolean, seed = 5) {
  const r = mulberry32(seed)
  const q = retry ? 1 - (1 - p) ** 2 : p
  return Array.from({ length: 100 }, () => {
    for (let s = 1; s <= steps; s++) if (r() >= q) return s
    return 0
  })
}

/* ---------- Benchmarks ---------- */
export const margin = (p: number, n: number) => 1.96 * Math.sqrt((p * (1 - p)) / n)
export const takeTest = (p: number, n: number, r: () => number) => Array.from({ length: n }, () => Number(r() < p)).reduce((a, b) => a + b, 0) / n
/** How often the weaker model scores at least as well, over many repeats of the same test. */
export function upsets(good: number, weak: number, n: number, times = 400, seed = 9) {
  const r = mulberry32(seed)
  let k = 0
  for (let i = 0; i < times; i++) k += Number(takeTest(weak, n, r) >= takeTest(good, n, r))
  return k / times
}

/* ---------- From send to answer ---------- */
/** Milliseconds for each part of one chat reply. Reading is limited by arithmetic, writing by memory speed. */
export function reply({ km, prompt, answer, billions, chips }: { km: number; prompt: number; answer: number; billions: number; chips: number }) {
  const net = roundTrip(km)
  const read = ((2 * billions * 1e9 * prompt) / (chips * 1e15 * 0.4)) * 1000
  const each = (modelGB(billions, 8) / (chips * 3350)) * 1000
  return { net, read, each, write: each * answer, first: net + read + each, total: net + read + each * answer }
}
