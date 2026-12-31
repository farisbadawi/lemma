// The functions behind the home page's landscapes. Every height is computed; none is a picture.
import { initOpt, numGrad, optStep, type OptKind } from '../math/optim'
import { dataset, forward, initNet, trainStep, type Net } from '../math/nn'
import { mulberry32 } from '../math/prob'

const bump = (x: number, y: number, cx: number, cy: number, r: number) => Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r)
const ramp = (a: number, b: number, v: number) => {
  const t = Math.max(0, Math.min(1, (v - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
/** A loss with several valleys, and hills behind it. */
export function hills(x: number, y: number) {
  const near = 1.75 + (0.03 * x * x) / (1 + 0.02 * x * x) + (0.1 * y * y) / (1 + 0.09 * y * y)
  const valleys = -1.55 * bump(x, y, 2.75, -0.55, 1.5) - 0.9 * bump(x, y, 0.75, 1.75, 0.8) - 0.75 * bump(x, y, -2.7, -1.2, 1.1)
  const rises = 0.6 * bump(x, y, 1.05, -1.25, 0.7) + 0.55 * bump(x, y, 3.9, 1.35, 0.9) + 0.35 * bump(x, y, -1.2, 0.5, 0.8)
  const far = ramp(1.7, 5.2, y) * (0.75 + 0.55 * Math.sin(1.05 * x + 0.5 * y + 0.6) + 0.38 * Math.sin(2.1 * x - 0.9 * y) + 0.22 * Math.sin(3.3 * x + 1.7 * y + 2))
  const sides = 0.5 * ramp(5, 8, Math.abs(x - 0.8)) * (1 + 0.6 * Math.sin(1.4 * y + x))
  return near + valleys + rises + far + sides
}

/** A real handwritten 3 from the MNIST test images: 28 rows of 28 brightness values, 0 to z. */
const THREE = '00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003lzzm40000000000000000000003tzzzz9000000000000000000000lxljyzp000000000000000000000jc00myq10000000000000000000000001rz80000000000000000000000008zz8000000000000000000000000bzt3000000000000000000000000pzp0000000000000000000000005wzr8200000000000000000000007zzzzm60000000000000000000005pwzzzq100000000000000000000006cszzs3000000000000000000000002tzz4000000000000000000000000szz400000000000000000000004iyzu3000000000000000000000aszzu500000000000000000000dwyzzn500000000000000000000dyzzzi1000000000000000000000nzzzi00000000000000000000000fzv5000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000'

const once = <T,>(make: () => T) => {
  let v: T | undefined
  return () => (v ??= make())
}
const trained = once(() => {
  const { X, Y } = dataset('circle', 80)
  let n: Net = initNet(5, 'tanh', 3)
  for (let i = 0; i < 1200; i++) n = trainStep(n, X, Y, 0.8)
  return n
})
/** Two measurements that rise together, counted into a 14 by 14 grid. */
export const counts = once(() => {
  const r = mulberry32(5)
  const bell = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r())
  const c = new Array(196).fill(0)
  for (let i = 0; i < 2000; i++) {
    const [a, b] = [bell(), bell()]
    const [x, y] = [a, 0.7 * a + Math.sqrt(1 - 0.49) * b].map((v) => Math.floor(((v + 3) / 6) * 14))
    if (x >= 0 && x < 14 && y >= 0 && y < 14) c[y * 14 + x]++
  }
  const top = Math.max(...c)
  return c.map((v) => v / top)
})
const MAZE = ['.........', '.###.###.', '.#.....#.', '.#.###.#.', '...#.#...', '.#.#...#.', '.#.###.#.', '.#.....#.', '...###..*']
/** The value of standing on each square: 1 at the exit, a tenth less for every step away from it. */
export const values = once(() => {
  let v = MAZE.flatMap((row) => [...row].map((c) => (c === '*' ? 1 : 0) as number))
  const wall = (i: number) => MAZE[Math.floor(i / 9)][i % 9] === '#'
  for (let k = 0; k < 60; k++)
    v = v.map((old, i) => {
      if (wall(i) || MAZE[Math.floor(i / 9)][i % 9] === '*') return old
      const near = [i % 9 > 0 ? i - 1 : -1, i % 9 < 8 ? i + 1 : -1, i - 9, i + 9].filter((j) => j >= 0 && j < 81 && !wall(j))
      return 0.9 * Math.max(...near.map((j) => v[j]))
    })
  return v
})
const moons = once(() => dataset('moons', 90))
const line = once(() => {
  const r = mulberry32(2)
  return Array.from({ length: 24 }, (_, i) => {
    const x = -1 + (2 * i) / 23
    return [x, 0.7 * x + 0.1 + (r() - 0.5) * 0.5]
  })
})
const arm = Array.from({ length: 110 }, (_, i) => {
  const a = 0.9 + (i / 109) * 3.6 * Math.PI
  return [0.066 * a * Math.cos(a), 0.066 * a * Math.sin(a)]
})
/** Read a square grid as flat-topped blocks, first row at the back. */
const blocks = (g: ArrayLike<number>, n: number, x: number, y: number) => g[Math.min(n - 1, Math.floor(((1 - y) / 2) * n)) * n + Math.min(n - 1, Math.floor(((x + 1) / 2) * n))]
const both = Array.from({ length: 256 }, (_, k) => (k % 16) & (15 - Math.floor(k / 16)))
const three = Float32Array.from(THREE, (c) => parseInt(c, 36) / 35)

/** One landscape for each path, over the square from -1 to 1, what it shows, and the side it is best seen from. */
export const SCAPES: Record<string, { f: (x: number, y: number) => number; what: string; yaw?: number; tilt?: number }> = {
  zero: { f: (x, y) => blocks(both, 16, x, y), what: 'Two numbers from 0 to 15 passed through AND gates, bit by bit. The height is the answer. The same pattern repeats inside itself.', yaw: 0.5, tilt: 0.84 },
  literacy: { f: (x, y) => (0.9 + 0.05 * x) ** (1 + 14.5 * (y + 1)), what: 'The chance that an AI agent finishes its job. Steps get more reliable from left to right, and jobs get longer from front to back.', yaw: 0.6 },
  computer: { f: (x, y) => ((s, n) => Math.log2(1 / (s + (1 - s) / n)) / 10)(((1 - x) / 2) ** 3, 2 ** (5 * (y + 1))), what: 'How much faster a job gets with more workers, from front to back. It only climbs on the right, where nearly all of the job can be shared out.', yaw: -0.5 },
  start: { f: (x, y) => forward(trained(), [x * 2.1, y * 2.1]).p, what: 'What a small trained network believes. High ground is where it says yes, the green lowland is where it says no.', tilt: 0.7 },
  quick: { f: (a, b) => line().reduce((s, [x, y]) => s + ((0.7 + 1.5 * a) * x + (0.1 + 1.1 * b) - y) ** 2, 0) / 24, what: 'The error of a straight line, for every slope and every height you could give it. The best line is at the bottom.' },
  lm: { f: (x, y) => 0.5 + 0.5 * Math.sin(((x + 1) * 20) / 10000 ** ((y + 1) * 0.26)), what: 'How a transformer marks word order. Each row is a wave, and the waves get longer from front to back.' },
  vision: { f: (x, y) => blocks(three, 28, x, y), what: 'A handwritten 3 as a computer receives it: 784 brightness values, drawn here as heights.', yaw: 0.16, tilt: 0.98 },
  images: { f: (x, y) => arm.reduce((s, [a, b]) => s + bump(x, y, a, b, 0.009), 0), what: 'A spiral of data, as a probability. A generator makes new points by landing on the high ground.', tilt: 0.8 },
  data: { f: (x, y) => blocks(counts(), 14, x, -y), what: 'Two thousand simulated measurements, counted into boxes. The ridge says the two values rise together.' },
  course: { f: (x, y) => moons().X.reduce((s, q, i) => s + (moons().Y[i] ? 1 : -1) * bump(x * 2.2, y * 2.2, q[0], q[1], 0.35), 0), what: 'A classifier separating two interleaved crescents. One group makes the hills, the other the valleys.' },
  rl: { f: (x, y) => blocks(values(), 9, x, y), what: 'How good it is to stand on each square of a maze. The exit is highest, and its value spreads back along the corridors.', yaw: 0.5, tilt: 0.86 },
  maths: { f: (x, y) => x * x - y * y, what: 'x² minus y². The centre is perfectly flat, yet it is neither a top nor a bottom.' },
  all: { f: (x, y) => hills(0.9 + 4 * x, 0.2 + 3.1 * y), what: 'The landscape from the top of this page: the loss that training tries to lower.' },
  custom: { f: (x, y) => 0.3 * x + 0.12 * y, what: 'A blank slope. You decide what goes on it.' },
}

/* ---------- The race on the home page ---------- */
const slope = (p: number[]) => numGrad((v) => hills(v[0], v[1]), p)
/** The bottom of the deepest valley. */
export const LOWEST = (() => {
  let p = [2.75, -0.55]
  for (let i = 0; i < 400; i++) p = p.map((v, k) => v - 0.1 * slope(p)[k])
  return hills(p[0], p[1])
})()
export const STEPS = 260
export const HERO_DOM = [-8.5, 10.5, -4.2, 9.8] as [number, number, number, number]

/** Every step each optimizer takes from `at`, and the step after which nothing visible happens. */
export function race(at: number[], lr: number, kinds: OptKind[]) {
  let end = 1
  const runs = kinds.map((k) => {
    let st = initOpt(at)
    const path = [at]
    let out = false
    for (let i = 1; i <= STEPS && !out; i++) {
      const was = st.x
      st = optStep(st, slope(st.x), { kind: k, lr })
      out = !(st.x[0] > HERO_DOM[0] && st.x[0] < HERO_DOM[1] && st.x[1] > HERO_DOM[2] && st.x[1] < HERO_DOM[3])
      if (out) break
      path.push(st.x)
      if (Math.hypot(st.x[0] - was[0], st.x[1] - was[1]) > 0.004) end = Math.max(end, i)
    }
    return { path, out }
  })
  return { runs, end: Math.min(STEPS, end + 4) }
}

