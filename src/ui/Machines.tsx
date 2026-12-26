// The home page's three machines, running: a language model writing, a digit reader reading, a network learning.
import { useEffect, useRef, useState, type RefObject } from 'react'
import { Link } from 'react-router-dom'
import { mulberry32 } from '../math/prob'
import { centre, read, type DigitNet } from '../math/digits'
import { accuracy, dataset, forward as netForward, initNet, trainStep, type Net } from '../math/nn'
import { END, UNKNOWN, append, encode, forward, nextWord, type LM } from '../math/tinylm'
import { MACHINES, PAD, loadDigits, loadLM } from '../content/machines'
import { REDUCED } from './motion'

/** True once the element has come near the screen, and whether it is on screen now. */
function useNear(ref: RefObject<HTMLElement | null>) {
  const [near, setNear] = useState(false)
  const on = useRef(false)
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => ((on.current = e.isIntersecting), e.isIntersecting && setNear(true)), { rootMargin: '160px' })
    io.observe(ref.current!)
    return () => io.disconnect()
  }, [ref])
  return [near, on] as const
}

const STARTS = ['Once upon a time there was a little', 'The girl opened the box and found', 'It was a cold day and the bird']
const READ_MS = 1500

function Writer() {
  const box = useRef<HTMLDivElement>(null)
  const [near, on] = useNear(box)
  const [lm, setLM] = useState<LM | null>(null)
  const [s, setS] = useState({ text: STARTS[0], from: 0, count: 0 })
  const [pick, setPick] = useState(-1)
  const roll = useRef(mulberry32(11))
  useEffect(() => void (near && loadLM().then(setLM, () => {})), [near])
  const best = (() => {
    if (!lm) return []
    const p = nextWord(forward(lm, [END, ...encode(lm, s.text)]).scores, 0.8)
    return p.map((v, i) => [v, i]).filter(([, i]) => i !== UNKNOWN && i !== END).sort((a, b) => b[0] - a[0]).slice(0, 5)
  })()
  const top = useRef(best)
  if (lm) top.current = best
  useEffect(() => {
    if (!lm || REDUCED) return
    let a = 0
    let b = 0
    const go = () => {
      if (!on.current || document.hidden) return void (a = window.setTimeout(go, 600))
      if (s.count >= 22) {
        const n = (s.from + 1) % STARTS.length
        return setS({ text: STARTS[n], from: n, count: 0 })
      }
      const c = top.current
      let u = roll.current() * c.reduce((x, [v]) => x + v, 0)
      const i = c.findIndex(([v]) => (u -= v) <= 0)
      const hit = c[Math.max(0, i)][1]
      setPick(hit)
      b = window.setTimeout(() => (setPick(-1), setS((q) => ({ ...q, text: append(q.text, lm.info.vocab[hit]), count: q.count + 1 }))), 650)
    }
    a = window.setTimeout(go, s.count >= 22 ? 4000 : READ_MS)
    return () => (clearTimeout(a), clearTimeout(b))
  }, [lm, s, on])
  const given = STARTS[s.from].length
  return (
    <div ref={box} className="writer">
      <p className="story" aria-label="Text written by the model">
        <span>{s.text.slice(0, given)}</span>
        {s.text.slice(given)}
        <i />
      </p>
      <div className="guess">
        <span>Its five likeliest next words</span>
        <ol>
          {(lm ? best : Array.from({ length: 5 }, () => [0, -2])).map(([v, i], k) => (
            <li key={k} className={i === pick ? 'hit' : ''}>
              <b>{i < 0 ? 'loading' : lm!.info.vocab[i]}</b>
              <em>{i < 0 ? '' : v < 0.005 ? '<1%' : `${Math.round(v * 100)}%`}</em>
              <i style={{ scale: `${v} 1` }} />
            </li>
          ))}
        </ol>
      </div>
    </div>
  )
}

/** Pen strokes on a 100 by 100 pad. */
const STROKES: Record<number, string> = {
  3: 'M30 22C52 8 76 20 68 38C64 47 54 49 46 49C62 49 76 58 72 74C67 92 40 94 27 80',
  7: 'M26 20L74 20C62 42 52 62 46 88',
  5: 'M70 16L38 16L33 46C48 38 72 42 72 64C72 88 42 94 27 80',
  2: 'M28 34C30 12 70 10 70 34C70 52 40 70 27 86L74 86',
  8: 'M66 26C56 10 32 18 36 34C40 50 70 52 70 72C70 92 32 92 32 72C32 54 64 48 66 26',
}
const TURN = [3, 7, 5, 2, 8]

function Reader() {
  const box = useRef<HTMLDivElement>(null)
  const pad = useRef<HTMLCanvasElement>(null)
  const maps = useRef<HTMLCanvasElement>(null)
  const [near, on] = useNear(box)
  const [net, setNet] = useState<DigitNet | null>(null)
  const [p, setP] = useState<number[]>(new Array(10).fill(0.1))
  useEffect(() => void (near && loadDigits().then(setNet, () => {})), [near])
  useEffect(() => {
    if (!net) return
    const ctx = pad.current!.getContext('2d', { willReadFrequently: true })!
    const mc = maps.current!.getContext('2d')!
    const tiny = document.createElement('canvas')
    tiny.width = tiny.height = 28
    const tc = tiny.getContext('2d')!
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
    let [raf, k, t, was, last] = [0, 0, REDUCED ? 9 : 0, performance.now(), 0]
    const see = () => {
      const d = ctx.getImageData(0, 0, PAD, PAD).data
      const img = centre(Float32Array.from({ length: PAD * PAD }, (_, i) => d[i * 4 + 3] / 255), PAD)
      if (!img) return
      const out = read(net, img)
      setP(out.p)
      const top = Math.max(...out.first)
      mc.imageSmoothingEnabled = true
      mc.clearRect(0, 0, 8 * 88, 80)
      for (let m = 0; m < 8; m++) {
        const im = tc.createImageData(28, 28)
        for (let i = 0; i < 784; i++) im.data.set([245, 245, 247, Math.min(255, (out.first[m * 784 + i] / top) * 330)], i * 4)
        tc.putImageData(im, 0, 0)
        mc.drawImage(tiny, m * 88, 0, 80, 80)
      }
    }
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      const dt = Math.min(0.05, (now - was) / 1000)
      was = now
      if (!on.current && !REDUCED) return
      t += dt
      if (t > 5.4 && !REDUCED) ((t = 0), (k = (k + 1) % TURN.length))
      path.setAttribute('d', STROKES[TURN[k]])
      const len = path.getTotalLength()
      const upto = len * Math.min(1, Math.max(0, t - 0.3) / 2.2)
      ctx.clearRect(0, 0, PAD, PAD)
      if (upto > 0) {
        ctx.strokeStyle = '#fff'
        ctx.lineWidth = 9
        ctx.lineCap = ctx.lineJoin = 'round'
        ctx.beginPath()
        for (let s = 0; s <= upto; s += 2) {
          const q = path.getPointAtLength(s)
          ctx.lineTo((q.x * PAD) / 100, (q.y * PAD) / 100)
        }
        ctx.stroke()
      }
      if (now - last > 90 && t < 3.2) ((last = now), see())
      if (REDUCED) (see(), cancelAnimationFrame(raf))
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [net, on])
  const best = p.indexOf(Math.max(...p))
  return (
    <div ref={box} className="reader-live">
      <canvas ref={pad} width={PAD} height={PAD} aria-label="A digit being drawn" role="img" />
      <ol>
        {p.map((v, i) => (
          <li key={i} className={i === best && v > 0.5 ? 'hit' : ''}>
            <b>{i}</b>
            <i style={{ scale: `${v} 1` }} />
          </li>
        ))}
      </ol>
      <canvas ref={maps} className="maps8" width={8 * 88 - 8} height={80} aria-label="What each of the first eight filters picks out" role="img" />
    </div>
  )
}

const SETS = ['circle', 'moons', 'xor'] as const
function Learner() {
  const box = useRef<HTMLDivElement>(null)
  const ref = useRef<HTMLCanvasElement>(null)
  const [near, on] = useNear(box)
  const [s, setS] = useState({ step: 0, right: 0, n: 90 })
  useEffect(() => {
    if (!near) return
    const c = ref.current!
    const ctx = c.getContext('2d')!
    const [gw, gh] = [96, 64]
    const small = document.createElement('canvas')
    small.width = gw
    small.height = gh
    const sc = small.getContext('2d')!
    let [k, raf, step, hold, last] = [0, 0, 0, 0, 0]
    let data = dataset(SETS[0], 90)
    let net: Net = initNet(6, 'tanh', 4)
    const [A, B] = [[255, 107, 79], [92, 157, 255]]
    const paint = () => {
      const im = sc.createImageData(gw, gh)
      for (let j = 0; j < gh; j++)
        for (let i = 0; i < gw; i++) {
          const v = netForward(net, [((i + 0.5) / gw - 0.5) * 6.9, (0.5 - (j + 0.5) / gh) * 4.6]).p
          const q = Math.abs(v - 0.5) * 2
          im.data.set([...(v > 0.5 ? A : B), 26 + 120 * q ** 0.7], (j * gw + i) * 4)
        }
      sc.putImageData(im, 0, 0)
      const [W, H] = [c.width, c.height]
      ctx.clearRect(0, 0, W, H)
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(small, 0, 0, W, H)
      data.X.forEach(([x, y], i) => {
        const [px, py] = [(x / 6.9 + 0.5) * W, (0.5 - y / 4.6) * H]
        ctx.fillStyle = data.Y[i] ? '#ff6b4f' : '#5c9dff'
        ctx.strokeStyle = '#0a0a0c'
        ctx.lineWidth = 3
        ctx.beginPath()
        if (data.Y[i]) ctx.arc(px, py, 9, 0, 7)
        else ctx.rect(px - 8, py - 8, 16, 16)
        ctx.stroke()
        ctx.fill()
      })
      setS({ step, right: Math.round(accuracy(net, data.X, data.Y) * 90), n: 90 })
    }
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      if ((!on.current && !REDUCED) || now - last < 40) return
      last = now
      if (REDUCED) for (let i = 0; i < 1500; i++) net = trainStep(net, data.X, data.Y, 0.6)
      if (hold > 0) {
        if (--hold === 0) ((k = (k + 1) % SETS.length), (data = dataset(SETS[k], 90)), (net = initNet(6, 'tanh', 4 + k)), (step = 0))
        return
      }
      for (let i = 0; i < 3; i++) net = trainStep(net, data.X, data.Y, 0.6)
      step += 3
      paint()
      if (step >= 900) hold = 90
      if (REDUCED) cancelAnimationFrame(raf)
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [near, on])
  return (
    <div ref={box} className="learner">
      <canvas ref={ref} width={900} height={600} role="img" aria-label="A network learning to separate two groups of points" />
      <span>Training step {s.step}. {s.right} of {s.n} points on the right side.</span>
    </div>
  )
}

export function Machines() {
  const [words, digits, teach] = MACHINES
  const title = (m: (typeof MACHINES)[number], line: string) => (
    <Link viewTransition to={`/live/${m.id}`} className="mtitle">
      <b>{m.title}</b>
      <span>{line}</span>
      <em>Try it yourself</em>
    </Link>
  )
  return (
    <section className="engine fig-tokens">
      <div>
        <header>
          <h2>These are running right now</h2>
          <p>Three small networks, working inside this page. Nothing you type or draw leaves your device.</p>
        </header>
        <Writer />
        {title(words, 'A transformer with a million weights writes one word at a time, using nothing but the words before it.')}
        <div className="pair">
          <div>
            <Reader />
            {title(digits, 'A network reads a digit while it is still being drawn. Below it, what its first eight filters notice.')}
          </div>
          <div>
            <Learner />
            {title(teach, 'A network starts out random and learns to tell the two groups apart. The colour is its answer at every spot.')}
          </div>
        </div>
      </div>
    </section>
  )
}
