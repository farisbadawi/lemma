// Three machines: a small language model, a digit reader, and a network you train on your own points.
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPE } from 'react'
import { Link, useParams } from 'react-router-dom'
import { byId } from '../content/curriculum'
import { centre, open, read, type DigitFile, type DigitNet } from '../math/digits'
import { accuracy, forward as netForward, initNet, loss as netLoss, trainStep, type Act, type Net } from '../math/nn'
import { END, UNKNOWN, append, decode, encode, forward, nextWord, sample, words, type LM, type LMInfo } from '../math/tinylm'
import { cssRGB, useTheme } from '../lib/theme'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Figure } from '../ui/lesson'

export const MACHINES = [
  { id: 'words', title: 'Finish my sentence', line: 'Type a few words. A small transformer predicts the next one, and shows you which words it looked at.', lessons: ['attention', 'transformer', 'lm'] },
  { id: 'digits', title: 'Read my handwriting', line: 'Draw a digit. Watch it pass through two layers of filters and come out as ten probabilities.', lessons: ['conv', 'cnn', 'logistic-regression'] },
  { id: 'teach', title: 'Teach a network', line: 'Place your own points in two colours, press Train, and watch each neuron find its job.', lessons: ['backprop', 'activations', 'gradient-descent'] },
]
const asset = (f: string) => import.meta.env.BASE_URL + 'models/' + f

/** A percentage that never claims certainty: 99.97% shows as "over 99.9%". */
const pct = (v: number) => (v > 0.999 ? '>99.9' : v < 0.001 ? '<0.1' : (v * 100).toFixed(1)) + '%'

export function MachineSketch({ id }: { id: string }) {
  return (
    <svg viewBox="0 0 320 170" className="sketch" aria-hidden="true">
      {id === 'words' && (
        <g>
          {[[40, .2], [104, .75], [168, .35]].map(([x, o]) => <path key={x} d={`M264 104C264 ${104 - (264 - x) * .42} ${x} ${104 - (264 - x) * .42} ${x} 104`} fill="none" stroke="var(--ce)" strokeWidth={1 + o * 6} opacity={.25 + o * .7} strokeLinecap="round" />)}
          {['the', 'dog', 'was', 'very'].map((w, i) => <text key={w} x={[40, 104, 168, 264][i]} y="130" textAnchor="middle">{w}</text>)}
        </g>
      )}
      {id === 'digits' && (
        <g>
          <path d="M62 34C112 22 118 74 80 80C128 82 122 144 58 132" fill="none" stroke="var(--ink)" strokeWidth="13" strokeLinecap="round" strokeLinejoin="round" />
          {[4, 8, 6, 118, 3, 22, 4, 9, 14, 6].map((w, i) => <rect key={i} x="176" y={16 + i * 14} width={w} height="8" rx="1.5" fill={i === 3 ? 'var(--ca)' : 'var(--ink-4)'} />)}
        </g>
      )}
      {id === 'teach' && (
        <g>
          <ellipse cx="160" cy="86" rx="62" ry="46" fill="none" stroke="var(--ink)" strokeWidth="2" strokeDasharray="5 5" />
          {[[150, 70], [172, 98], [138, 100], [182, 74], [160, 88], [158, 112]].map(([x, y]) => <circle key={x + y * 9} cx={x} cy={y} r="6" fill="var(--ca)" />)}
          {[[60, 40], [92, 128], [250, 48], [262, 116], [160, 18], [72, 88], [214, 146], [240, 84], [106, 26]].map(([x, y]) => <rect key={x + y * 9} x={x - 5.5} y={y - 5.5} width="11" height="11" rx="2" fill="var(--cb)" />)}
        </g>
      )}
    </svg>
  )
}

export default function Live() {
  const { id = 'words' } = useParams()
  const m = MACHINES.find((x) => x.id === id) ?? MACHINES[0]
  return (
    <main className="page live-page">
      <nav className="machine-tabs" aria-label="Machines">
        {MACHINES.map((x) => <Link viewTransition key={x.id} to={`/live/${x.id}`} aria-current={x.id === m.id ? 'page' : undefined}>{x.title}</Link>)}
      </nav>
      <h1>{m.title}</h1>
      <p className="lead">{m.line}</p>
      {m.id === 'words' ? <Words /> : m.id === 'digits' ? <Digits /> : <Teach />}
      <p className="why-links">
        Learn how it works: {m.lessons.map((l, i) => <span key={l}>{i > 0 && ', '}<Link viewTransition to={`/learn/${l}`}>{byId[l].title}</Link></span>)}.
      </p>
    </main>
  )
}

/* ---------- 1. Finish my sentence ---------- */
let lmLoad: Promise<LM> | null = null
const loadLM = () =>
  (lmLoad ??= Promise.all([fetch(asset('lm.json')).then((r) => r.json() as Promise<LMInfo>), fetch(asset('lm.bin')).then((r) => r.arrayBuffer())]).then(([i, b]) => decode(i, b)).catch((e) => ((lmLoad = null), Promise.reject(e))))
const SHOWN = 14

function Words() {
  const [lm, setLM] = useState<LM | null>(null)
  const [failed, setFailed] = useState(false)
  const [text, setText] = useState('The little dog was sad because')
  const [temp, setTemp] = useState(0.7)
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState(-1)
  const [from, setFrom] = useState(-1)
  const [writing, setWriting] = useState(false)
  const strip = useRef<HTMLDivElement>(null)
  useEffect(() => void loadLM().then(setLM, () => setFailed(true)), [])
  const typed = useMemo(() => words(text), [text])
  const ids = useMemo(() => (lm ? [END, ...encode(lm, text)] : []), [lm, text])
  const run = useMemo(() => (lm && ids.length ? forward(lm, ids) : null), [lm, ids])
  const p = useMemo(() => (run ? nextWord(run.scores, temp) : []), [run, temp])
  const top = useMemo(() => p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 8), [p])
  const add = (i: number) => lm && (setFrom(-1), setText((t) => (i === END ? t : append(t, lm.info.vocab[i]))))
  useEffect(() => {
    if (!writing || !p.length) return
    const t = setTimeout(() => {
      const i = sample(p)
      if (i === END || typed.length > 160) setWriting(false)
      else add(i)
    }, 170)
    return () => clearTimeout(t)
  }, [writing, p]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => void (from < 0 && strip.current && (strip.current.scrollLeft = 1e4)), [ids, from])
  if (failed) return <div className="feedback no">The model could not be loaded. Reload the page to try again.</div>

  const n = Math.min(ids.length, lm?.info.T ?? 48)
  const all = lm ? ids.slice(-n).map((i, k) => (i === END ? 'start' : i === UNKNOWN ? (typed[typed.length - n + k] ?? '?') : lm.info.vocab[i])) : []
  const off = Math.max(0, n - SHOWN)
  const reader = from >= off && from < n ? from : n - 1
  const row = run ? Array.from({ length: reader + 1 }, (_, u) => (head < 0 ? run.attention[layer].reduce((s, h) => s + h[reader][u], 0) / run.attention[layer].length : run.attention[layer][head][reader][u])) : []
  const shown = all.slice(off)
  const widths = shown.map((w) => Math.max(34, w.length * 9.2 + 16))
  const X = widths.map((w, i) => widths.slice(0, i).reduce((a, b) => a + b, 0) + w / 2 + 8)
  const W = widths.reduce((a, b) => a + b, 0) + 16
  const unknown = typed.filter((w) => lm && !lm.index.has(w))
  return (
    <>
      <Figure
        title="A language model with one million weights"
        foot={
          <>
            <button className="btn primary" disabled={!lm} onClick={() => setWriting(!writing)}><Icon name={writing ? 'pause' : 'play'} size={13} /> {writing ? 'Stop' : 'Keep writing'}</button>
            <button className="btn" disabled={!lm || writing} onClick={() => add(sample(p))}><Icon name="step" size={13} /> One word</button>
            <Seg label="Layer" value={layer} options={[0, 1, 2, 3].map((v) => ({ v, l: String(v + 1) }))} onChange={setLayer} />
            <Seg label="Attention head" value={head} options={[{ v: -1, l: 'Average' }, ...[0, 1, 2, 3].map((v) => ({ v, l: String(v + 1) }))]} onChange={setHead} />
          </>
        }
        side={
          <>
            <Slider label="temperature" tex={false} hint="Low: nearly always the likeliest word. High: more surprising choices." min={0.1} max={2} value={temp} onChange={setTemp} />
            {lm && (
              <Readout
                rows={[
                  ['Weights', lm.info.params.toLocaleString('en')],
                  ['Words and marks it knows', (lm.info.vocab.length - 2).toLocaleString('en')],
                  ['Text it trained on', `${Math.round(lm.info.trainTokens / 1e6)} million words`],
                  ['Perplexity on unseen stories', Math.exp(lm.info.valLoss).toFixed(1)],
                ]}
              />
            )}
            <div className="hint">It learned only from short children’s stories, so it writes like one. It knows nothing else about the world.</div>
          </>
        }
      >
        <label className="say">
          <span>Your words</span>
          <textarea value={text} rows={2} spellCheck={false} maxLength={1200} onChange={(e) => (setWriting(false), setFrom(-1), setText(e.target.value))} />
        </label>
        {!lm ? (
          <div className="machine-wait">Loading the model…</div>
        ) : (
          <>
            {unknown.length > 0 && <p className="unknown">Not in its vocabulary, so it reads “unknown word”: {[...new Set(unknown)].slice(0, 6).join(', ')}.</p>}
            <div className="arcs" ref={strip}>
              <svg width={W} height={150} viewBox={`0 0 ${W} 150`} role="img" aria-label={`Where the word ${all[reader]} looks, in layer ${layer + 1}`}>
                {shown.map((w, k) => {
                  const u = k + off
                  const a = row[u] ?? 0
                  const x1 = X[reader - off]
                  const lift = Math.min(100, 24 + Math.abs(x1 - X[k]) * 0.34)
                  return (
                    <g key={u}>
                      {u < reader && a > 0.01 && <path d={`M${x1} 112C${x1} ${112 - lift} ${X[k]} ${112 - lift} ${X[k]} 112`} fill="none" stroke="var(--ce)" strokeWidth={0.8 + a * 11} opacity={0.25 + 0.75 * Math.sqrt(a)} strokeLinecap="round" />}
                      <g role="button" tabIndex={0} aria-label={`Show what ${w} looks at`} onClick={() => setFrom(u)} onKeyDown={(e) => e.key === 'Enter' && setFrom(u)}>
                        <rect x={X[k] - widths[k] / 2 + 2} y={114} width={widths[k] - 4} height={30} rx={7} fill="var(--ce)" fillOpacity={u <= reader ? 0.06 + a * 0.6 : 0} stroke={u === reader ? 'var(--ce)' : 'none'} strokeWidth={1.6} />
                        <text x={X[k]} y={134} textAnchor="middle" style={{ font: '500 15px var(--sans)', fill: u > reader ? 'var(--ink-4)' : w === 'start' ? 'var(--ink-3)' : 'var(--ink)' }}>{w}</text>
                      </g>
                    </g>
                  )
                })}
              </svg>
            </div>
            <p className="cap-line">
              Thicker arcs mean more attention from <b>{all[reader]}</b>. Choose any word to see where it looks. No word can look ahead.
            </p>
            <div className="odds">
              <span>What it thinks comes next. Choose one to add it.</span>
              {top.map(([v, i]) => (
                <button key={i} disabled={i === END} onClick={() => add(i)}>
                  <b>{i === END ? 'end of story' : lm.info.vocab[i]}</b>
                  <i><u style={{ width: `${(100 * v) / top[0][0]}%` }} /></i>
                  <span>{pct(v)}</span>
                </button>
              ))}
            </div>
          </>
        )}
      </Figure>
      <p className="fineprint">
        Trained for Lemma on TinyStories (Eldan and Li, 2023), a public set of simple stories that were themselves written by GPT-3.5 and GPT-4. It works on whole words; large models split words into smaller pieces. Attention shows where information flows, which is not always the reason for a prediction.
      </p>
    </>
  )
}

/* ---------- 2. Read my handwriting ---------- */
let digitLoad: Promise<DigitNet> | null = null
const loadDigits = () => (digitLoad ??= fetch(asset('digits.json')).then((r) => r.json() as Promise<DigitFile>).then(open).catch((e) => ((digitLoad = null), Promise.reject(e))))
const PAD = 112

/** A grid of numbers as pixels. Every map is scaled by the same maximum, so brightness can be compared. */
function Pixels({ data, at = 0, n, max, color, label }: { data: Float32Array; at?: number; n: number; max: number; color: string; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const theme = useTheme()
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(n, n)
    const [r, g, b] = cssRGB(color)
    for (let i = 0; i < n * n; i++) {
      const v = Math.min(1, data[at + i] / max)
      img.data.set([r, g, b, Math.round(255 * v)], i * 4)
    }
    ctx.putImageData(img, 0, 0)
  }, [data, at, n, max, color, theme])
  return <canvas ref={ref} width={n} height={n} role="img" aria-label={label} className="pixels" />
}

function Digits() {
  const [net, setNet] = useState<DigitNet | null>(null)
  const [failed, setFailed] = useState(false)
  const [img, setImg] = useState<Float32Array | null>(null)
  const [mine, setMine] = useState(false)
  const pad = useRef<HTMLCanvasElement>(null)
  const pen = useRef<{ x: number; y: number } | null>(null)
  const show = (d: DigitNet, k: number) => {
    const ctx = pad.current!.getContext('2d')!
    ctx.clearRect(0, 0, PAD, PAD)
    const t = document.createElement('canvas')
    t.width = t.height = 28
    const im = t.getContext('2d')!.createImageData(28, 28)
    d.examples[k].forEach((v, i) => im.data.set([255, 255, 255, v * 255], i * 4))
    t.getContext('2d')!.putImageData(im, 0, 0)
    ctx.drawImage(t, 0, 0, PAD, PAD)
    setImg(d.examples[k])
    setMine(false)
  }
  useEffect(() => void loadDigits().then((d) => (setNet(d), show(d, 3)), () => setFailed(true)), [])
  const out = useMemo(() => (net && img ? read(net, img) : null), [net, img])
  const best = out ? out.p.indexOf(Math.max(...out.p)) : -1
  const pos = (e: RPE) => {
    const r = pad.current!.getBoundingClientRect()
    return { x: ((e.clientX - r.left) / r.width) * PAD, y: ((e.clientY - r.top) / r.height) * PAD }
  }
  const look = () => {
    const d = pad.current!.getContext('2d')!.getImageData(0, 0, PAD, PAD).data
    setImg(centre(Float32Array.from({ length: PAD * PAD }, (_, i) => d[i * 4 + 3] / 255), PAD))
  }
  const clear = () => (pad.current!.getContext('2d')!.clearRect(0, 0, PAD, PAD), setImg(null), setMine(true))
  if (failed) return <div className="feedback no">The network could not be loaded. Reload the page to try again.</div>
  const top = out && Math.max(...out.first)
  const top2 = out && Math.max(...out.second)
  return (
    <>
      <Figure
        title="From pixels to a decision"
        foot={
          <>
            <button className="btn primary" onClick={clear}><Icon name="reset" size={13} /> Clear and draw</button>
            <Seg label="Or use a real example" value={-1} options={Array.from({ length: 10 }, (_, v) => ({ v, l: String(v) }))} onChange={(k) => net && show(net, k)} />
          </>
        }
      >
        <div className="reader">
          <div className="pad">
            <span>Draw here</span>
            <canvas
              ref={pad}
              width={PAD}
              height={PAD}
              role="img"
              aria-label="Drawing pad"
              onPointerDown={(e) => {
                if (!mine) (e.currentTarget.getContext('2d')!.clearRect(0, 0, PAD, PAD), setMine(true))
                e.currentTarget.setPointerCapture(e.pointerId)
                pen.current = pos(e)
                const ctx = e.currentTarget.getContext('2d')!
                ctx.fillStyle = '#fff'
                ctx.beginPath()
                ctx.arc(pen.current.x, pen.current.y, 4.5, 0, 7)
                ctx.fill()
                look()
              }}
              onPointerMove={(e) => {
                if (!pen.current) return
                const q = pos(e)
                const ctx = e.currentTarget.getContext('2d')!
                ctx.strokeStyle = '#fff'
                ctx.lineWidth = 9
                ctx.lineCap = ctx.lineJoin = 'round'
                ctx.beginPath()
                ctx.moveTo(pen.current.x, pen.current.y)
                ctx.lineTo(q.x, q.y)
                ctx.stroke()
                pen.current = q
                look()
              }}
              onPointerUp={() => (pen.current = null)}
              onPointerCancel={() => (pen.current = null)}
            />
          </div>
          <div className="stagewise">
            <div className="maps one">
              <span>What the network receives: 28 × 28 pixels, centred</span>
              {img ? <Pixels data={img} n={28} max={1} color="--ink" label="The drawing, scaled and centred" /> : <i className="blank" />}
            </div>
            <div className="maps">
              <span>First layer: 8 filters, each lighting up on its own kind of stroke or edge</span>
              {Array.from({ length: 8 }, (_, k) => (out ? <Pixels key={k} data={out.first} at={k * 784} n={28} max={top!} color="--cc" label={`Response of filter ${k + 1}`} /> : <i key={k} className="blank" />))}
            </div>
            <div className="maps two">
              <span>Second layer: 16 filters that combine the first 8 over a wider area</span>
              {Array.from({ length: 16 }, (_, k) => (out ? <Pixels key={k} data={out.second} at={k * 196} n={14} max={top2!} color="--ce" label={`Response of second-layer filter ${k + 1}`} /> : <i key={k} className="blank" />))}
            </div>
          </div>
          <div className="odds digits">
            <span>{out ? <>It says <b>{best}</b>, with probability {pct(out.p[best])}</> : 'Draw a digit to begin'}</span>
            {Array.from({ length: 10 }, (_, k) => (
              <div key={k} className={k === best ? 'best' : ''}>
                <b>{k}</b>
                <i><u style={{ width: `${100 * (out?.p[k] ?? 0)}%` }} /></i>
                <span>{out ? pct(out.p[k]) : ''}</span>
              </div>
            ))}
          </div>
        </div>
      </Figure>
      <p className="fineprint">
        {net && `${net.params.toLocaleString('en')} weights, trained for Lemma on MNIST. It reads ${(net.acc * 100).toFixed(1)}% of 10,000 test digits correctly. `}It has only ever seen digits, so if you draw a letter or a face it will still answer with a digit, often confidently. That is a real weakness of classifiers, not a fault in the page.
      </p>
    </>
  )
}

/* ---------- 3. Teach a network ---------- */
type Pt = { x: number; y: number; c: 0 | 1 }
const RING: Pt[] = Array.from({ length: 44 }, (_, i) => {
  const inner = i < 18
  const a = i * 2.39996
  const r = inner ? 0.25 + 0.75 * Math.sqrt((i + 0.5) / 18) * 0.95 : 1.75 + 0.45 * ((i * 7) % 5) / 4
  return { x: +(r * Math.cos(a)).toFixed(3), y: +(r * Math.sin(a)).toFixed(3), c: inner ? 1 : 0 }
})
const LIM = 2.6

/** The network's output, or one neuron's activation, painted over the plane. */
function Field({ f, v, points, onDraw, label, res }: { f: (x: number, y: number) => number; v: unknown; points?: Pt[]; onDraw?: (x: number, y: number) => void; label: string; res: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const theme = useTheme()
  const down = useRef(false)
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    const im = ctx.createImageData(res, res)
    const A = cssRGB('--ca')
    const B = cssRGB('--cb')
    for (let j = 0; j < res; j++)
      for (let i = 0; i < res; i++) {
        const t = f(-LIM + (2 * LIM * (i + 0.5)) / res, LIM - (2 * LIM * (j + 0.5)) / res) // 0 is blue, 1 is vermilion
        const c = t > 0.5 ? A : B
        im.data.set([c[0], c[1], c[2], Math.round(225 * Math.min(1, Math.abs(t - 0.5) * 2) ** 0.8)], (j * res + i) * 4)
      }
    ctx.putImageData(im, 0, 0)
  }, [v, theme, res]) // eslint-disable-line react-hooks/exhaustive-deps
  const at = (e: RPE) => {
    const r = ref.current!.getBoundingClientRect()
    onDraw?.(-LIM + (2 * LIM * (e.clientX - r.left)) / r.width, LIM - (2 * LIM * (e.clientY - r.top)) / r.height)
  }
  return (
    <div
      className={'field' + (onDraw ? ' draw' : '')}
      onPointerDown={(e) => onDraw && ((down.current = true), e.currentTarget.setPointerCapture(e.pointerId), at(e))}
      onPointerMove={(e) => down.current && at(e)}
      onPointerUp={() => (down.current = false)}
      onPointerCancel={() => (down.current = false)}
    >
      <canvas ref={ref} width={res} height={res} role="img" aria-label={label} />
      {points && (
        <svg viewBox={`${-LIM} ${-LIM} ${2 * LIM} ${2 * LIM}`} aria-hidden="true">
          {points.map((q, i) => (q.c ? <circle key={i} cx={q.x} cy={-q.y} r={0.075} fill="var(--ca)" stroke="#fff" strokeWidth={0.025} /> : <rect key={i} x={q.x - 0.068} y={-q.y - 0.068} width={0.136} height={0.136} rx={0.02} fill="var(--cb)" stroke="#fff" strokeWidth={0.025} />))}
        </svg>
      )}
    </div>
  )
}

function Teach() {
  const [pts, setPts] = useState<Pt[]>(RING)
  const [brush, setBrush] = useState<0 | 1>(1)
  const [H, setH] = useState(4)
  const [act, setAct] = useState<Act>('tanh')
  const [rate, setRate] = useState(0.5)
  const [seed, setSeed] = useState(3)
  const [net, setNet] = useState<Net>(() => initNet(4, 'tanh', 3))
  const [epoch, setEpoch] = useState(0)
  const [on, setOn] = useState(false)
  const [curve, setCurve] = useState<number[]>([])
  const X = useMemo(() => pts.map((q) => [q.x, q.y]), [pts])
  const Y = useMemo(() => pts.map((q) => q.c as number), [pts])
  const both = Y.includes(0) && Y.includes(1)
  const fresh = (h = H, a = act, s = seed) => (setNet(initNet(h, a, s)), setEpoch(0), setCurve([]))
  useEffect(() => {
    if (!on || !both) return
    const id = requestAnimationFrame(() => {
      let n = net
      for (let k = 0; k < 6; k++) n = trainStep(n, X, Y, rate)
      setNet(n)
      setEpoch((e) => e + 6)
      setCurve((c) => [...c, netLoss(n, X, Y)].slice(-900))
    })
    return () => cancelAnimationFrame(id)
  }, [on, net, X, Y, rate, both])
  const acc = both ? accuracy(net, X, Y) : NaN
  const L = both ? netLoss(net, X, Y) : NaN
  const units = net.b1.length
  const say = !both
    ? 'Place at least one point of each colour.'
    : epoch === 0
      ? 'Untrained: the weights are random. Press Train.'
      : acc === 1
        ? 'Every point is on the right side.'
        : !on || epoch < 1500
          ? `${Math.round((1 - acc) * pts.length)} of ${pts.length} points are on the wrong side.`
          : units < 3
            ? `Stuck. With ${units} ${units === 1 ? 'neuron it can bend space only once' : 'neurons it cannot close a loop'}. Add another.`
            : 'Still wrong in places. Try more neurons, or new starting weights.'
  const cw = 240
  const cmax = Math.max(0.75, ...curve)
  return (
    <>
      <Figure
        title="A network with one hidden layer, learning your points"
        foot={
          <>
            <button className="btn primary" disabled={!both} onClick={() => setOn(!on)}><Icon name={on ? 'pause' : 'play'} size={13} /> {on ? 'Pause' : 'Train'}</button>
            <button className="btn" onClick={() => (setSeed(seed + 1), fresh(H, act, seed + 1))}><Icon name="shuffle" size={13} /> New random weights</button>
            <Seg label="Place" value={brush} options={[{ v: 1 as const, l: 'Red circles' }, { v: 0 as const, l: 'Blue squares' }]} onChange={setBrush} />
            <button className="btn ghost" onClick={() => (setOn(false), setPts([]), fresh())}><Icon name="trash" size={13} /> Clear points</button>
          </>
        }
        side={
          <>
            <Slider label="hidden neurons" tex={false} min={1} max={8} step={1} digits={0} value={H} onChange={(v) => (setH(v), fresh(v))} />
            <Slider label="learning rate" tex={false} log min={0.03} max={3} value={rate} onChange={setRate} />
            <Seg label="Activation" value={act} options={[{ v: 'tanh' as Act, l: 'tanh' }, { v: 'relu' as Act, l: 'ReLU' }, { v: 'sigmoid' as Act, l: 'sigmoid' }]} onChange={(a) => (setAct(a), fresh(H, a))} />
            <Readout rows={[['Passes over your points', epoch.toLocaleString('en')], ['Loss', Number.isFinite(L) ? L.toFixed(4) : 'none yet'], ['Points on the right side', Number.isFinite(acc) ? `${Math.round(acc * 100)}%` : 'none yet']]} />
            <svg viewBox={`0 0 ${cw} 70`} width="100%" role="img" aria-label="Loss over training">
              <line x1="0" x2={cw} y1="69" y2="69" stroke="var(--rule)" />
              <polyline fill="none" stroke="var(--ca)" strokeWidth="2" strokeLinejoin="round" points={curve.map((v, i) => `${((i / Math.max(1, curve.length - 1)) * cw).toFixed(1)},${(68 - (62 * v) / cmax).toFixed(1)}`).join(' ')} />
              <text x="0" y="10" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>loss</text>
            </svg>
          </>
        }
      >
        <div className="teach">
          <Field f={(x, y) => netForward(net, [x, y]).p} v={net} points={pts} res={90} label="The network's prediction across the plane" onDraw={(x, y) => Math.abs(x) < LIM && Math.abs(y) < LIM && setPts((q) => (q.some((o) => Math.hypot(o.x - x, o.y - y) < 0.13) || q.length >= 400 ? q : [...q, { x, y, c: brush }]))} />
          <div className="neurons">
            <span>What each hidden neuron responds to</span>
            {Array.from({ length: units }, (_, k) => {
              const s = Math.abs(net.W2[k])
              return (
                <figure key={k}>
                  <Field f={(x, y) => { const a = netForward(net, [x, y]).a1[k]; return act === 'sigmoid' ? a : act === 'relu' ? 0.5 + Math.min(0.5, a / 4) : (a + 1) / 2 }} v={net} res={30} label={`Neuron ${k + 1}`} />
                  <figcaption><i style={{ width: `${Math.min(100, s * 18)}%`, background: net.W2[k] > 0 ? 'var(--ca)' : 'var(--cb)' }} /></figcaption>
                </figure>
              )
            })}
          </div>
        </div>
        <p className="cap-line" role="status">{say}</p>
      </Figure>
      <p className="fineprint">
        The bar under each neuron is the size of its vote in the output: red pushes towards red circles, blue towards blue squares. A single neuron can only split the plane with one straight line, so a closed loop needs at least three.
      </p>
    </>
  )
}
