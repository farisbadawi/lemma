import { useMemo, useState, type ReactNode } from 'react'
import { fitLine, lineMSE } from '../math/ml'
import { TINY, allBatches, batchGrad, fullGrad, gradSpread, makeData, permutation, sampleBatches, train, type Rec } from '../math/sgd'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf, type Dom, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Shared data: 60 points, their least-squares fit and the loss landscape over (w, b) ---------- */
const N = 60
const EPOCHS = 30
const DATA = makeData()
const FIT = fitLine(DATA)!
const LSTAR = lineMSE(DATA, FIT.w, FIT.b)
const DOM: Dom = [-2.4, 2.6, -1.2, 3.8]
const TFIT = fitLine(TINY)!
const TDOM: Dom = [-1, 3, -1, 3]

function landscape(pts: typeof DATA, dom: Dom, k: number) {
  const f = (w: number, b: number) => lineMSE(pts, w, b)
  const [a, b, c, d] = dom
  const best = fitLine(pts)!
  const lo = f(best.w, best.b)
  const hi = Math.max(f(a, c), f(a, d), f(b, c), f(b, d))
  return { iso: contours(f, dom, geoLevels(lo, hi, k), 60), lo, hi, f }
}
const BIG = landscape(DATA, DOM, 14)
const SMALL = landscape(TINY, TDOM, 12)

const METHODS = [
  { k: 'full', l: 'Full batch', c: 'var(--cb)', seed: 3 },
  { k: 'mini', l: 'Mini-batch', c: 'var(--ca)', seed: 2 },
  { k: 'sgd', l: 'SGD', c: 'var(--ce)', seed: 1 },
] as const
type MK = (typeof METHODS)[number]['k']
const sizeOf = (k: MK, B: number) => (k === 'full' ? N : k === 'sgd' ? 1 : B)

/** Index of the last record whose examples-processed count is at most n. */
function upTo(recs: Rec[], n: number) {
  let lo = 0
  let hi = recs.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (recs[mid].n <= n) lo = mid
    else hi = mid - 1
  }
  return lo
}

function Contours({ s, iso }: { s: Scale; iso: ReturnType<typeof contours> }) {
  return (
    <>
      {iso.map((c, i) => (
        <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.38} strokeWidth={0.9} />
      ))}
    </>
  )
}

/* ---------- Which examples each method has read: the "data strip" under the race ---------- */
function DataStrip({ clock, B, recs }: { clock: number; B: number; recs: Record<MK, Rec[]> }) {
  const W = 640
  const lab = 96
  const cw = (W - lab) / N
  const rowH = 15
  const gap = 7
  return (
    <svg viewBox={`0 0 ${W} ${3 * (rowH + gap)}`} width="100%" role="img" aria-label="Which of the 60 examples each method has read this epoch, and which formed its latest batch" style={{ display: 'block', marginTop: 8 }}>
      {METHODS.map((m, r) => {
        const size = sizeOf(m.k, B)
        const full = clock >= N * EPOCHS
        const e = full ? EPOCHS - 1 : Math.floor(clock / N)
        const pos = full ? N : clock - e * N
        const read = new Set(permutation(N, m.seed * 7919 + e).slice(0, pos))
        const last = recs[m.k][upTo(recs[m.k], clock)]
        let used = new Set<number>()
        if (last.n > 0) {
          const e2 = Math.floor((last.n - 1) / N)
          const end = last.n - e2 * N
          const start = Math.floor((end - 1) / size) * size
          used = new Set(permutation(N, m.seed * 7919 + e2).slice(start, end))
        }
        const y = r * (rowH + gap)
        return (
          <g key={m.k}>
            <text x={0} y={y + 11.5} style={{ font: '500 11.5px var(--sans)', fill: m.c }}>
              {m.k === 'mini' ? `B = ${B}` : m.l}
            </text>
            {Array.from({ length: N }, (_, i) => (
              <rect
                key={i}
                x={lab + i * cw}
                y={y}
                width={cw - 1.6}
                height={rowH}
                rx={1.8}
                style={{
                  fill: used.has(i) ? m.c : read.has(i) ? `color-mix(in oklab, ${m.c} 24%, var(--sheet))` : 'var(--paper-3)',
                  transition: 'fill 180ms',
                }}
              />
            ))}
          </g>
        )
      })}
    </svg>
  )
}

/* ---------- Figure 1: the race ---------- */
export function RaceFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('sgd-race', { B: 10, lr: 0.1, decay: false, start: [-1.5, 3], axis: 'epoch' as 'epoch' | 'update' })
  const [clock, setClock] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(12)
  const MAX = N * EPOCHS
  const recs = useMemo(
    () => Object.fromEntries(METHODS.map((m) => [m.k, train(DATA, st.start, { B: sizeOf(m.k, st.B), lr: st.lr, epochs: EPOCHS, seed: m.seed, decay: st.decay })])) as Record<MK, Rec[]>,
    [st.B, st.lr, st.decay, st.start],
  )
  const restart = () => (setPlaying(false), setClock(0))
  const tick = () => setClock((c) => (c + 2 >= MAX ? (setPlaying(false), MAX) : c + 2))
  useLoop(tick, playing, speed)
  const now = Object.fromEntries(METHODS.map((m) => [m.k, upTo(recs[m.k], clock)])) as Record<MK, number>
  const diverged = METHODS.some((m) => clock > recs[m.k][recs[m.k].length - 1].n)
  const L0 = recs.full[0].L
  const xMax = EPOCHS
  return (
    <Figure
      no={no}
      title="Three ways to spend the same 60 examples"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ca{\\theta} \\leftarrow \\ca{\\theta} - \\eta\\,\\frac{1}{\\cb{${st.B}}}\\sum_{i\\in\\text{batch}}\\cc{\\nabla \\ell_i}`, true) }} />
          <Slider label="\text{batch size } B" value={st.B} min={1} max={60} step={1} digits={0} color="var(--ca)" onChange={(B) => (set((s) => ({ ...s, B: Math.round(B) })), restart())} />
          <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.01} max={0.3} log digits={3} onChange={(lr) => (set((s) => ({ ...s, lr })), restart())} />
          <Toggle checked={st.decay} onChange={(decay) => (set((s) => ({ ...s, decay })), restart())}>
            Shrink <M>\eta</M> each epoch
          </Toggle>
          <table className="readout">
            <tbody>
              <tr>
                <td />
                <td style={{ font: 'inherit', color: 'var(--ink-3)' }}>updates</td>
                <td style={{ font: 'inherit', color: 'var(--ink-3)', textAlign: 'right' }}>loss</td>
              </tr>
              {METHODS.map((m) => (
                <tr key={m.k}>
                  <td>
                    <i className="swatch" style={{ background: m.c }} />
                    {m.k === 'mini' ? `Mini-batch (B = ${st.B})` : m.l}
                  </td>
                  <td style={{ font: '500 12.5px/1.2 var(--mono)' }}>{recs[m.k][now[m.k]].step}</td>
                  <td>{fmt(recs[m.k][now[m.k]].L, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div>
            <Seg value={st.axis} label="Chart x-axis" options={[{ v: 'epoch', l: 'Loss per epoch' }, { v: 'update', l: 'Loss per update' }]} onChange={(axis) => set((s) => ({ ...s, axis }))} />
            <Plot dom={[0, xMax, LSTAR - 0.04 * (L0 - LSTAR), L0 * 1.03]} aspect={1.5} maxH={170} label="Loss against epochs or updates for the three methods" xlabel={st.axis === 'epoch' ? 'epochs' : 'updates'} ylabel="loss">
              {(s) => (
                <>
                  <line x1={s.x(0)} x2={s.x(xMax)} y1={s.y(LSTAR)} y2={s.y(LSTAR)} stroke="var(--cd)" strokeDasharray="3 4" />
                  {METHODS.map((m) => (
                    <path key={m.k} d={pathOf(s, recs[m.k].slice(0, now[m.k] + 1).map((r) => [st.axis === 'epoch' ? r.n / N : r.step, r.L]))} fill="none" stroke={m.c} strokeWidth={1.5} strokeLinejoin="round" />
                  ))}
                </>
              )}
            </Plot>
            <div className="hint">1 epoch = 60 examples read. Green dashes: the lowest possible loss.</div>
          </div>
        </>
      }
      foot={
        <PlayBar
          playing={playing}
          onPlay={(p) => (clock >= MAX && setClock(0), setPlaying(p))}
          onStep={() => setClock((c) => Math.min(MAX, c + st.B))}
          stepLabel={`Read ${st.B} more`}
          onReset={() => (reset(), restart())}
          speed={speed}
          onSpeed={setSpeed}
          counter={diverged ? <span className="badge warn">A method diverged: lower η</span> : `${clock} examples · epoch ${fmt(clock / N, 2)}`}
        />
      }
    >
      <Plot dom={DOM} equal maxH={440} label="Loss contours over slope w and intercept b with the three training paths" xlabel="slope w" ylabel="intercept b" heat={{ key: 'sgd-big', f: (x, y) => Math.log1p(BIG.f(x, y) - BIG.lo) / Math.log1p(BIG.hi - BIG.lo), colors: ['--paper', '--cb'], alpha: 0.2 }}>
        {(s) => (
          <>
            <Contours s={s} iso={BIG.iso} />
            <path d={`M${s.x(FIT.w) - 5} ${s.y(FIT.b)}h10M${s.x(FIT.w)} ${s.y(FIT.b) - 5}v10`} stroke="var(--cd)" strokeWidth={1.6} />
            {METHODS.map((m) => {
              const path = recs[m.k].slice(0, now[m.k] + 1)
              const cur = path[path.length - 1]
              const off = m.k === 'full' ? [9, -9, 'start'] : m.k === 'mini' ? [9, 16, 'start'] : [-9, -9, 'end']
              return (
                <g key={m.k}>
                  <path d={pathOf(s, path.map((r) => [r.w, r.b]))} fill="none" stroke={m.c} strokeWidth={m.k === 'sgd' ? 1 : 1.6} strokeOpacity={m.k === 'sgd' ? 0.75 : 1} strokeLinejoin="round" />
                  {m.k === 'full' && path.map((r, i) => <circle key={i} cx={s.x(r.w)} cy={s.y(r.b)} r={2.2} fill={m.c} />)}
                  <circle cx={s.x(cur.w)} cy={s.y(cur.b)} r={4.5} fill={m.c} stroke="var(--sheet)" strokeWidth={1.5} />
                  <text x={s.x(cur.w) + (off[0] as number)} y={s.y(cur.b) + (off[1] as number)} textAnchor={off[2] as 'start' | 'end'} style={{ font: '500 11.5px var(--sans)', fill: m.c, paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 }}>
                    {m.k === 'mini' ? `B = ${st.B}` : m.l}
                  </text>
                </g>
              )
            })}
            <Handle s={s} x={st.start[0]} y={st.start[1]} color="var(--ink)" shape="diamond" r={6} label="Starting parameters" onMove={(w, b) => (set((q) => ({ ...q, start: [+w.toFixed(2), +b.toFixed(2)] })), restart())} />
          </>
        )}
      </Plot>
      <DataStrip clock={clock} B={st.B} recs={recs} />
      <div className="hint" style={{ marginTop: 4 }}>
        Each square is one of the 60 examples. Faint: read this epoch. Solid: the batch behind the latest update. Full batch must read all 60 before it may move once.
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: one point, many batch gradients ---------- */
export function FanFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('sgd-fan', { data: 'big' as 'big' | 'tiny', Bt: 2, Bb: 5, pt: [0, 0], pb: [-1.5, 3], seed: 1 })
  const [count, setCount] = useState(24)
  const [playing, setPlaying] = useState(false)
  const tiny = st.data === 'tiny'
  const pts = tiny ? TINY : DATA
  const Nn = pts.length
  const B = tiny ? st.Bt : st.Bb
  const p = tiny ? st.pt : st.pb
  const L = tiny ? SMALL : BIG
  const dom = tiny ? TDOM : DOM
  const K = tiny ? 0.08 : 0.25 // drawing scale: an arrow shows −K·g
  const batches = useMemo(() => (tiny ? allBatches(4, B) : sampleBatches(N, B, 150, st.seed)), [tiny, B, st.seed])
  const shown = tiny ? batches : batches.slice(0, count)
  const g = fullGrad(pts, p[0], p[1])
  const gs = shown.map((idx) => batchGrad(pts, idx, p[0], p[1]))
  const avg = [gs.reduce((a, q) => a + q[0], 0) / gs.length, gs.reduce((a, q) => a + q[1], 0) / gs.length]
  const pred = gradSpread(pts, p[0], p[1], B)
  const meas = Math.sqrt(gs.reduce((a, q) => a + (q[0] - g[0]) ** 2 + (q[1] - g[1]) ** 2, 0) / gs.length)
  const tip = (v: number[]) => [p[0] - K * v[0], p[1] - K * v[1]]
  useLoop(() => setCount((c) => (c >= 150 ? (setPlaying(false), c) : c + 1)), playing && !tiny, 10)
  const curve = useMemo(() => (tiny ? [] : Array.from({ length: N }, (_, i) => [i + 1, gradSpread(DATA, p[0], p[1], i + 1)])), [tiny, p[0], p[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const setP = (q: number[]) => set((s) => (tiny ? { ...s, pt: q } : { ...s, pb: q }))
  return (
    <Figure
      no={no}
      title="Batch gradients scatter around the full gradient"
      actions={<Seg value={st.data} label="Dataset" options={[{ v: 'big', l: '60 points' }, { v: 'tiny', l: '4 points' }]} onChange={(data) => set((s) => ({ ...s, data }))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cc{\\nabla L} = (${fmt(g[0])},\\ ${fmt(g[1])})`, true) }} />
          <Slider label="\text{batch size } B" value={B} min={1} max={Nn} step={1} digits={0} color="var(--ce)" onChange={(v) => set((s) => (tiny ? { ...s, Bt: Math.round(v) } : { ...s, Bb: Math.round(v) }))} />
          {tiny ? (
            <Readout
              rows={[
                ...shown.map((idx, i): [ReactNode, ReactNode] => [<span className="c-e">{`batch {${idx.map((j) => j + 1).join(', ')}}`}</span>, `(${fmt(gs[i][0])}, ${fmt(gs[i][1])})`]),
                [<Key c="cd">{'\\text{average}'}</Key>, `(${fmt(avg[0])}, ${fmt(avg[1])})`],
              ]}
            />
          ) : (
            <Readout
              rows={[
                [<Key c="cd">{`\\text{average of ${gs.length} batches}`}</Key>, `(${fmt(avg[0])}, ${fmt(avg[1])})`],
                ['Typical scatter, measured', fmt(meas, 3)],
                ['Typical scatter, predicted', fmt(pred, 3)],
              ]}
            />
          )}
          {!tiny && (
            <div>
              <div className="eyebrow" style={{ marginBottom: 4 }}>Scatter against batch size</div>
              <Plot dom={[0, N, 0, curve[0][1] * 1.08]} aspect={1.6} maxH={150} label="Predicted scatter of the batch gradient as batch size grows" xlabel="batch size B" ylabel="scatter">
                {(s) => (
                  <>
                    <path d={pathOf(s, curve)} fill="none" stroke="var(--ce)" strokeWidth={1.5} />
                    <circle cx={s.x(B)} cy={s.y(pred)} r={4} fill="var(--ce)" stroke="var(--sheet)" strokeWidth={1.5} />
                  </>
                )}
              </Plot>
            </div>
          )}
          <div className="hint">
            {Math.hypot(g[0], g[1]) < 1e-6
              ? 'You are at the minimum: the full gradient is zero, yet every batch still points somewhere. This is why constant-rate SGD never sits still.'
              : B === Nn
                ? 'B = N: every batch is the whole dataset, so all arrows coincide with the gold one.'
                : 'The dashed circle has the predicted typical scatter as its radius. Quadruple B and it roughly halves.'}
          </div>
        </>
      }
      foot={
        <>
          {!tiny && <PlayBar playing={playing} onPlay={setPlaying} onStep={() => setCount((c) => Math.min(150, c + 1))} stepLabel="Draw one" onReset={() => (setPlaying(false), setCount(1))} counter={`${count} batches drawn`} />}
          {!tiny && (
            <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
              <Icon name="shuffle" size={13} /> New batches
            </button>
          )}
          {tiny && (
            <button className="btn ghost" onClick={() => setP([0, 0])}>
              <Icon name="target" size={13} /> Go to (0, 0)
            </button>
          )}
          <button className="btn ghost" onClick={() => setP(tiny ? [TFIT.w, TFIT.b] : [FIT.w, FIT.b])}>
            <Icon name="target" size={13} /> Go to the minimum
          </button>
          <button className="btn ghost" onClick={() => (reset(), setCount(24))}>
            <Icon name="reset" size={13} /> Reset
          </button>
        </>
      }
    >
      <Plot dom={dom} equal maxH={440} label="Loss contours with the full gradient step and one step per batch" xlabel="slope w" ylabel="intercept b" heat={{ key: 'sgd-fan-' + st.data, f: (x, y) => Math.log1p(L.f(x, y) - L.lo) / Math.log1p(L.hi - L.lo), colors: ['--paper', '--cb'], alpha: 0.18 }}>
        {(s) => {
          const c = tip(g)
          return (
            <>
              <Contours s={s} iso={L.iso} />
              {B < Nn && <circle cx={s.x(c[0])} cy={s.y(c[1])} r={s.x(K * pred) - s.x(0)} fill="color-mix(in oklab, var(--ce) 7%, transparent)" stroke="var(--ce)" strokeDasharray="3 4" strokeWidth={1} />}
              <g opacity={tiny ? 0.85 : 0.5}>
                {gs.map((q, i) => (
                  <Arrow key={i} s={s} from={p} to={tip(q)} color="var(--ce)" width={1} head={6} />
                ))}
              </g>
              <Arrow s={s} from={p} to={c} color="var(--cc)" width={2.6} head={11} />
              <Arrow s={s} from={p} to={tip(avg)} color="var(--cd)" width={1.6} dash="4 3" head={8} />
              <text x={s.x(c[0]) + 8} y={s.y(c[1]) - 8} style={{ font: '500 12px var(--sans)', fill: 'var(--cc)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 }}>
                −∇L
              </text>
              <Handle s={s} x={p[0]} y={p[1]} r={6} label="Current parameters (w, b)" onMove={(w, b) => setP([+w.toFixed(2), +b.toFixed(2)])} />
            </>
          )
        }}
      </Plot>
      <div className="hint" style={{ marginTop: 6 }}>
        Arrows show the step direction <M>{'-g'}</M>, all drawn to one scale. Gold: the full gradient. Violet: one arrow per batch. Green dashes: the average of the violet arrows.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <RaceFigure />
    <FanFigure />
  </>
)

export default function Sgd() {
  return (
    <>
      <Question>To compute the exact gradient you must look at every training example. With a million examples, is one exact step better than a thousand rough ones?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          The <Term t="loss">loss</Term> of a model is an average over training examples, so its <Term t="gradient">gradient</Term> is an average too: each example votes on which way the
          parameters should move. Full-batch gradient descent counts every vote before taking a single step.
        </p>
        <p>
          A pollster does not ask every voter. A random sample of a few hundred predicts the result well, at a tiny fraction of the cost. <strong>Stochastic gradient descent</strong> (SGD)
          does the same: estimate the gradient from one example, or from a small random <strong>mini-batch</strong>, step, and repeat. Each step is a little wrong, but you get many more of
          them for the same work.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            All three methods start together with the same learning rate and read examples at the same speed. After exactly one <Term t="epoch">epoch</Term> (all 60 examples read once),
            which has the lowest loss?
          </>
        }
        answer={1}
        why="In one epoch, full batch takes a single step. The others take many slightly noisy steps for the same amount of reading, so they get much further."
        options={['Full batch: its gradient is exact', 'SGD or mini-batch: they have stepped many times', 'All three tie']}
        reveal="Press Play and pause at epoch 1. Then flip the chart to 'Loss per update' and compare again."
      />
      <RaceFigure no="1" />
      <p>
        Two charts, two verdicts. Per update, the full-batch and mini-batch curves nearly overlap: a batch of 10 points the right way almost as well as all 60. The single-example curve is jumpier and lags behind. Per epoch, full batch is far behind, because it
        spends 60 examples on every step. That is the whole trade: a slightly worse direction in exchange for many more steps.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Take <M>N</M> training examples. Each has its own loss <M>{'\\ell_i(\\theta)'}</M>, where <M>{'\\theta'}</M> is the list of parameters (here the slope <M>w</M> and intercept{' '}
          <M>b</M>). The training loss is their average:
        </p>
        <MB>{'L(\\ca{\\theta}) = \\frac{1}{N}\\sum_{i=1}^{N} \\ell_i(\\ca{\\theta}) \\qquad\\Longrightarrow\\qquad \\cc{\\nabla L} = \\frac{1}{N}\\sum_{i=1}^{N} \\nabla \\ell_i'}</MB>
        <p>
          In words: the gradient of an average is the average of the gradients. Now pick a random set <M>{'\\cb{\\mathcal B}'}</M> of <M>B</M> examples, called a batch, and average only
          over it:
        </p>
        <MB>{'\\ce{g_B} = \\frac{1}{B}\\sum_{i\\in\\cb{\\mathcal B}} \\nabla \\ell_i \\qquad\\qquad \\ca{\\theta} \\leftarrow \\ca{\\theta} - \\eta\\,\\ce{g_B}'}</MB>
        <p>
          Read it as: average the gradients of the examples in the batch, then step against that average, scaled by the <Term t="lr">learning rate</Term> <M>\eta</M>. The batch size{' '}
          <M>B</M> is a <Term t="hyper">hyperparameter</Term> with three named settings:
        </p>
        <ul>
          <li>
            <M>{'B = N'}</M>: <strong>full batch</strong>. Exact gradient, one update per epoch.
          </li>
          <li>
            <M>{'B = 1'}</M>: <strong>stochastic</strong> gradient descent. Noisiest, <M>N</M> updates per epoch.
          </li>
          <li>
            <M>{'1 < B < N'}</M>: <strong>mini-batch</strong>. In between, <M>{'\\lceil N/B \\rceil'}</M> updates per epoch (the ceiling brackets mean round up, since the last batch may be
            smaller).
          </li>
        </ul>
        <p>
          For our line <M>{'\\hat y = wx + b'}</M> with squared error, one example's gradient is short enough to write out. Its residual is <M>{'r_i = wx_i + b - y_i'}</M>, and
        </p>
        <MB>{'\\nabla\\ell_i = \\Big(\\frac{\\partial \\ell_i}{\\partial w},\\ \\frac{\\partial \\ell_i}{\\partial b}\\Big) = \\big(2r_i x_i,\\ 2r_i\\big)'}</MB>
        <p>Each example pulls the line toward itself, harder the further away it is. Different examples pull in different directions, which is exactly where the noise comes from.</p>
      </Section>

      <Section id="noise" no="§3" title="A noisy but honest estimate">
        <p>
          Freeze the parameters at one point and draw many batches. Each batch gives its own gradient, and the figure below draws the step each one would take. Notice where the violet arrows
          cluster, and what happens to the cluster as you raise <M>B</M>.
        </p>
        <FanFigure no="2" />
        <p>
          The arrows scatter, but around the gold arrow, never off to one side. Statisticians call an estimate like this <strong>unbiased</strong>: wrong on any single draw, right on
          average. Press Play to draw more batches and watch the green average settle onto the gold arrow.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>
            Four examples <M>{'(x, y)'}</M>: <M>{'(0,1),\\ (1,3),\\ (2,2),\\ (3,5)'}</M>, evaluated at <M>{'w = 0,\\ b = 0'}</M>, batch size 2.
          </p>
          <ol>
            <li>
              Residuals <M>{'r_i = 0 - y_i'}</M>: <M>{'-1, -3, -2, -5'}</M>.
            </li>
            <li>
              Gradients <M>{'(2r_ix_i,\\ 2r_i)'}</M>: <M>{'(0,-2),\\ (-6,-6),\\ (-8,-4),\\ (-30,-10)'}</M>.
            </li>
            <li>
              Full gradient (average of all four): <M>{'(-44/4,\\ -22/4) = (-11,\\ -5.5)'}</M>.
            </li>
            <li>
              Batch <M>{'\\{1, 2\\}'}</M>: <M>{'\\big((0-6)/2,\\ (-2-6)/2\\big) = (-3, -4)'}</M>. The other five batches give <M>{'(-4,-3)'}</M>, <M>{'(-15,-6)'}</M>, <M>{'(-7,-5)'}</M>, <M>{'(-18,-8)'}</M> and <M>{'(-19,-7)'}</M>.
            </li>
            <li>
              Average of the six batch gradients: <M>{'(-66/6,\\ -33/6) = (-11,\\ -5.5)'}</M>. Exactly the full gradient.
            </li>
          </ol>
          <p style={{ margin: 0 }}>In Figure 2, choose 4 points, press Go to (0, 0) and set B = 2. The table lists these six batches.</p>
        </Worked>
        <h3>Why the average is exact</h3>
        <Steps
          rows={[
            ['\\ce{g_B} = \\frac{1}{B}\\sum_{i\\in\\mathcal B}\\nabla\\ell_i', 'Definition: average over the examples in the batch.'],
            ['= \\frac{1}{B}\\sum_{i=1}^{N} \\mathbb{1}[i\\in\\mathcal B]\\,\\nabla\\ell_i', 'Sum over all N examples instead, multiplying each by an indicator that is 1 if it is in the batch and 0 if not. Same total.'],
            ['\\E[\\ce{g_B}] = \\frac{1}{B}\\sum_{i=1}^{N} P(i\\in\\mathcal B)\\,\\nabla\\ell_i', 'Average over random batches. Each ∇ℓᵢ is a fixed number, and the average of a 0/1 indicator is the probability that it is 1.'],
            ['P(i\\in\\mathcal B) = \\tfrac{B}{N}', 'A random batch takes B of the N examples, every example equally likely.'],
            ['\\E[\\ce{g_B}] = \\frac{1}{B}\\cdot\\frac{B}{N}\\sum_{i=1}^{N}\\nabla\\ell_i = \\cc{\\nabla L}', 'B cancels, and what remains is the definition of the full gradient.'],
          ]}
        />
        <p>
          The symbol <M>{'\\E[\\cdot]'}</M> means “the average over all the ways the batch could have been drawn”. Unbiased does not mean precise: the scatter is real, and it shrinks only
          slowly as <M>B</M> grows.
        </p>
        <Deeper title="How fast the scatter shrinks">
          <p>
            Let <M>{'\\sigma^2 = \\frac1N\\sum_i \\|\\nabla\\ell_i - \\nabla L\\|^2'}</M> be the spread of single-example gradients around the full one. For a batch drawn without
            replacement, the typical distance between <M>{'g_B'}</M> and <M>{'\\nabla L'}</M> is
          </p>
          <MB>{'\\sqrt{\\E\\|g_B - \\nabla L\\|^2} = \\frac{\\sigma}{\\sqrt B}\\sqrt{\\frac{N-B}{N-1}}'}</MB>
          <p>
            Averaging <M>B</M> independent errors divides their typical size by <M>{'\\sqrt B'}</M>: four times the batch for half the noise. The second factor is a correction for sampling
            without replacement; it is close to 1 for huge datasets and exactly 0 at <M>{'B = N'}</M>. This is the radius of the dashed circle in Figure 2.
          </p>
          <p>
            Because cost grows like <M>B</M> while noise falls only like <M>{'1/\\sqrt B'}</M>, very large batches buy little. A common heuristic when you do enlarge the batch by a factor{' '}
            <M>k</M> is to multiply the learning rate by roughly <M>k</M> as well (the linear scaling rule), keeping the average progress per example about the same.
          </p>
        </Deeper>
      </Section>

      <Section id="settle" no="§4" title="Why SGD never quite stops">
        <p>
          At the minimum the full gradient is zero, but unless the model fits every example exactly, the individual example gradients are not: they only cancel on average. Go to the minimum in Figure 2 and the gold arrow vanishes
          while the violet ones keep pointing everywhere.
        </p>
        <MB>{'\\cc{\\nabla L(\\theta^\\star)} = \\frac1N\\sum_i \\nabla\\ell_i(\\theta^\\star) = \\mathbf 0 \\qquad\\text{but}\\qquad \\nabla\\ell_i(\\theta^\\star) \\neq \\mathbf 0'}</MB>
        <p>
          So with a fixed <M>\eta</M>, SGD keeps getting kicked and wanders in a cloud around the minimum, with a size that grows with <M>\eta</M> and shrinks with <M>B</M>. The fix is to
          shrink the learning rate over time. Turn on “Shrink η each epoch” in Figure 1 and the violet path tightens.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Essentially every neural network is trained with mini-batches.</strong> Typical batch sizes are 32 to a few thousand. A GPU processes a whole batch in parallel, so a batch of
            64 costs little more wall-clock time than a batch of 1, as long as the GPU is not already fully busy.
          </p>
          <p>
            <strong>“SGD” in a framework usually means mini-batch SGD.</strong> PyTorch's <code>torch.optim.SGD</code> just applies the update; the batch comes from a data loader that
            reshuffles the data every epoch if you set <code>shuffle=True</code> (it is off by default), as the race here does.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Noise is one reason for learning-rate schedules.</strong> Step decay and cosine decay shrink <M>\eta</M> late in training so the parameters can settle.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Calling an update an epoch.</strong> An epoch is one full pass over the data. With <M>{'N = 60'}</M> and <M>{'B = 10'}</M> an epoch contains 6 updates.
            </>,
            <>
              <strong>Thinking the noise makes SGD biased.</strong> Each batch gradient is wrong, but its average over random batches is exactly the full gradient. Noise is variance, not bias.
            </>,
            <>
              <strong>Expecting constant-rate SGD to converge exactly.</strong> Unless the model can fit every example exactly, it hovers around the minimum. Shrink the learning rate, or accept the hover.
            </>,
            <>
              <strong>Not shuffling.</strong> If the data are sorted (all cats, then all dogs), consecutive batches are not random samples and each one drags the model toward one class.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="updates"
          prompt={
            <>
              A dataset has <M>{'N = 50{,}000'}</M> examples and you train with batch size <M>{'B = 100'}</M>. How many parameter updates happen in one epoch?
            </>
          }
          answer={500}
          tol={0}
          hint="One update per batch. How many batches of 100 fit in 50,000?"
          solution={<M>{'N/B = 50{,}000/100 = 500'}</M>}
        />
        <NumQ
          id="quadruple"
          prompt={
            <>
              On a huge dataset, the typical scatter of the batch gradient is 0.8 at <M>{'B = 16'}</M>. What batch size brings it down to 0.4?
            </>
          }
          answer={64}
          tol={0}
          hint="Scatter falls like 1/√B. Halving it needs √B to double."
          solution={
            <>
              <M>{'0.8/0.4 = 2 = \\sqrt{B/16}'}</M>, so <M>{'B = 4\\cdot 16 = 64'}</M>.
            </>
          }
        />
        <MCQ
          id="atmin"
          prompt="A line is fitted to points that do not all lie on one line. The parameters sit exactly at the minimum of the full training loss. What do mini-batch gradients look like there?"
          choices={[
            { t: 'All exactly zero', why: 'Only their average over all batches is zero. Each batch still has its own residuals pulling the line toward its points.' },
            { t: 'Non-zero and pointing in varied directions, averaging to zero', ok: true, why: 'Single-example gradients only cancel in total. That is why constant-rate SGD keeps moving near the minimum.' },
            { t: 'All pointing back toward the starting point', why: 'Batch gradients know nothing about where training started; they depend only on the current parameters and the batch.' },
          ]}
        />
        <MCQ
          id="whymini"
          prompt="Why do practitioners usually prefer mini-batches of, say, 64 over pure SGD with B = 1?"
          choices={[
            { t: 'SGD with B = 1 gives a biased gradient', why: 'B = 1 is also unbiased. Its problem is variance, not bias.' },
            { t: 'Hardware runs 64 nearly as fast, with less noise', ok: true, why: 'Parallel hardware makes small batches almost free, and noise falls like 1/√B: √64 = 8.' },
            { t: 'A mini-batch gradient equals the full gradient', why: 'Only when B = N. A batch of 64 is still an estimate.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every method here crawled along the same tilted valley of the loss. The convexity lesson asks what shapes make a landscape easy or hard to descend, from convex bowls to saddles and stretched valleys.
      </Callout>
    </>
  )
}
