import { useMemo, useState, type ReactNode } from 'react'
import { concentration, errorCurve, predict, spreadTheory, type LPt, type Metric, type Nb } from '../math/knn'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { contours, segPath } from '../ui/contour'
import { useGlide } from '../ui/motion'
import { BarChart } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const r2 = (v: number) => +v.toFixed(2)
const clamp = (v: number) => Math.max(-2.8, Math.min(2.8, v))
const COL = ['var(--cb)', 'var(--ca)']
const NAME = ['blue', 'red']
const METRICS: { v: Metric; l: ReactNode }[] = [
  { v: 'L1', l: <M>{'L_1'}</M> },
  { v: 'L2', l: <M>{'L_2'}</M> },
  { v: 'Linf', l: <M>{'L_\\infty'}</M> },
]
const MTEX: Record<Metric, string> = { L1: '1', L2: '2', Linf: '\\infty' }
const small = { font: '11px var(--sans)', fill: 'var(--ink-3)' }

/** Four blobs in an XOR layout (no straight line can separate them), with two labels flipped as noise. */
function blobs(seed: number): LPt[] {
  const r = mulberry32(seed)
  const C: [number, number, 0 | 1][] = [[-1.4, 1.3, 1], [1.4, -1.2, 1], [1.3, 1.4, 0], [-1.3, -1.3, 0]]
  const pts = C.flatMap(([cx, cy, c]) => Array.from({ length: 8 }, () => ({ x: r2(clamp(cx + 0.65 * randn(r))), y: r2(clamp(cy + 0.65 * randn(r))), c })))
  return pts.map((p, i) => (i === 3 || i === 19 ? { ...p, c: (1 - p.c) as 0 | 1 } : p))
}
const WORKED: LPt[] = [
  { x: 2, y: 0, c: 0 },
  { x: 1.2, y: 1.2, c: 1 },
  { x: -0.5, y: -1.8, c: 0 },
]

/** The ball {p : ‖p − q‖ ≤ r} drawn as an SVG path: diamond (L1), circle (L2) or square (L∞). */
function ball(s: Scale, q: number[], r: number, m: Metric) {
  if (m === 'L1') return pathOf(s, [[q[0] + r, q[1]], [q[0], q[1] + r], [q[0] - r, q[1]], [q[0], q[1] - r], [q[0] + r, q[1]]]) + 'Z'
  if (m === 'Linf') return pathOf(s, [[q[0] + r, q[1] + r], [q[0] - r, q[1] + r], [q[0] - r, q[1] - r], [q[0] + r, q[1] - r], [q[0] + r, q[1] + r]]) + 'Z'
  const R = Math.max(0, s.x(r) - s.x(0))
  return `M${s.x(q[0]) - R} ${s.y(q[1])}a${R} ${R} 0 1 0 ${2 * R} 0a${R} ${R} 0 1 0 ${-2 * R} 0Z`
}

type S = { pts: LPt[]; q: number[]; k: number; m: Metric; cls: 0 | 1; seed: number; heat: boolean }
const DEF: S = { pts: blobs(3), q: [0.3, 0.4], k: 5, m: 'L2', cls: 1, seed: 3, heat: true }

/** The ballot: one slot per neighbour, nearest first, then a tug-of-war bar whose midline is the decision threshold ½. */
function Ballot({ pts, nb, k }: { pts: LPt[]; nb: Nb[]; k: number }) {
  const W = 270
  const cw = W / k
  const n1 = nb.filter((b) => pts[b.i].c === 1).length
  const n0 = nb.length - n1
  return (
    <svg viewBox={`0 0 ${W} 74`} width="100%" role="img" aria-label={`Ballot: ${n0} blue and ${n1} red votes out of ${k}`} style={{ display: 'block' }}>
      {Array.from({ length: k }, (_, j) => {
        const b = nb[j]
        return (
          <g key={j}>
            <rect x={j * cw + 1.5} y={2} width={cw - 3} height={22} rx={3} fill={b ? COL[pts[b.i].c] : 'none'} fillOpacity={0.85} stroke={b ? 'none' : 'var(--rule)'} strokeDasharray="3 3" style={{ transition: 'fill 200ms' }} />
            {b && k <= 8 && (
              <text x={j * cw + cw / 2} y={17} textAnchor="middle" style={{ font: '500 10px var(--mono)', fill: 'var(--sheet)' }}>
                {fmt(b.d, 2)}
              </text>
            )}
          </g>
        )
      })}
      <rect x={0} y={38} width={W} height={12} rx={3} fill="var(--paper-2)" />
      <rect x={0} y={38} width={(n0 / k) * W} height={12} rx={3} fill="var(--cb)" style={{ transition: 'width 220ms' }} />
      <rect x={W - (n1 / k) * W} y={38} width={(n1 / k) * W} height={12} rx={3} fill="var(--ca)" style={{ transition: 'x 220ms, width 220ms' }} />
      <line x1={W / 2} x2={W / 2} y1={33} y2={55} stroke="var(--ink)" strokeWidth={1.2} />
      <text x={W / 2} y={68} textAnchor="middle" style={small}>
        half of k
      </text>
      <text x={2} y={68} style={{ ...small, fill: 'var(--cb)' }}>
        {n0} blue
      </text>
      <text x={W - 2} y={68} textAnchor="end" style={{ ...small, fill: 'var(--ca)' }}>
        {n1} red
      </text>
    </svg>
  )
}

function ErrorChart({ curve, k }: { curve: { k: number; train: number; loo: number }[]; k: number }) {
  const hi = Math.max(0.2, ...curve.map((c) => c.loo)) * 1.25
  const best = curve.reduce((a, c) => (c.loo < a.loo ? c : a), curve[0])
  const last = curve[curve.length - 1]
  return (
    <Plot dom={[1, curve.length, 0, hi]} aspect={2} maxH={140} label="Training and leave-one-out error for each k" xlabel="neighbours k" ylabel="error">
      {(s) => (
        <>
          <line x1={s.x(k)} x2={s.x(k)} y1={s.y(0)} y2={s.y(hi)} stroke="var(--ce)" strokeDasharray="3 3" />
          <path d={pathOf(s, curve.map((c) => [c.k, c.train]))} fill="none" stroke="var(--ink-3)" strokeWidth={1.2} strokeDasharray="4 3" />
          <path d={pathOf(s, curve.map((c) => [c.k, c.loo]))} fill="none" stroke="var(--cd)" strokeWidth={1.6} />
          <circle cx={s.x(best.k)} cy={s.y(best.loo)} r={6} fill="none" stroke="var(--cd)" />
          <circle cx={s.x(Math.min(k, last.k))} cy={s.y(curve[Math.min(k, last.k) - 1].loo)} r={3.5} fill="var(--cd)" />
          <text x={s.x(1) + 4} y={s.y(curve[0].train) - 5} style={small}>
            train
          </text>
          <text x={s.x(last.k) - 3} y={s.y(last.loo) - 6} textAnchor="end" style={{ ...small, fill: 'var(--cd)' }}>
            leave-one-out
          </text>
        </>
      )}
    </Plot>
  )
}

export function KnnFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S>('knn', DEF)
  const [grow, setGrow] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const { pts, q, m } = st
  const k = Math.max(1, Math.min(st.k, pts.length || 1))
  const res = predict(pts, q, k, m)
  const rad = res.nb.length ? res.nb[res.nb.length - 1].d : 0
  const key = `${k}|${m}|${pts.map((p) => `${p.x},${p.y},${p.c}`).join(';')}`
  const boundary = useMemo(() => contours((x, y) => predict(pts, [x, y], k, m).pred, [-3, 3, -3, 3], [0.5], 90)[0].segs, [key]) // eslint-disable-line react-hooks/exhaustive-deps
  const curve = useMemo(() => (pts.length > 2 ? errorCurve(pts, Math.min(15, pts.length - 1), m) : []), [key]) // eslint-disable-line react-hooks/exhaustive-deps
  const here = curve[k - 1]
  // While the ball grows, only the neighbours it has reached so far have voted.
  const r = grow === null ? rad : Math.min(grow, rad)
  const nb = grow === null ? res.nb : res.nb.filter((b) => b.d <= r + 1e-9)
  const n1 = nb.filter((b) => pts[b.i].c === 1).length
  const done = nb.length === res.nb.length
  const [qx, qy, rs] = useGlide([q[0], q[1], r], 0.25)
  const tick = () => {
    if (grow === null || grow >= rad) return (setPlaying(false), setGrow(null))
    setGrow((g) => Math.min(rad, (g ?? 0) + 0.025))
  }
  useLoop(tick, playing, 60)
  const nextCapture = () => {
    const nxt = res.nb.find((b) => b.d > (grow ?? -1) + 1e-9)
    setPlaying(false)
    setGrow(!nxt || grow === null ? (grow === null ? 0 : null) : nxt.d)
  }
  const inside = new Set(nb.map((b) => b.i))
  return (
    <Figure
      no={no}
      title="k-nearest neighbours: grow the ball, count the votes"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setGrow(null), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\hat p(\\text{red}\\mid\\mathbf q) = \\frac{\\ca{${n1}}}{${k}} = \\cd{${fmt(n1 / k)}}${done ? `\\;\\Rightarrow\\;\\hat y = \\text{${NAME[res.pred]}}` : ''}`, true),
            }}
          />
          <Ballot pts={pts} nb={nb} k={k} />
          <Slider label="k\ \text{(neighbours that vote)}" value={st.k} min={1} max={15} step={1} digits={0} color="var(--ce)" onChange={(v) => (setGrow(null), set((s) => ({ ...s, k: Math.round(v) })))} />
          <Seg value={m} label="Distance" options={METRICS} onChange={(v) => (setGrow(null), set((s) => ({ ...s, m: v })))} />
          <Readout
            rows={[
              [<Key c="ce" name="Radius of the ball">{'r = d_{(k)}'}</Key>, fmt(rad, 3)],
              ['Training error', here ? `${fmt(here.train * 100, 0)}%` : 'n/a'],
              [<span key="l" className="c-d">Leave-one-out error</span>, here ? `${fmt(here.loo * 100, 0)}%` : 'n/a'],
            ]}
          />
          {curve.length > 1 && <ErrorChart curve={curve} k={k} />}
          <Toggle checked={st.heat} onChange={(b) => set((s) => ({ ...s, heat: b }))}>
            Shade <M>{'\\hat p'}</M> everywhere
          </Toggle>
          <div className="hint">
            Play grows the violet <M>{`L_${MTEX[m]}`}</M> ball from the query until it holds <M>k</M> points. The ring on the error chart marks the <M>k</M> with the lowest leave-one-out error.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && (grow === null || grow >= rad) && setGrow(0), setPlaying(p))} onStep={nextCapture} stepLabel="Next neighbour" onReset={() => (setPlaying(false), setGrow(null))} counter={`${nb.length} of ${k} inside`} />
          <span>Click adds</span>
          <Seg value={st.cls} label="Class to add" options={[{ v: 0 as 0 | 1, l: 'Blue' }, { v: 1 as 0 | 1, l: 'Red' }]} onChange={(cls) => set((s) => ({ ...s, cls }))} />
          <button className="btn ghost" onClick={() => (setGrow(null), set((s) => ({ ...s, seed: s.seed + 1, pts: blobs(s.seed + 1) })))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
          <button className="btn ghost" onClick={() => (setGrow(null), set((s) => ({ ...s, pts: WORKED, q: [0, 0], k: 1 })))}>
            Worked example
          </button>
          <button className="btn ghost" onClick={() => (setGrow(null), set((s) => ({ ...s, pts: [] })))}>
            <Icon name="trash" size={13} /> Clear
          </button>
        </>
      }
    >
      <Plot
        dom={[-3, 3, -3, 3]}
        equal
        maxH={470}
        label="Labelled points, a draggable query and its k nearest neighbours"
        xlabel="x₁"
        ylabel="x₂"
        heat={st.heat ? { key, f: (x, y) => predict(pts, [x, y], k, m).frac, colors: ['--cb', '--ca', '--paper'], alpha: 0.3 } : undefined}
        onBackground={(x, y) => pts.length < 80 && (setGrow(null), set((s) => ({ ...s, pts: [...s.pts, { x: r2(x), y: r2(y), c: s.cls }] })))}
      >
        {(s) => (
          <>
            <path d={segPath(s, boundary)} stroke="var(--ink)" strokeWidth={1.4} fill="none" strokeLinecap="round" />
            <path d={ball(s, [qx, qy], 1, m)} fill="none" stroke="var(--ink-3)" strokeWidth={1} strokeDasharray="2 4" />
            <text x={s.x(qx)} y={s.y(qy + 1) - 5} textAnchor="middle" style={small}>
              unit ball
            </text>
            {rs > 0 && <path d={ball(s, [qx, qy], rs, m)} fill="color-mix(in oklab, var(--ce) 12%, transparent)" stroke="var(--ce)" strokeWidth={1.4} />}
            {nb.map((b) => (
              <line key={'n' + b.i} x1={s.x(qx)} y1={s.y(qy)} x2={s.x(pts[b.i].x)} y2={s.y(pts[b.i].y)} stroke={COL[pts[b.i].c]} strokeWidth={1.3} />
            ))}
            {pts.map((p, i) => {
              const on = inside.has(i)
              const px = s.x(p.x)
              const py = s.y(p.y)
              const st2 = { stroke: on ? 'var(--ink)' : 'var(--sheet)', strokeWidth: on ? 2 : 1, transition: 'stroke 150ms' }
              return (
                <g key={i} style={{ cursor: 'pointer' }} onClick={() => (setGrow(null), set((o) => ({ ...o, pts: o.pts.filter((_, j) => j !== i) })))}>
                  {p.c ? <circle cx={px} cy={py} r={5.5} fill={COL[1]} style={st2} /> : <rect x={px - 5} y={py - 5} width={10} height={10} rx={1.5} fill={COL[0]} style={st2} />}
                </g>
              )
            })}
            <text x={s.x(q[0]) + 11} y={s.y(q[1]) - 9} style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ink)' }}>
              q
            </text>
            <Handle s={s} x={q[0]} y={q[1]} shape="diamond" color="var(--ink)" label="Query point q" onMove={(x, y) => (setGrow(null), set((o) => ({ ...o, q: [r2(x), r2(y)] })))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

const DIMS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
const NPTS = 300
const BINS = 25

export function CurseFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('knn-curse', { d: 2, seed: 11 })
  const [playing, setPlaying] = useState(false)
  const c = useMemo(() => concentration(st.d, NPTS, st.seed), [st.d, st.seed])
  const ratios = useMemo(() => DIMS.map((d) => concentration(d, NPTS, st.seed).ratio), [st.seed])
  const hist = Array(BINS).fill(0)
  for (const x of c.dists) hist[Math.min(BINS - 1, Math.floor((x / c.max) * BINS))]++
  // The histogram morphs between dimensions instead of jumping.
  const g = useGlide([...hist, c.ratio, Math.max(...hist) * 1.2], 0.5, 600)
  const H = g.slice(0, BINS)
  const ratio = g[BINS]
  const top = Math.max(1, g[BINS + 1])
  const di = DIMS.indexOf(st.d)
  useLoop(() => (di >= DIMS.length - 1 ? setPlaying(false) : set((s) => ({ ...s, d: DIMS[Math.min(DIMS.length - 1, DIMS.indexOf(s.d) + 1)] }))), playing, 1.1)
  return (
    <Figure
      no={no}
      title="Distance concentration: nearest and farthest converge"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\frac{\\cd{d_{\\min}}}{d_{\\max}} = \\frac{\\cd{${fmt(c.min, 2)}}}{${fmt(c.max, 2)}} = ${fmt(c.ratio, 3)}`, true) }} />
          <Readout
            rows={[
              ['Dimension d', st.d],
              [<M key="m">{'\\text{mean } D^2 \\;\\; (\\text{theory } d/6)'}</M>, `${fmt(c.mean2, 2)} (${fmt(st.d / 6, 2)})`],
              [<M key="s">{'\\text{sd}(D^2)/\\text{mean}'}</M>, fmt(c.spread, 3)],
              [<M key="t">{'\\text{theory } \\sqrt{1.4/d}'}</M>, fmt(spreadTheory(st.d), 3)],
            ]}
          />
          <div className="hint">
            Each run draws {NPTS} points and one query uniformly in the cube <M>{'[0,1]^d'}</M>, and plots every distance divided by the farthest one. The theory also averages over random queries, so
            one fixed query gives a slightly smaller value, close to <M>{'\\sqrt{1.2/d}'}</M>, however large <M>d</M> is.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && di >= DIMS.length - 1 && set((s) => ({ ...s, d: 1 })), setPlaying(p))} onReset={() => (setPlaying(false), set((s) => ({ ...s, d: 1 })))} counter={`d = ${st.d}`} />
          <Seg value={st.d} label="Dimension" options={DIMS.map((d) => ({ v: d, l: String(d) }))} onChange={(d) => (setPlaying(false), set((s) => ({ ...s, d })))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> Resample
          </button>
        </>
      }
    >
      <Plot dom={[0, 1.04, 0, top]} aspect={2.2} maxH={250} label="Histogram of distances from the query, scaled by the farthest" xlabel="distance ÷ farthest" ylabel="count" grid={false}>
        {(s) => (
          <>
            <rect x={s.x(0)} y={s.y(top)} width={Math.max(0, s.x(ratio) - s.x(0))} height={s.y(0) - s.y(top)} fill="color-mix(in oklab, var(--cd) 7%, transparent)" />
            {H.map((h, i) => (
              <rect key={i} x={s.x(i / BINS) + 1} y={s.y(h)} width={Math.max(0, s.x(1 / BINS) - s.x(0) - 2)} height={Math.max(0, s.y(0) - s.y(h))} rx={1.5} fill="var(--cb)" fillOpacity={0.7} />
            ))}
            <line x1={s.x(ratio)} x2={s.x(ratio)} y1={s.y(0)} y2={s.y(top)} stroke="var(--cd)" strokeWidth={1.6} />
            <text x={s.x(ratio) + (ratio > 0.75 ? -6 : 6)} y={s.y(top) + 15} textAnchor={ratio > 0.75 ? 'end' : 'start'} style={{ font: '12px var(--sans)', fill: 'var(--cd)' }}>
              nearest
            </text>
            <line x1={s.x(1)} x2={s.x(1)} y1={s.y(0)} y2={s.y(top)} stroke="var(--ink-3)" strokeWidth={1} strokeDasharray="3 3" />
            <text x={s.x(1) - 5} y={s.y(top) + 30} textAnchor="end" style={small}>
              farthest
            </text>
          </>
        )}
      </Plot>
      <div style={{ marginTop: 10, fontSize: 13, color: 'var(--ink-2)' }}>
        <M>{'d_{\\min}/d_{\\max}'}</M> for every dimension (current one in green). Near 0: the nearest point is much closer than the rest. Near 1: everything is equally far.
      </div>
      <BarChart values={ratios} labels={DIMS.map(String)} colors={DIMS.map((d) => (d === st.d ? 'var(--cd)' : 'var(--ink-4)'))} max={1} height={160} ariaLabel="Ratio of nearest to farthest distance for each dimension" />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <KnnFigure />
    <CurseFigure />
  </>
)

export default function Knn() {
  return (
    <>
      <Question>To label something new, can you simply copy the labels of the most similar examples you have already seen?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          k-nearest neighbours (kNN) is the laziest classifier there is. It does no training at all: it just stores the labelled examples. To classify a new point, the <em>query</em>, it finds the{' '}
          <M>k</M> stored points closest to it and lets them vote.
        </p>
        <p>
          Two choices decide everything. <strong>How many neighbours</strong> vote (<M>k</M>), and <strong>what “close” means</strong> (the distance). Small <M>k</M> trusts the single nearest
          example, noise included. Large <M>k</M> averages over a wide area and blurs fine detail.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Each data set has a lone red point sitting inside blue territory. With <M>{'k = 1'}</M>, what will the shading look like around it?
          </>
        }
        answer={0}
        why="With k = 1 only the single nearest point votes. Close to the red point, that is the red point itself, so a small red patch appears around it."
        options={['A small red island around it', 'Still blue: one point cannot outvote its neighbours', 'The whole plane turns red']}
        reveal="Set k = 1 and look for red islands inside blue areas. Then raise k to 7 and watch them disappear."
      />
      <KnnFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          We have <M>n</M> labelled points <M>{'(\\cb{\\vx_i}, y_i)'}</M>, where <M>{'\\cb{\\vx_i}'}</M> is a point in the plane and the label <M>{'y_i'}</M> is red or blue. The query is{' '}
          <M>{'\\mathbf q'}</M>. First measure the distance from the query to every point using a <Term t="norm">norm</Term> of the difference:
        </p>
        <MB>{'d_i = \\|\\mathbf q - \\cb{\\vx_i}\\|_p'}</MB>
        <p>
          Sort the distances and keep the <M>k</M> smallest. Call that set of indices <M>{'N_k(\\mathbf q)'}</M>, the neighbourhood. The prediction is the share of red labels in it:
        </p>
        <MB>{'\\hat p(\\text{red}\\mid\\mathbf q) = \\frac{1}{k}\\sum_{i\\in N_k(\\mathbf q)} [\\,y_i = \\text{red}\\,], \\qquad \\hat y = \\text{red if } \\hat p > \\tfrac12'}</MB>
        <p>
          In words: count the red neighbours, divide by <M>k</M>, and predict red if more than half are red. The bracket <M>{'[\\,\\cdot\\,]'}</M> is 1 when the statement inside is true and 0
          otherwise. The shading in Figure 1 is <M>{'\\hat p'}</M> at every location; the black curve is where the vote flips.
        </p>
        <p>The subscript <M>p</M> picks the distance. For a difference <M>{'\\vv = (v_1, v_2)'}</M>:</p>
        <MB>{'\\|\\vv\\|_1 = |v_1| + |v_2|, \\qquad \\|\\vv\\|_2 = \\sqrt{v_1^2 + v_2^2}, \\qquad \\|\\vv\\|_\\infty = \\max(|v_1|, |v_2|)'}</MB>
        <p>
          <M>{'L_1'}</M> is the city-block distance (walk along the grid), <M>{'L_2'}</M> is the straight-line ruler distance, and <M>{'L_\\infty'}</M> counts only the larger of the two gaps. The{' '}
          <strong>unit ball</strong>, all points within distance 1, makes the difference visible: a diamond, a circle and a square. The neighbourhood is that shape scaled up until it holds exactly{' '}
          <M>k</M> points. Press Play in Figure 1 to watch the ball grow and swallow neighbours one at a time, then switch the metric and watch its shape, and sometimes the vote, change.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Press <b>Worked example</b> in Figure 1. The query is <M>{'\\mathbf q = (0, 0)'}</M> and there are three points: <span className="c-b">A = (2, 0) blue</span>,{' '}
            <span className="c-a">B = (1.2, 1.2) red</span> and <span className="c-b">C = (−0.5, −1.8) blue</span>. Each distance is the norm of the point itself, since <M>{'\\mathbf q'}</M> is the origin.
          </p>
          <MB>{'\\begin{array}{lccc} & L_1 & L_2 & L_\\infty \\\\ \\hline \\cb{A} & 2 + 0 = 2 & \\sqrt{4} = 2 & 2 \\\\ \\ca{B} & 1.2 + 1.2 = 2.4 & \\sqrt{2.88} \\approx 1.697 & 1.2 \\\\ \\cb{C} & 0.5 + 1.8 = 2.3 & \\sqrt{3.49} \\approx 1.868 & 1.8 \\end{array}'}</MB>
          <ol>
            <li>
              <M>{'k = 1'}</M> with <M>{'L_2'}</M>: the smallest entry is B at 1.697, so predict <span className="c-a">red</span>.
            </li>
            <li>
              <M>{'k = 1'}</M> with <M>{'L_1'}</M>: now A wins with 2, so predict <span className="c-b">blue</span>. Same data, same query, different answer.
            </li>
            <li>
              <M>{'k = 1'}</M> with <M>{'L_\\infty'}</M>: B wins with 1.2, so <span className="c-a">red</span> again.
            </li>
            <li>
              <M>{'k = 3'}</M>: all three vote under every metric, 2 blue against 1 red, so <M>{'\\hat p(\\text{red}) = 1/3'}</M> and the prediction is <span className="c-b">blue</span>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Check each case in the figure: the ballot slots show the distances in this table, nearest first, and the violet radius equals the k-th one.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why k = 1 draws straight borders">
        <p>
          With <M>{'k = 1'}</M> and the <M>{'L_2'}</M> distance, the black boundary in Figure 1 is made of straight segments. Here is why. Take one red point <M>{'\\mathbf a'}</M> and one blue point{' '}
          <M>{'\\mathbf b'}</M>. The border between their territories is where the query is equally far from both.
        </p>
        <Steps
          rows={[
            ['\\|\\mathbf q - \\mathbf a\\|^2 = \\|\\mathbf q - \\mathbf b\\|^2', 'Equal distances. Squaring both sides is safe because distances are never negative.'],
            ['\\mathbf q\\cdot\\mathbf q - 2\\,\\mathbf q\\cdot\\mathbf a + \\mathbf a\\cdot\\mathbf a = \\mathbf q\\cdot\\mathbf q - 2\\,\\mathbf q\\cdot\\mathbf b + \\mathbf b\\cdot\\mathbf b', 'A squared length is a vector dotted with itself; expand like (x − y)².'],
            ['2\\,\\mathbf q\\cdot(\\mathbf b - \\mathbf a) = \\mathbf b\\cdot\\mathbf b - \\mathbf a\\cdot\\mathbf a', 'q·q appears on both sides and cancels. Move the terms containing q to the left.'],
            ['\\mathbf b\\cdot\\mathbf b - \\mathbf a\\cdot\\mathbf a = (\\mathbf b - \\mathbf a)\\cdot(\\mathbf b + \\mathbf a)', 'Difference of squares, which works for dot products too (the cross terms a·b and b·a cancel).'],
            ['(\\mathbf q - \\mathbf m)\\cdot(\\mathbf b - \\mathbf a) = 0, \\quad \\mathbf m = \\tfrac12(\\mathbf a + \\mathbf b)', 'Divide by 2 and collect. A zero dot product means q − m is perpendicular to b − a.'],
          ]}
        />
        <p>
          The last line describes a straight line through the midpoint <M>{'\\mathbf m'}</M>, perpendicular to the segment joining the two points: the <em>perpendicular bisector</em>. The{' '}
          <M>{'k = 1'}</M> boundary is stitched together from pieces of these bisectors, one for each red-blue pair of neighbours. With <M>{'L_1'}</M> or <M>{'L_\\infty'}</M> the “equal distance”
          set bends, so the borders gain corners.
        </p>
        <Deeper title="Voronoi cells, and choosing k honestly">
          <p>
            Every point owns the region of the plane closer to it than to any other point. These regions are <em>Voronoi cells</em>, and <M>{'k = 1'}</M> colours each cell with its owner’s
            label. That is why one mislabelled point carves out its own island.
          </p>
          <p>
            It also explains a trap. Classify each training point with <M>{'k = 1'}</M> and its nearest neighbour is itself, so training error is always 0% (the grey dashed curve). The honest
            test is <strong>leave-one-out</strong>: hide each point in turn and let the others vote. The green curve usually dips at a middle <M>k</M>, which is the value to choose. Very large{' '}
            <M>k</M> drifts back up because distant points from the wrong blob start to outvote nearby ones.
          </p>
        </Deeper>
      </Section>

      <Section id="curse" no="§5" title="The curse of dimensionality">
        <p>
          kNN assumes that a query’s nearest neighbours are much nearer than a random point. In two dimensions that holds. With hundreds of features that vary independently of each other it quietly
          breaks: every point ends up roughly the same distance away.
        </p>
        <p>
          Figure 2 measures this. It scatters 300 points at random in a cube with <M>d</M> dimensions and records the distance from one random query to each. Watch the ratio of nearest to farthest as{' '}
          <M>d</M> grows.
        </p>
        <CurseFigure no="2" />
        <p>
          The squared distance <M>{'D^2 = \\sum_{j=1}^{d}(x_j - q_j)^2'}</M> is a sum of <M>d</M> independent terms, one per feature. Its typical size grows like <M>d</M>, but its spread grows only like{' '}
          <M>{'\\sqrt d'}</M>. For points spread uniformly in the unit cube:
        </p>
        <MB>{'\\frac{\\text{sd}(D^2)}{\\text{mean}(D^2)} = \\sqrt{\\frac{1.4}{d}}'}</MB>
        <p>
          Read it as: the wobble of squared distances, compared with their size, shrinks like one over root <M>d</M>. At <M>{'d = 100'}</M> it is about 0.12, so nearly every point sits within a
          margin of 12% around the typical distance. The measured value in the readout uses one fixed query, so it comes out slightly lower, near <M>{'\\sqrt{1.2/d}'}</M>.
        </p>
        <Deeper title="Deriving the 1/√d law">
          <p>
            Here <M>{'\\E[\\cdot]'}</M> means the long-run average over many random draws, and the variance <M>{'\\text{Var}'}</M> is the average squared distance from that mean. Write one term
            as <M>{'t = (x_j - q_j)^2'}</M>, with <M>{'x_j'}</M> and <M>{'q_j'}</M> independent and uniform on <M>{'[0, 1]'}</M>.
          </p>
          <Steps
            rows={[
              ['\\E[t] = \\text{Var}(x_j) + \\text{Var}(q_j) = \\tfrac{1}{12} + \\tfrac{1}{12} = \\tfrac16', 'x_j − q_j has mean 0, so the mean of its square is its variance. Variances of independent variables add, and a uniform on [0, 1] has variance 1/12.'],
              ['\\E[(x_j - q_j)^4] = 2\\int_0^1 u^4(1 - u)\\,du = 2\\left(\\tfrac15 - \\tfrac16\\right) = \\tfrac{1}{15}', 'The difference u = x_j − q_j has a triangle-shaped density 1 − |u| on [−1, 1]; the factor 2 covers both halves.'],
              ['\\text{Var}(t) = \\E[t^2] - \\E[t]^2 = \\tfrac{1}{15} - \\tfrac{1}{36} = \\tfrac{7}{180}', 'Variance is the mean of the square minus the square of the mean; t² is the fourth power above.'],
              ['\\E[D^2] = \\tfrac{d}{6}, \\qquad \\text{sd}(D^2) = \\sqrt{\\tfrac{7d}{180}}', 'D² adds d independent copies of t: means add and variances add. sd is the square root of the variance.'],
              ['\\frac{\\text{sd}(D^2)}{\\E[D^2]} = \\frac{6}{d}\\sqrt{\\frac{7d}{180}} = \\sqrt{\\frac{36\\cdot 7}{180\\,d}} = \\sqrt{\\frac{1.4}{d}}', 'Divide, then move everything under one square root.'],
            ]}
          />
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Search and recommendation.</strong> Vector databases store embeddings and answer “find the most similar items” with approximate nearest-neighbour search, usually under cosine
            distance. Retrieval for language models works this way.
          </p>
          <p>
            <strong>Learned features beat raw ones.</strong> kNN on raw photo pixels is weak, because two photos of the same thing can differ at almost every pixel. kNN on a network’s embeddings is strong: the network maps data to a space
            where distance means similarity.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Anomaly detection and imputation.</strong> A point whose k-th neighbour is far away is unusual. Missing values are often filled with the average of a record’s nearest neighbours.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Not scaling features.</strong> If income is in dollars and age in years, a $1,000 gap swamps a 40-year gap. Standardize each feature before measuring distance.
            </>,
            <>
              <strong>Choosing k by training accuracy.</strong> At <M>{'k = 1'}</M> every training point is its own nearest neighbour, so training accuracy is 100% and tells you nothing. Use
              leave-one-out or a held-out set.
            </>,
            <>
              <strong>Using an even k with two classes.</strong> Votes can tie. Pick an odd <M>k</M> or state a tie rule (here: the single nearest neighbour decides).
            </>,
            <>
              <strong>Thinking “no training” means cheap.</strong> Done simply, every prediction measures the distance to all <M>n</M> stored points. Tree indexes and approximate search avoid most of that work, but the data must still be stored and searched.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="l1"
          prompt={
            <>
              What is the <M>{'L_1'}</M> distance between <M>{'(1, 4)'}</M> and <M>{'(3, 1)'}</M>?
            </>
          }
          answer={5}
          tol={0}
          hint="Take the absolute difference in each coordinate, then add them."
          solution={<M>{'|1 - 3| + |4 - 1| = 2 + 3 = 5'}</M>}
        />
        <NumQ
          id="spread"
          prompt={
            <>
              Using <M>{'\\sqrt{1.4/d}'}</M>, what is the relative spread of squared distances in <M>{'d = 100'}</M> dimensions? Give three decimals.
            </>
          }
          answer={0.1183}
          tol={0.02}
          hint="Divide 1.4 by 100, then take the square root."
          solution={
            <>
              <M>{'\\sqrt{0.014} \\approx 0.118'}</M>. Select <M>{'d = 100'}</M> in Figure 2 and compare it with the measured value.
            </>
          }
        />
        <MCQ
          id="k1train"
          prompt="You fit kNN with k = 1 and then measure accuracy on the same training points. What do you get?"
          choices={[
            { t: '100%, unless identical points disagree', ok: true, why: 'Each training point finds itself at distance 0 and copies its own label. (Exact duplicates with different labels are the only exception.) This is why training accuracy cannot choose k.' },
            { t: 'About the same as on new data', why: 'New points do not have a copy of themselves in the data set, so they can land in a noisy island and be misclassified.' },
            { t: 'About 50% for two classes', why: 'That would be guessing. kNN at k = 1 is the opposite: it memorizes the training set perfectly.' },
          ]}
        />
        <MCQ
          id="scale"
          prompt={
            <>
              You change feature <M>{'x_1'}</M> from kilometres to metres (multiply by 1000) and leave <M>{'x_2'}</M> alone. What happens to kNN with <M>{'L_2'}</M> distance?
            </>
          }
          choices={[
            { t: 'Nothing: kNN does not care about units', why: 'Distance adds squared coordinate gaps, so a feature measured in bigger numbers contributes far more.' },
            { t: 'Neighbours are now chosen almost entirely by x₁', ok: true, why: 'Gaps in x₁ are now 1000 times larger, so they dominate the sum of squares and x₂ is effectively ignored. Standardizing features prevents this.' },
            { t: 'Neighbours are now chosen almost entirely by x₂', why: 'It is the inflated feature, x₁, that dominates, not the unchanged one.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        kNN uses distance to copy labels. k-means uses the same distances with no labels at all: it invents groups by repeatedly assigning each point to its nearest centre.
      </Callout>
    </>
  )
}
