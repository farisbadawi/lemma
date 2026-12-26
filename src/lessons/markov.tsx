import { useMemo, useRef, useState } from 'react'
import { metropolisStep, setRowEntry, stationary, stepDist, targetMean, targetPdf, targetUnnorm, tv, type MHStep, type Mat } from '../math/markov'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Figure 1: a three-state weather chain ---------- */

const NAMES = ['Sunny', 'Cloudy', 'Rainy']
const ABBR = ['S', 'C', 'R']
const COL = ['var(--cc)', 'var(--ink-3)', 'var(--cb)']
const NODES = [
  { x: 220, y: 78 },
  { x: 92, y: 228 },
  { x: 348, y: 228 },
]
const CEN = { x: 220, y: 178 }
const P0: Mat = [
  [0.7, 0.2, 0.1],
  [0.3, 0.4, 0.3],
  [0.2, 0.4, 0.4],
]
const STARTS: Record<string, number[]> = { S: [1, 0, 0], C: [0, 1, 0], R: [0, 0, 1], even: [1 / 3, 1 / 3, 1 / 3] }
const rad = (p: number) => 15 + 27 * Math.sqrt(Math.max(0, p))
const LABEL = { font: '500 11px var(--mono)', paintOrder: 'stroke' as const, stroke: 'var(--sheet)', strokeWidth: 3.5, strokeLinejoin: 'round' as const }

type V = { x: number; y: number }
const sub = (a: V, b: V) => ({ x: a.x - b.x, y: a.y - b.y })
const unit = (v: V) => {
  const L = Math.hypot(v.x, v.y) || 1
  return { x: v.x / L, y: v.y / L }
}
const along = (a: V, u: V, d: number) => ({ x: a.x + u.x * d, y: a.y + u.y * d })
const rot = (u: V, t: number) => ({ x: u.x * Math.cos(t) - u.y * Math.sin(t), y: u.x * Math.sin(t) + u.y * Math.cos(t) })
const head = (tip: V, u: V, s = 7) => `M${tip.x} ${tip.y}L${tip.x - u.x * s - u.y * s * 0.5} ${tip.y - u.y * s + u.x * s * 0.5}L${tip.x - u.x * s + u.y * s * 0.5} ${tip.y - u.y * s - u.x * s * 0.5}Z`

/** Curved arrow i → j (bends to its right, so i → j and j → i never overlap), or a loop when i = j. */
function Edge({ i, j, P, p, r }: { i: number; j: number; P: Mat; p: number[]; r: number[] }) {
  const a = NODES[i]
  const flow = p[i] * P[i][j]
  const w = 0.7 + 10 * flow
  const col = COL[i]
  if (i === j) {
    const d = unit(sub(a, CEN))
    const s = along(a, rot(d, -0.5), r[i])
    const e = along(a, rot(d, 0.5), r[i] + 3)
    const c1 = along(a, rot(d, -0.75), r[i] + 38)
    const c2 = along(a, rot(d, 0.75), r[i] + 38)
    const u = unit(sub(e, c2))
    const lab = along(a, d, r[i] + 36)
    return (
      <g>
        <path d={`M${s.x} ${s.y}C${c1.x} ${c1.y} ${c2.x} ${c2.y} ${e.x} ${e.y}`} fill="none" stroke={col} strokeOpacity={0.55} strokeWidth={w} />
        <path d={head(e, u, 6 + w * 0.6)} fill={col} />
        <text x={lab.x} y={lab.y + 4} textAnchor="middle" style={{ ...LABEL, fill: 'var(--ink-2)' }}>
          {P[i][j].toFixed(2)}
        </text>
      </g>
    )
  }
  const b = NODES[j]
  const dir = unit(sub(b, a))
  const n = { x: dir.y, y: -dir.x }
  const c = { x: (a.x + b.x) / 2 + n.x * 30, y: (a.y + b.y) / 2 + n.y * 30 }
  const s = along(a, unit(sub(c, a)), r[i] + 2)
  const e = along(b, unit(sub(c, b)), r[j] + 3)
  const u = unit(sub(e, c))
  const mid = { x: 0.25 * s.x + 0.5 * c.x + 0.25 * e.x + n.x * 10, y: 0.25 * s.y + 0.5 * c.y + 0.25 * e.y + n.y * 10 }
  return (
    <g>
      <path d={`M${s.x} ${s.y}Q${c.x} ${c.y} ${e.x} ${e.y}`} fill="none" stroke={col} strokeOpacity={0.55} strokeWidth={w} />
      <path d={head(e, u, 6 + w * 0.6)} fill={col} />
      <text x={mid.x} y={mid.y + 4} textAnchor="middle" style={{ ...LABEL, fill: 'var(--ink-2)' }}>
        {P[i][j].toFixed(2)}
      </text>
    </g>
  )
}

function Bars({ p, pi }: { p: number[]; pi: number[] | null }) {
  const H = 120
  const base = 132
  return (
    <svg viewBox="0 0 240 160" width="100%" role="img" aria-label="Current distribution as bars, stationary distribution as green marks" style={{ display: 'block', maxHeight: 200 }}>
      {p.map((v, i) => {
        const x = 20 + i * 72
        return (
          <g key={i}>
            <rect x={x} y={base - v * H} width={52} height={v * H} rx={2} fill={COL[i]} fillOpacity={0.75} />
            <text x={x + 26} y={base - v * H - 5} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ink)' }}>
              {v.toFixed(2)}
            </text>
            {pi && (
              <>
                <line x1={x - 6} x2={x + 58} y1={base - pi[i] * H} y2={base - pi[i] * H} stroke="var(--cd)" strokeWidth={2} strokeDasharray="5 3" />
                {i === 2 && (
                  <text x={x + 60} y={base - pi[i] * H + 4} style={{ font: 'italic 13px var(--serif)', fill: 'var(--cd)' }}>
                    π
                  </text>
                )}
              </>
            )}
            <text x={x + 26} y={base + 16} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
              {NAMES[i]}
            </text>
          </g>
        )
      })}
      <line x1={10} x2={234} y1={base} y2={base} stroke="var(--rule)" />
    </svg>
  )
}

export function ChainFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('markov-fig1', { P: P0, start: 'S', row: 0 })
  const [hist, setHist] = useState<number[][]>(() => [STARTS[st.start] ?? STARTS.S])
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const P = st.P
  const pi = useMemo(() => stationary(P), [P])
  const p = hist[hist.length - 1]
  const t = hist.length - 1
  const gp = useGlide(p, 0.0005, 420)
  const r = gp.map(rad)
  const next = stepDist(p, P)
  const restart = (start = st.start) => (setPlaying(false), setHist([STARTS[start] ?? STARTS.S]))
  const step = () => setHist((h) => (h.length > 400 ? h : [...h, stepDist(h[h.length - 1], P)]))
  useLoop(step, playing, speed)
  const d = pi ? tv(p, pi) : NaN
  const row = st.row
  const T = Math.max(10, t)
  return (
    <Figure
      no={no}
      title="Probability flowing around a weather chain"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false), setHist([STARTS.S]))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}p_{${t + 1}}(\\text{S}) &= \\textstyle\\sum_i p_{${t}}(i)\\,P_{i,\\text{S}}\\\\ &= ${p.map((v, i) => `${fmt(v, 2)}\\cdot${fmt(P[i][0], 2)}`).join(' + ')}\\\\ &= \\cd{${fmt(next[0], 3)}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Seg value={st.start} label="Start in" options={[{ v: 'S', l: 'Sunny' }, { v: 'C', l: 'Cloudy' }, { v: 'R', l: 'Rainy' }, { v: 'even', l: 'Even' }]} onChange={(v) => (set((s) => ({ ...s, start: v })), restart(v))} />
          <div>
            <div style={{ fontSize: 12, color: 'var(--ink-3)', marginBottom: 6 }}>Edit the transition row leaving one state</div>
            <Seg value={row} label="Edit row" options={NAMES.map((l, v) => ({ v, l }))} onChange={(v) => set((s) => ({ ...s, row: v }))} />
          </div>
          {[0, 1, 2].map((j) => (
            <Slider
              key={j}
              label={`P_{\\text{${ABBR[row]}}\\to\\text{${ABBR[j]}}}`}
              value={P[row][j]}
              min={0}
              max={1}
              step={0.01}
              color={COL[row]}
              onChange={(v) => (set((s) => ({ ...s, P: setRowEntry(s.P, row, j, v) })), setHist((h) => [h[0]]))}
            />
          ))}
          <MatrixView A={P} rows={ABBR} cols={ABBR} cell={46} color="var(--ce)" highlight={(i) => i === row} label={<M>{'P \\text{ (rows sum to 1)}'}</M>} />
          <Readout
            rows={[
              [<Key c="cd" name="Long-run share of time">{'\\pi'}</Key>, pi ? pi.map((v) => fmt(v, 3)).join(', ') : 'none'],
              ['Distance to π', isNaN(d) ? 'n/a' : d < 1e-4 ? '< 0.0001' : fmt(d, 4)],
            ]}
          />
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => restart()} speed={speed} onSpeed={setSpeed} counter={`t = ${t}`} />}
    >
      <svg viewBox="0 0 440 300" width="100%" role="img" aria-label="Three-state chain; node area is the current probability, arrow width is the probability flowing along it this step" style={{ display: 'block', maxHeight: 330 }}>
        {[0, 1, 2].map((i) => [0, 1, 2].map((j) => <Edge key={`${i}${j}`} i={i} j={j} P={P} p={gp} r={r} />))}
        {NODES.map((nd, i) => (
          <g
            key={i}
            role="button"
            tabIndex={0}
            aria-label={`Start in ${NAMES[i]}`}
            style={{ cursor: 'pointer' }}
            onClick={() => (set((s) => ({ ...s, start: ABBR[i] })), restart(ABBR[i]))}
            onKeyDown={(e) => e.key === 'Enter' && (set((s) => ({ ...s, start: ABBR[i] })), restart(ABBR[i]))}
          >
            <circle cx={nd.x} cy={nd.y} r={r[i]} fill={`color-mix(in oklab, ${COL[i]} 28%, var(--sheet))`} stroke={COL[i]} strokeWidth={1.6} />
            <text x={nd.x} y={nd.y + 4} textAnchor="middle" style={{ font: '600 11.5px var(--mono)', fill: 'var(--ink)' }}>
              {gp[i].toFixed(2)}
            </text>
            <text x={nd.x} y={i === 0 ? nd.y - r[i] - 8 : nd.y + r[i] + 16} textAnchor="middle" style={{ font: '600 12px var(--sans)', fill: COL[i] }}>
              {NAMES[i]}
            </text>
          </g>
        ))}
      </svg>
      <div style={{ fontSize: 12, color: 'var(--ink-3)', margin: '0 0 8px', textAlign: 'center' }}>
        Circle area = probability of each state at step t. Arrow width = probability moving along it in the next step. Click a state to start there.
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1.4fr)', gap: 12, alignItems: 'end' }}>
        <Bars p={gp} pi={pi} />
        <Plot dom={[0, T, 0, 1]} aspect={1.7} maxH={190} label="Each state's probability over time" xlabel="step t" ylabel="probability">
          {(s) => (
            <>
              {pi?.map((v, i) => (
                <line key={'pi' + i} x1={s.x(0)} x2={s.x(T)} y1={s.y(v)} y2={s.y(v)} stroke="var(--cd)" strokeDasharray="5 3" strokeOpacity={0.7} />
              ))}
              {[0, 1, 2].map((i) => (
                <g key={i}>
                  <path d={pathOf(s, hist.map((q, k) => [k, q[i]]))} fill="none" stroke={COL[i]} strokeWidth={1.8} />
                  <circle cx={s.x(t)} cy={s.y(p[i])} r={3.2} fill={COL[i]} />
                </g>
              ))}
            </>
          )}
        </Plot>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: Metropolis on a two-bump target ---------- */

const XD: [number, number] = [-5, 6]
const NB = 55
const BW = (XD[1] - XD[0]) / NB
const X0 = 2.5
const TRACE = 250
const WIDTHS = [
  { v: '0.1', l: 'Tiny (0.1)' },
  { v: '2.5', l: 'Good (2.5)' },
  { v: '20', l: 'Huge (20)' },
]

export function MetropolisFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('markov-fig2', { width: 0.3 })
  const [chain, setChain] = useState<number[]>([X0])
  const [last, setLast] = useState<MHStep | null>(null)
  const [acc, setAcc] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(10)
  const rng = useRef(mulberry32(17))
  const cur = useRef(X0) // the chain's current state; a ref so several steps in one frame chain correctly
  const restart = () => {
    cur.current = X0
    setPlaying(false)
    setChain([X0])
    setLast(null)
    setAcc(0)
    rng.current = mulberry32(17)
  }
  const run = (k: number) => {
    if (chain.length > 60000) return setPlaying(false)
    let x = cur.current
    let a = 0
    let s: MHStep | null = null
    const add: number[] = []
    for (let i = 0; i < k; i++) {
      s = metropolisStep(x, st.width, rng.current)
      x = s.x
      a += s.accepted ? 1 : 0
      add.push(x)
    }
    cur.current = x
    setLast(s)
    setAcc((v) => v + a)
    setChain((c) => [...c, ...add])
  }
  useLoop(() => run(1), playing, speed)
  const steps = chain.length - 1
  const x = chain[chain.length - 1]
  const dens = useMemo(() => {
    const c = Array(NB).fill(0)
    for (let i = 1; i < chain.length; i++) {
      const j = Math.floor((chain[i] - XD[0]) / BW)
      if (j >= 0 && j < NB) c[j]++
    }
    return c.map((v) => (steps ? v / (steps * BW) : 0))
  }, [chain, steps])
  const top = 1.2 * Math.max(0.42, ...dens)
  const rate = steps ? acc / steps : NaN
  const right = steps ? chain.slice(1).filter((v) => v > 0).length / steps : NaN
  const mean = steps ? chain.slice(1).reduce((s, v) => s + v, 0) / steps : NaN
  const tail = chain.slice(-TRACE)
  const t0 = chain.length - tail.length
  const [gx] = useGlide([x], 0.01, 220)
  const w = st.width
  return (
    <Figure
      no={no}
      title="A random walk that spends time in proportion to the target"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{proposal width } w" value={w} min={0.05} max={20} log digits={2} color="var(--ca)" onChange={(v) => (set({ width: v }), restart())} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: last
                ? tex(
                    `\\begin{aligned}\\alpha &= \\min\\Big(1, \\frac{\\tilde p(\\ce{x'})}{\\tilde p(x)}\\Big) = \\min\\Big(1, \\frac{${fmt(targetUnnorm(last.proposal), 3)}}{${fmt(targetUnnorm(last.from), 3)}}\\Big) = ${fmt(last.alpha, 3)}\\\\ u &= ${fmt(last.u, 3)} ${last.accepted ? '< \\alpha \\Rightarrow \\cd{\\text{accept}}' : '\\ge \\alpha \\Rightarrow \\text{reject, stay}'}\\end{aligned}`,
                    true,
                  )
                : tex(`\\alpha = \\min\\Big(1, \\frac{\\tilde p(\\ce{x'})}{\\tilde p(x)}\\Big)`, true),
            }}
          />
          <Readout
            rows={[
              ['Steps', steps],
              ['Acceptance rate', isNaN(rate) ? 'none yet' : `${(rate * 100).toFixed(0)}%`],
              [<>Time in right bump (target 60%)</>, isNaN(right) ? 'none yet' : `${(right * 100).toFixed(0)}%`],
              [<>Sample mean (target {fmt(targetMean, 2)})</>, isNaN(mean) ? 'none yet' : fmt(mean, 2)],
            ]}
          />
          <div className="hint">
            {steps < 30
              ? 'Press Play. Each step proposes a jump (violet) and accepts it with probability α.'
              : rate > 0.9
                ? 'Almost every move is accepted, but the moves are tiny: the walker creeps and rarely, if ever, crosses to the other bump.'
                : rate < 0.15
                  ? 'Most proposals land where the target is nearly zero and are rejected: the trace has long vertical stretches where the walker stays put.'
                  : 'Healthy mixing: the walker hops between bumps, and the green histogram is filling in the blue target.'}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => run(1)} onReset={restart} speed={speed} onSpeed={setSpeed} counter={`${steps} steps`} />
          <button className="btn" disabled={playing} onClick={() => run(2000)}>
            <Icon name="plus" size={13} /> 2000 steps
          </button>
          <Seg value={String(w)} label="Width presets" options={WIDTHS} onChange={(v) => (set({ width: +v }), restart())} />
        </>
      }
    >
      <Plot dom={[XD[0], XD[1], 0, top]} aspect={2.8} maxH={210} label="Target density, histogram of visited states, current state and proposal" xlabel="x" ylabel="density">
        {(s) => (
          <>
            <rect x={s.x(gx - 2 * w)} y={s.y(top)} width={Math.max(0, s.x(gx + 2 * w) - s.x(gx - 2 * w))} height={s.y(0) - s.y(top)} fill="var(--ce)" fillOpacity={0.07} />
            {dens.map((v, j) =>
              v > 0 ? <rect key={j} x={s.x(XD[0] + j * BW) + 0.5} y={s.y(v)} width={Math.max(1, s.x(BW) - s.x(0) - 1)} height={s.y(0) - s.y(v)} fill="var(--cd)" fillOpacity={0.45} /> : null,
            )}
            <path d={pathOf(s, Array.from({ length: 301 }, (_, i) => XD[0] + ((XD[1] - XD[0]) * i) / 300).map((u) => [u, targetPdf(u)]))} fill="none" stroke="var(--cb)" strokeWidth={1.8} />
            <text x={s.x(2.5) + 30} y={s.y(targetPdf(2.5)) + 4} style={{ font: '12px var(--sans)', fill: 'var(--cb)' }}>
              target
            </text>
            {last && (
              <g>
                <line x1={s.x(last.proposal)} x2={s.x(last.proposal)} y1={s.y(0)} y2={s.y(targetPdf(last.proposal))} stroke="var(--ce)" strokeWidth={2} />
                <circle cx={s.x(last.proposal)} cy={s.y(targetPdf(last.proposal))} r={5} fill="var(--sheet)" stroke="var(--ce)" strokeWidth={2} />
                <text x={s.x(last.proposal)} y={s.y(0) - 6} dx={6} style={{ font: 'italic 13px var(--serif)', fill: 'var(--ce)' }}>
                  x′
                </text>
              </g>
            )}
            <line x1={s.x(gx)} x2={s.x(gx)} y1={s.y(0)} y2={s.y(targetPdf(gx))} stroke="var(--ink)" strokeWidth={2} />
            <circle cx={s.x(gx)} cy={s.y(targetPdf(gx))} r={5} fill="var(--ink)" />
            <text x={s.x(gx)} y={s.y(0) - 6} dx={-14} style={{ font: 'italic 13px var(--serif)', fill: 'var(--ink)' }}>
              x
            </text>
          </>
        )}
      </Plot>
      <div style={{ fontSize: 12, color: 'var(--ink-3)', margin: '6px 0 2px' }}>Trace: position over the last {TRACE} steps, newest at the top. Vertical runs are rejections.</div>
      <Plot dom={[XD[0], XD[1], Math.max(0, t0 - 1), t0 + TRACE]} aspect={2.8} maxH={190} label="Trace plot of the chain over time" xlabel="x" ylabel="step">
        {(s) => <path d={pathOf(s, tail.map((v, k) => [v, t0 + k]))} fill="none" stroke="var(--ink-2)" strokeWidth={1.1} strokeLinejoin="round" />}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ChainFigure />
    <MetropolisFigure />
  </>
)

export default function Markov() {
  return (
    <>
      <Question>How can a process that remembers only where it is right now settle into predictable long-run behaviour, and how does that let us sample from distributions too complicated to write down fully?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A toy weather model: tomorrow’s weather depends only on today’s. A sunny day is followed by another sunny day 70% of the time, by cloud 20% and by rain 10%. The model forgets
          everything older than today. That “only the present matters” rule is the Markov property.
        </p>
        <p>
          Run it forward and something surprising happens. Whatever the first day was, the share of sunny, cloudy and rainy days settles to the same fixed mix. Probability flows around the
          chain like water between tanks until the inflow and outflow of every tank balance.
        </p>
      </Section>

      <Predict
        prompt="Start the chain certain that today is Rainy and press Step about 15 times. What will the probabilities look like?"
        answer={1}
        why="Every step blends the chances a bit more, and the starting day matters less and less. After about 15 steps the mix is practically the same from any start."
        options={['Still mostly Rainy', 'The same mix as from any other start', 'Swinging back and forth forever']}
        reveal="Then click Sunny or Cloudy to restart from there and compare where the bars end up."
      />
      <ChainFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Number the states <M>{'1, \\dots, K'}</M> and let <M>{'X_t'}</M> be the state at step <M>t</M>. The chain is described by a <strong>transition matrix</strong>{' '}
          <M>{'\\ce{P}'}</M>:
        </p>
        <MB>{'\\ce{P_{ij}} = P(X_{t+1} = j \\mid X_t = i), \\qquad \\textstyle\\sum_j \\ce{P_{ij}} = 1'}</MB>
        <p>
          Read: “row <M>i</M>, column <M>j</M> is the chance of moving from state <M>i</M> to state <M>j</M>”. Each row lists everywhere you can go from one state, so each row sums to 1. In
          Figure 1, the sliders edit one row and the other entries rescale to keep that sum.
        </p>
        <p>
          Our uncertainty about the state at time <M>t</M> is a row vector <M>{'p_t'}</M> of probabilities (the bars). One step multiplies it by <M>{'P'}</M>:
        </p>
        <MB>{'p_{t+1} = p_t\\,\\ce{P}, \\qquad p_t = p_0\\,\\ce{P}^{\\,t}'}</MB>
        <p>
          Read: “next step’s probabilities are this step’s probabilities times the transition matrix”. A <strong>stationary distribution</strong> <M>{'\\cd{\\pi}'}</M> is one that a step
          leaves unchanged:
        </p>
        <MB>{'\\cd{\\pi}\\,\\ce{P} = \\cd{\\pi}, \\qquad \\textstyle\\sum_i \\cd{\\pi_i} = 1'}</MB>
        <p>
          If every state can reach every other and the chain is not trapped in a fixed cycle, <M>{'p_t'}</M> approaches <M>{'\\cd{\\pi}'}</M> from any start. For the weather matrix,{' '}
          <M>{'\\cd{\\pi} = (6/13,\\, 4/13,\\, 3/13) \\approx (0.462,\\, 0.308,\\, 0.231)'}</M>: the green marks.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Start Sunny: <M>{'p_0 = (1, 0, 0)'}</M>, with the default matrix.
          </p>
          <ol>
            <li>
              One step: <M>{'p_1 = p_0 P'}</M> picks out the Sunny row, <M>{'(0.7,\\ 0.2,\\ 0.1)'}</M>.
            </li>
            <li>
              Sunny at step 2 collects flow from all three states: <M>{'0.7(0.7) + 0.2(0.3) + 0.1(0.2) = 0.49 + 0.06 + 0.02 = 0.57'}</M>.
            </li>
            <li>
              Likewise Cloudy: <M>{'0.7(0.2) + 0.2(0.4) + 0.1(0.4) = 0.26'}</M>, and Rainy: <M>{'0.7(0.1) + 0.2(0.3) + 0.1(0.4) = 0.17'}</M>. So{' '}
              <M>{'p_2 = (0.57,\\ 0.26,\\ 0.17)'}</M>, which sums to 1.
            </li>
            <li>
              Check <M>{'\\pi'}</M>: <M>{'\\tfrac{6}{13}(0.7) + \\tfrac{4}{13}(0.3) + \\tfrac{3}{13}(0.2) = \\tfrac{4.2 + 1.2 + 0.6}{13} = \\tfrac{6}{13}'}</M>. Sunny’s share is unchanged.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and press Step twice; the live box shows each sum as it happens.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why one step is a matrix product">
        <Steps
          rows={[
            ['P(X_{t+1}=j) = \\sum_i P(X_t = i)\\,P(X_{t+1}=j \\mid X_t=i)', 'Law of total probability: split by where the chain is now. The arrows into j in Figure 1.'],
            ['p_{t+1}(j) = \\sum_i p_t(i)\\,P_{ij}', 'Rename: p_t(i) is the probability of state i, and P_ij the transition probability.'],
            ['p_{t+1} = p_t P', 'A sum over i of (row vector entry i) × (matrix entry i, j) is exactly entry j of the row vector times the matrix.'],
            ['\\pi = \\lim_{t\\to\\infty} p_t \\;\\Rightarrow\\; \\pi = \\pi P', 'If p_t settles to π, take the limit of both sides of p_{t+1} = p_t P.'],
          ]}
        />
        <Deeper title="Solving π P = π by hand for two states">
          <p>
            Take <M>{'P = \\begin{pmatrix}0.9 & 0.1\\\\ 0.5 & 0.5\\end{pmatrix}'}</M>. Balance says the flow from state 1 to 2 equals the flow back: <M>{'0.1\\,\\pi_1 = 0.5\\,\\pi_2'}</M>,
            so <M>{'\\pi_1 = 5\\pi_2'}</M>. With <M>{'\\pi_1 + \\pi_2 = 1'}</M> this gives <M>{'\\pi = (5/6,\\ 1/6)'}</M>. In general, solve the linear system <M>{'\\pi(P - I) = 0'}</M> with
            the extra equation <M>{'\\sum_i \\pi_i = 1'}</M>, which is what Figure 1 does.
          </p>
        </Deeper>
      </Section>

      <Section id="mcmc" no="§5" title="Turning it around: MCMC">
        <p>
          So far we had a chain and found its <M>{'\\pi'}</M>. Markov chain Monte Carlo (MCMC) runs this backwards: we have a target distribution we want samples from, and we build a chain
          whose stationary distribution is that target. Run the chain long enough and the places it visits are samples.
        </p>
        <p>
          The catch in practice: most Bayesian posteriors are known only up to a constant, <M>{'p(x) = \\tilde p(x)/Z'}</M>, where <M>Z</M> is an integral with no usable formula. The Metropolis
          algorithm never needs <M>Z</M>:
        </p>
        <MB>{'\\ce{x\'} = x + \\ca{w}\\,\\varepsilon,\\;\\; \\varepsilon\\sim\\mathcal N(0,1); \\qquad \\alpha = \\min\\!\\Big(1,\\; \\frac{\\tilde p(\\ce{x\'})}{\\tilde p(x)}\\Big)'}</MB>
        <p>
          Read: “propose a random jump of typical size <M>{'\\ca{w}'}</M>; if the target is higher there, always move; if lower, move with probability equal to the ratio of heights;
          otherwise stay put”. In the ratio, <M>Z</M> cancels. Staying put counts as a sample too.
        </p>
        <MetropolisFigure no="2" />
        <p>
          Try the three presets. Tiny steps are almost always accepted but crawl, so the chain can sit in one bump for thousands of steps. Huge steps mostly land where the target is near zero
          and are rejected. Mid-sized steps mix well; a common rule of thumb aims for 20% to 50% acceptance.
        </p>
        <Steps
          rows={[
            ['T(x \\to x\') = q(x\'\\mid x)\\,\\min\\!\\Big(1, \\tfrac{p(x\')}{p(x)}\\Big)', 'Probability (density) of moving from x to a different x′: propose it, then accept it. q is the symmetric Normal proposal.'],
            ['p(x)\\,T(x\\to x\') = q\\,\\min\\big(p(x),\\, p(x\')\\big)', 'Multiply in p(x). Since q(x′|x) = q(x|x′), call it q.'],
            ['= p(x\')\\,T(x\'\\to x)', 'The right side is symmetric in x and x′, so swapping them gives the same value. This is detailed balance.'],
            ['\\textstyle\\int p(x)\\,T(x\\to x\')\\,dx + p(x\')\\,R(x\') = p(x\')', 'R(x′) is the probability that a proposal made at x′ is rejected, so the chain stays there. Integrate over x: as much probability moves into x′ as moves out, and the rest never left. So p is stationary for the chain.'],
          ]}
        />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Bayesian inference.</strong> Tools like Stan and PyMC sample model posteriors with MCMC (usually Hamiltonian Monte Carlo, a Metropolis variant that uses gradients to
            propose long, well-aimed jumps).
          </p>
          <p>
            <strong>PageRank.</strong> A random web surfer is a Markov chain over pages. A page’s rank is its stationary probability: the long-run fraction of time the surfer spends there.
          </p>
          <p>
            <strong>Diffusion models.</strong> The forward process that gradually adds noise to an image is a Markov chain whose stationary distribution is pure Gaussian noise. Generation
            learns to run the chain in reverse.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Reinforcement learning and language.</strong> Environments are modelled as Markov decision processes, and n-gram language models are Markov chains over words.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Mixing up rows and columns.</strong> With the convention here, rows sum to 1 and the distribution is a row vector on the left, <M>{'p\\,P'}</M>. Some books transpose
              everything; check which sums to 1.
            </>,
            <>
              <strong>Keeping the start of the chain.</strong> Early MCMC samples still remember the starting point. Discard a “burn-in” stretch before using them.
            </>,
            <>
              <strong>Treating samples as independent.</strong> Consecutive states are correlated (the vertical runs in the trace). 10 000 correlated samples can carry the information of a
              few hundred independent ones.
            </>,
            <>
              <strong>Chasing 100% acceptance.</strong> High acceptance usually means tiny steps and slow exploration, as the Tiny preset shows.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="stat2"
          prompt={
            <>
              A two-state chain has <M>{'P = \\begin{pmatrix}0.9 & 0.1\\\\ 0.5 & 0.5\\end{pmatrix}'}</M>. What is the long-run probability of state 1? Three decimals.
            </>
          }
          answer={5 / 6}
          tol={0.002}
          hint="Balance the flows: 0.1 π₁ = 0.5 π₂, and π₁ + π₂ = 1."
          solution={
            <>
              <M>{'\\pi_1 = 5\\pi_2'}</M> and <M>{'6\\pi_2 = 1'}</M>, so <M>{'\\pi_1 = 5/6 \\approx 0.833'}</M>.
            </>
          }
        />
        <NumQ
          id="alpha"
          prompt={
            <>
              The chain is at <M>x</M> with <M>{'\\tilde p(x) = 0.30'}</M>. It proposes <M>{"x'"}</M> with <M>{"\\tilde p(x') = 0.12"}</M>. What is the probability of accepting the move?
            </>
          }
          answer={0.4}
          tol={0.001}
          hint="α = min(1, p̃(x′)/p̃(x))."
          solution={<M>{'\\min(1,\\, 0.12/0.30) = 0.4'}</M>}
        />
        <MCQ
          id="tiny"
          prompt="A Metropolis run reports 99% acceptance. What is the most likely problem?"
          choices={[
            { t: 'None: high acceptance means the sampler is efficient', why: 'Acceptance alone is not efficiency. Tiny accepted steps explore very slowly.' },
            { t: 'The proposal width is too small, so the chain explores slowly', ok: true, why: 'Tiny steps barely change the target height, so nearly all are accepted, but it takes ages to cross between regions. Increase the width.' },
            { t: 'The proposal width is too large', why: 'Large widths cause many rejections, which gives low acceptance, not high.' },
          ]}
        />
        <MCQ
          id="normconst"
          prompt="Why can Metropolis sample a posterior whose normalizing constant Z is unknown?"
          choices={[
            { t: 'It estimates Z first', why: 'It never computes Z; that is the whole point.' },
            { t: 'Z cancels in the ratio p̃(x′)/p̃(x)', ok: true, why: 'Both heights are divided by the same Z, so the acceptance probability depends only on the unnormalized target.' },
            { t: 'Posteriors always have Z = 1', why: 'Z is the evidence P(D), usually an intractable integral, not 1.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every lesson so far assumed we knew how the data were generated. The causation lesson asks what observed data can and cannot tell us: correlation, confounding, Simpson’s paradox and confidence
        intervals.
      </Callout>
    </>
  )
}
