import { useEffect, useMemo, useState } from 'react'
import { example } from '../math/autodiff'
import { usePersistent } from '../lib/store'
import { PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { REDUCED, easeOut } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- The computational graph of f(x, y) = (x·y + sin x)·y ---------- */
const NAMES = ['x', 'y', 'a', 'b', 'c', 'f']
const TITLES = ['input x', 'input y', 'a = x · y', 'b = sin x', 'c = a + b', 'f = c · y']
const POS: [number, number][] = [
  [72, 78],
  [72, 222],
  [252, 178],
  [252, 62],
  [422, 118],
  [588, 178],
]
const EDGES: [number, number][] = [
  [0, 2],
  [1, 2],
  [0, 3],
  [2, 4],
  [3, 4],
  [4, 5],
  [1, 5],
]
const BW = 118
const BH = 62
type Pt = [number, number]
const curve = (a: number, b: number): Pt[] => {
  const s: Pt = [POS[a][0] + BW / 2, POS[a][1]]
  const e: Pt = [POS[b][0] - BW / 2 - 6, POS[b][1]]
  if (a === 1 && b === 5) return [s, [300, 268], [420, 256], e]
  const dx = (e[0] - s[0]) * 0.5
  return [s, [s[0] + dx, s[1]], [e[0] - dx, e[1]], e]
}
const bez = (p: Pt[], t: number): Pt => {
  const u = 1 - t
  return [0, 1].map((i) => u ** 3 * p[0][i] + 3 * u * u * t * p[1][i] + 3 * u * t * t * p[2][i] + t ** 3 * p[3][i]) as Pt
}
const dOf = (p: Pt[]) => `M${p[0][0]} ${p[0][1]}C${p[1][0]} ${p[1][1]} ${p[2][0]} ${p[2][1]} ${p[3][0]} ${p[3][1]}`
const bar = (n: string) => n + '\u0304'
const dotted = (n: string) => n + '\u0307'
const halo = { paintOrder: 'stroke' as const, stroke: 'var(--sheet)', strokeWidth: 4 }

/** A dot that travels once along an edge (forwards or backwards) when it mounts. */
function FlowDot({ p, back, color }: { p: Pt[]; back: boolean; color: string }) {
  const [k, setK] = useState(REDUCED ? 1 : 0)
  useEffect(() => {
    if (REDUCED) return
    let raf = 0
    const t0 = performance.now()
    const tick = (t: number) => {
      const u = Math.min(1, Math.max(0, t - t0) / 700)
      setK(u)
      if (u < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])
  if (k >= 1) return null
  const e = easeOut(k)
  const [x, y] = bez(p, back ? 1 - e : e)
  return <circle cx={x} cy={y} r={5} fill={color} opacity={1 - 0.6 * k} />
}

type NodeShow = { value: number | null; extra?: { text: string; color: string } | null; active?: boolean }
type EdgeShow = { label?: string; color: string; back: boolean }

function GraphDiagram({ show, edges, below, stepKey, label }: { show: NodeShow[]; edges: Record<string, EdgeShow>; below?: Record<number, { text: string; color: string }>; stepKey: string; label: string }) {
  return (
    <svg viewBox="0 0 660 300" width="100%" role="img" aria-label={label} style={{ display: 'block' }}>
      {EDGES.map(([a, b]) => {
        const p = curve(a, b)
        const E = edges[`${a}-${b}`]
        const end = p[3]
        return (
          <g key={`${a}-${b}`}>
            <path d={dOf(p)} fill="none" stroke={E ? E.color : 'var(--ink-4)'} strokeWidth={E ? 2.2 : 1.2} style={{ transition: 'stroke 200ms' }} />
            <path d={`M${end[0] + 6} ${end[1]} l-8 -4.5 v9 Z`} fill={E ? E.color : 'var(--ink-4)'} />
          </g>
        )
      })}
      {EDGES.map(([a, b]) => {
        const E = edges[`${a}-${b}`]
        if (!E) return null
        const p = curve(a, b)
        const [mx, my] = bez(p, 0.5)
        return (
          <g key={`L${a}-${b}`}>
            <FlowDot key={stepKey} p={p} back={E.back} color={E.color} />
            {E.label && (
              <text x={mx} y={my - 7} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: E.color, ...halo }}>
                {E.label}
              </text>
            )}
          </g>
        )
      })}
      {POS.map(([cx, cy], i) => {
        const s = show[i]
        const border = i < 2 ? 'var(--ca)' : i === 5 ? 'var(--cd)' : 'var(--ink-3)'
        return (
          <g key={i}>
            {s.active && <rect x={cx - BW / 2 - 5} y={cy - BH / 2 - 5} width={BW + 10} height={BH + 10} rx={14} fill={`color-mix(in oklab, ${s.extra?.color ?? border} 14%, transparent)`} />}
            <rect x={cx - BW / 2} y={cy - BH / 2} width={BW} height={BH} rx={10} fill="var(--sheet)" stroke={border} strokeWidth={s.active ? 2.2 : 1.2} />
            <text x={cx} y={cy - 12} textAnchor="middle" style={{ font: 'italic 12.5px var(--serif)', fill: 'var(--ink-2)' }}>
              {TITLES[i]}
            </text>
            <text x={cx} y={cy + 7} textAnchor="middle" style={{ font: '600 14px var(--mono)', fill: s.value === null ? 'var(--ink-4)' : 'var(--ink)' }}>
              {s.value === null ? '?' : fmt(s.value, 3)}
            </text>
            {s.extra && (
              <text x={cx} y={cy + 24} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: s.extra.color }}>
                {s.extra.text}
              </text>
            )}
            {below?.[i] && (
              <text x={cx - BW / 2} y={cy + BH / 2 + 17} style={{ font: '600 12px var(--mono)', fill: below[i].color }}>
                {below[i].text}
              </text>
            )}
          </g>
        )
      })}
    </svg>
  )
}

const LOCAL_TEX: Record<number, string[]> = { 2: ['y', 'x'], 3: ['\\cos x'], 4: ['1', '1'], 5: ['y', 'c'] }
const ARGS: Record<number, number[]> = { 2: [0, 1], 3: [0], 4: [2, 3], 5: [4, 1] }

/* ---------- Figure 1: forward values, then backward adjoints ---------- */
export function AutodiffFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('ad1', { x: 1, y: 2 })
  const [k, setK] = useState(0) // 0: inputs only; 1–4 forward; 5 seed; 6–9 backward
  const [playing, setPlaying] = useState(false)
  const t = useMemo(() => example(st.x, st.y), [st.x, st.y])
  const v = t.nodes.map((n) => n.value)
  const steps = useMemo(() => t.backwardSteps(), [t])
  useLoop(() => setK((q) => (q >= 9 ? (setPlaying(false), q) : q + 1)), playing, 1.1)
  const back = k - 5
  const adj = back < 0 ? null : back === 0 ? [0, 0, 0, 0, 0, 1] : steps[back - 1].adj
  const contrib = (i: number) => steps.slice(0, Math.max(0, back)).flatMap((s) => s.sends.filter((z) => z.to === i).map((z) => z.local * z.incoming))
  const cur = back >= 1 ? steps[back - 1] : null
  const activeNode = k >= 1 && k <= 4 ? k + 1 : k === 5 ? 5 : cur ? cur.node : -1
  const show: NodeShow[] = v.map((val, i) => ({
    value: i < 2 || k >= i - 1 ? val : null,
    extra: adj && (i === 5 || contrib(i).length) ? { text: `${bar(NAMES[i])} = ${fmt(adj[i], 3)}`, color: 'var(--cc)' } : null,
    active: i === activeNode,
  }))
  const edges: Record<string, EdgeShow> = {}
  if (k >= 1 && k <= 4) for (const a of ARGS[k + 1]) edges[`${a}-${k + 1}`] = { color: 'var(--ink)', back: false }
  if (cur) for (const s of cur.sends) edges[`${s.to}-${cur.node}`] = { color: 'var(--cc)', back: true, label: `×${fmt(s.local, 2)}` }
  const below: Record<number, { text: string; color: string }> = {}
  for (const i of [0, 1]) {
    const c = contrib(i)
    if (c.length > 1) below[i] = { text: `${bar(NAMES[i])} = ${c.map((z) => fmt(z, 2)).join(' + ')}`, color: 'var(--cc)' }
  }
  const [x, y] = [st.x, st.y]
  const fwdTex = ['', `a = x\\cdot y = (${fmt(x)})(${fmt(y)}) = ${fmt(v[2], 3)}`, `b = \\sin x = \\sin(${fmt(x)}) = ${fmt(v[3], 3)}`, `c = a + b = ${fmt(v[2], 3)} + ${fmt(v[3], 3)} = ${fmt(v[4], 3)}`, `f = c\\cdot y = (${fmt(v[4], 3)})(${fmt(y)}) = ${fmt(v[5], 3)}`]
  const liveTex =
    k === 0
      ? `x = \\ca{${fmt(x)}},\\quad y = \\ca{${fmt(y)}}`
      : k <= 4
        ? fwdTex[k]
        : k === 5
          ? `\\cc{\\bar f} = \\frac{\\partial f}{\\partial f} = 1`
          : `\\begin{aligned}${cur!.sends
              .map((s, j) => {
                const w = NAMES[cur!.node]
                const u = NAMES[s.to]
                return `\\tfrac{\\partial ${w}}{\\partial ${u}} &= ${LOCAL_TEX[cur!.node][j]} = ${fmt(s.local, 3)} \\\\ \\cc{\\bar ${u}} &\\mathrel{+}= \\cc{\\bar ${w}}\\cdot ${fmt(s.local, 3)} = (${fmt(s.incoming, 3)})(${fmt(s.local, 3)}) = ${fmt(s.incoming * s.local, 3)}`
              })
              .join(' \\\\[4pt] ')}\\end{aligned}`
  const caption =
    k === 0
      ? 'Forward pass: press Step to compute one node at a time. Every node only needs values that are already known.'
      : k <= 4
        ? `Forward pass: node ${NAMES[k + 1]} is computed from its inputs.`
        : k === 5
          ? 'Backward pass begins at the output. Seed: f changes one-for-one with itself.'
          : `Backward pass: node ${NAMES[cur!.node]} sends (its adjoint × local slope) back along each incoming edge.${back === 4 ? ' Done: x̄ and ȳ are the gradient.' : ''}`
  const gx = y * (y + Math.cos(x))
  const gy = 2 * x * y + Math.sin(x)
  return (
    <Figure
      no={no}
      title="A computational graph, evaluated forwards and differentiated backwards"
      actions={<Seg value={k < 5 ? 'f' : 'b'} label="Pass" options={[{ v: 'f', l: 'Forward pass' }, { v: 'b', l: 'Backward pass' }]} onChange={(p) => (setPlaying(false), setK(p === 'f' ? 0 : 5))} />}
      side={
        <>
          <Slider label="x\ \text{(first input)}" value={st.x} min={-3} max={3} color="var(--ca)" onChange={(a) => set((q) => ({ ...q, x: a }))} />
          <Slider label="y\ \text{(second input)}" value={st.y} min={-3} max={3} color="var(--ca)" onChange={(b) => set((q) => ({ ...q, y: b }))} />
          <div className="hint">{caption}</div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(liveTex, true) }} />
          <Readout
            rows={[
              [<Key c="cc" name="Sensitivity to x">{'\\bar x = \\partial f/\\partial x'}</Key>, k === 9 ? fmt(adj![0], 4) : '…'],
              [<M>{'y(y + \\cos x)\\text{ by hand}'}</M>, fmt(gx, 4)],
              [<Key c="cc" name="Sensitivity to y">{'\\bar y = \\partial f/\\partial y'}</Key>, k === 9 ? fmt(adj![1], 4) : '…'],
              [<M>{'2xy + \\sin x\\text{ by hand}'}</M>, fmt(gy, 4)],
            ]}
          />
        </>
      }
      foot={
        <PlayBar
          playing={playing}
          onPlay={(p) => (p && k >= 9 && setK(0), setPlaying(p))}
          onStep={() => setK((q) => Math.min(9, q + 1))}
          onReset={() => (setPlaying(false), setK(0), reset())}
          counter={k <= 4 ? `forward ${k} / 4` : `backward ${back} / 4`}
        />
      }
    >
      <GraphDiagram show={show} edges={edges} below={below} stepKey={`k${k}`} label={`Computational graph of f = (x·y + sin x)·y. ${caption}`} />
    </Figure>
  )
}

/* ---------- Figure 2: forward mode, one input at a time ---------- */
export function ForwardModeFigure({ no }: { no?: string }) {
  const [seed, setSeed] = usePersistent('ad2', { s: 0 })
  const [k, setK] = useState(4)
  const [playing, setPlaying] = useState(false)
  const t = useMemo(() => example(1, 2), [])
  const v = t.nodes.map((n) => n.value)
  const dot = t.tangents(seed.s)
  useLoop(() => setK((q) => (q >= 4 ? (setPlaying(false), q) : q + 1)), playing, 1.1)
  const known = (i: number) => i < 2 || k >= i - 1
  const show: NodeShow[] = v.map((val, i) => ({ value: known(i) ? val : null, extra: known(i) ? { text: `${dotted(NAMES[i])} = ${fmt(dot[i], 3)}`, color: 'var(--ce)' } : null, active: k >= 1 && i === k + 1 }))
  const edges: Record<string, EdgeShow> = {}
  if (k >= 1) for (const a of ARGS[k + 1]) edges[`${a}-${k + 1}`] = { color: 'var(--ce)', back: false, label: `×${fmt(t.local(k + 1)[ARGS[k + 1].indexOf(a)], 2)}` }
  const w = k + 1
  const live =
    k === 0
      ? `\\ce{\\dot x} = ${seed.s === 0 ? 1 : 0},\\quad \\ce{\\dot y} = ${seed.s === 1 ? 1 : 0}`
      : `\\ce{\\dot ${NAMES[w]}} = ${ARGS[w].map((a, j) => `\\underbrace{${fmt(t.local(w)[j], 2)}}_{\\partial ${NAMES[w]}/\\partial ${NAMES[a]}}\\,\\ce{\\dot ${NAMES[a]}}`).join(' + ')} = ${fmt(dot[w], 3)}`
  return (
    <Figure
      no={no}
      title="Forward mode: one sweep per input"
      actions={<Seg value={seed.s} label="Seed" options={[{ v: 0, l: 'Seed x (ẋ = 1)' }, { v: 1, l: 'Seed y (ẏ = 1)' }]} onChange={(s) => (setSeed({ s }), setK(0), setPlaying(false))} />}
      side={
        <>
          <div className="hint">
            The dot means “rate of change with respect to the seeded input”. Each node combines its inputs' dots with its local slopes, in the same forward order as the values. At (x, y) = (1, 2).
          </div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout
            rows={[
              [<Key c="ce" name="Derivative carried forward">{'\\dot f'}</Key>, k === 4 ? fmt(dot[5], 4) : '…'],
              ['This sweep gives', seed.s === 0 ? '∂f/∂x only' : '∂f/∂y only'],
            ]}
          />
          <div className="hint">To get the other partial you must run the whole sweep again with the other seed. Reverse mode got both from one backward sweep.</div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && k >= 4 && setK(0), setPlaying(p))} onStep={() => setK((q) => Math.min(4, q + 1))} onReset={() => (setPlaying(false), setK(0))} counter={`sweep ${k} / 4`} />}
    >
      <GraphDiagram show={show} edges={edges} stepKey={`s${seed.s}k${k}`} label="Computational graph with forward-mode tangents" />
    </Figure>
  )
}

/* ---------- Figure 3: what a full gradient costs ---------- */
const COST_PRESETS: Record<string, { n: number; m: number }> = {
  'This lesson': { n: 2, m: 1 },
  'Image classifier': { n: 25e6, m: 1 },
  'Language model': { n: 7e9, m: 1 },
  'Many outputs': { n: 3, m: 1000 },
}
const big = (v: number) => (v >= 1e9 ? `${fmt(v / 1e9, 1)} billion` : v >= 1e6 ? `${fmt(v / 1e6, 1)} million` : v >= 1e4 ? `${Math.round(v / 1e3)} thousand` : String(Math.round(v)))

export function CostFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('ad3', { n: 25e6, m: 1 })
  const rows: [string, number, string][] = [
    ['Finite differences', st.n + 1, 'var(--ink-3)'],
    ['Forward mode', st.n, 'var(--ce)'],
    ['Reverse mode', st.m, 'var(--cc)'],
  ]
  const X0 = 150
  const W = 470
  const sx = (v: number) => (Math.log10(Math.max(1, v)) / 10) * W
  return (
    <Figure
      no={no}
      title="Sweeps needed for every partial derivative"
      actions={
        <button className="btn ghost" onClick={reset}>
          Reset
        </button>
      }
      side={
        <>
          <Slider label="n\text{ inputs (weights)}" value={st.n} min={1} max={1e10} log digits={0} color="var(--ca)" onChange={(n) => set((q) => ({ ...q, n: Math.round(n) }))} />
          <Slider label="m\text{ outputs}" value={st.m} min={1} max={1e4} log digits={0} color="var(--cd)" onChange={(m) => set((q) => ({ ...q, m: Math.round(m) }))} />
          <Readout
            rows={[
              ['Forward-mode sweeps', big(st.n)],
              ['Reverse-mode sweeps', big(st.m)],
              ['Reverse mode is faster by', `${big(Math.max(1, st.n / st.m))}×`],
            ]}
          />
          <div className="hint">Each sweep costs a small constant multiple of one forward pass. Finite differences also need n + 1 passes and are only approximate.</div>
        </>
      }
      foot={<Seg value="" label="Presets" options={Object.keys(COST_PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set(COST_PRESETS[k])} />}
    >
      <svg viewBox="0 0 640 190" width="100%" role="img" aria-label={`Sweeps on a log scale: forward ${big(st.n)}, reverse ${big(st.m)}`} style={{ display: 'block' }}>
        {Array.from({ length: 11 }, (_, i) => (
          <g key={i}>
            <line x1={X0 + (i * W) / 10} x2={X0 + (i * W) / 10} y1={14} y2={150} stroke="var(--grid)" />
            {i % 2 === 0 && (
              <text x={X0 + (i * W) / 10} y={168} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
                {`10^${i}`.replace('10^0', '1').replace('10^', '1e')}
              </text>
            )}
          </g>
        ))}
        {rows.map(([l, v, c], i) => {
          const y = 22 + i * 42
          return (
            <g key={l}>
              <text x={X0 - 10} y={y + 16} textAnchor="end" style={{ font: '500 12.5px var(--sans)', fill: c }}>
                {l}
              </text>
              <rect x={X0} y={y} width={Math.max(3, sx(v))} height={24} rx={4} fill={c} fillOpacity={0.85} style={{ transition: 'width 450ms cubic-bezier(0.2, 0.7, 0.2, 1)' }} />
              <text x={X0 + Math.max(3, sx(v)) + 8} y={y + 16} style={{ font: '600 12px var(--mono)', fill: 'var(--ink)' }}>
                {big(v)}
              </text>
            </g>
          )
        })}
        <text x={X0 + W} y={186} textAnchor="end" style={{ font: 'italic 11px var(--serif)', fill: 'var(--ink-3)' }}>
          sweeps (log scale)
        </text>
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <AutodiffFigure />
    <CostFigure />
  </>
)

export default function Autodiff() {
  return (
    <>
      <Question>PyTorch computes the exact gradient of a loss with respect to a hundred million weights at the cost of only a few forward passes, and nobody writes a derivative formula by hand. How?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Any formula a computer evaluates is a sequence of tiny steps: multiply, add, take a sine. Draw each step as a node and each “uses” as an arrow, and you get a{' '}
          <strong>computational graph</strong>. Each node is simple enough that its own slope (its <em>local derivative</em>) is trivial to write down.
        </p>
        <p>
          The <Term t="chain">chain rule</Term> stitches local slopes together: multiply along a path, add over paths. Reverse mode does that in one sweep. Start at the output with sensitivity 1,
          and walk backwards: every node passes <em>its sensitivity × its local slope</em> to each of its inputs. When the sweep reaches the inputs, they hold the whole gradient.
        </p>
      </Section>

      <Predict
        prompt="In the graph below, x feeds two nodes (a and b). In the backward pass, x receives one contribution from each. How should they combine?"
        answer={1}
        why="x affects the output along two roads, so a nudge to x sends a change down both. The total change is the two added together."
        options={['Multiply them', 'Add them', 'Keep the larger one']}
        reveal="Step through the backward pass and watch the line that appears under the x node."
      />
      <AutodiffFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          For every node <M>v</M>, define its <strong>adjoint</strong> <M>{'\\cc{\\bar v} = \\partial f/\\partial v'}</M>, read “v-bar”: how much the final output <M>f</M> changes per unit change
          in <M>v</M>, with everything downstream reacting. The backward pass computes all of them with one rule:
        </p>
        <MB>{'\\cc{\\bar v} \\;=\\; \\sum_{w\\ \\text{uses}\\ v} \\cc{\\bar w}\\;\\frac{\\partial w}{\\partial v}, \\qquad \\cc{\\bar f} = 1'}</MB>
        <p>
          In words: v's sensitivity is the sum, over every node <M>w</M> that uses <M>v</M>, of w's sensitivity times how strongly <M>w</M> reacts to <M>v</M>. The sum is the fan-out from the
          Predict question. Processing nodes in <em>reverse</em> creation order guarantees that each <M>{'\\bar w'}</M> is complete before it is passed on.
        </p>
        <MB>{'\\begin{array}{lll} w & \\partial w/\\partial u & \\partial w/\\partial v \\\\ \\hline u + v & 1 & 1 \\\\ u\\cdot v & v & u \\\\ \\sin u & \\cos u & \\\\ e^u & e^u & \\\\ \\sigma(u) & \\sigma(u)(1-\\sigma(u)) & \\end{array}'}</MB>
        <p>
          This table is the entire “knowledge” an autodiff system needs: one local derivative per primitive operation. Everything else is bookkeeping by the graph.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            <M>{'f(x, y) = (x\\cdot y + \\sin x)\\cdot y'}</M> at <M>{'(x, y) = (1, 2)'}</M>, the default of Figure 1. Forward: <M>{'a = 2'}</M>, <M>{'b = \\sin 1 = 0.841'}</M>,{' '}
            <M>{'c = 2.841'}</M>, <M>{'f = 5.683'}</M>. Backward, one node at a time:
          </p>
          <Steps
            rows={[
              ['\\bar f = 1', 'Seed at the output.'],
              ['\\bar c = \\bar f\\cdot y = 2,\\quad \\bar y \\mathrel{+}= \\bar f\\cdot c = 2.841', 'Node f = c·y: the local slope with respect to c is y, and with respect to y is c.'],
              ['\\bar a = \\bar c\\cdot 1 = 2,\\quad \\bar b = \\bar c\\cdot 1 = 2', 'Node c = a + b: addition passes its adjoint through unchanged.'],
              ['\\bar x \\mathrel{+}= \\bar b\\cos x = 2(0.540) = 1.081', 'Node b = sin x: local slope cos x.'],
              ['\\bar x \\mathrel{+}= \\bar a\\cdot y = 4,\\quad \\bar y \\mathrel{+}= \\bar a\\cdot x = 2', 'Node a = x·y. Now x̄ = 1.081 + 4 = 5.081 and ȳ = 2.841 + 2 = 4.841.'],
            ]}
          />
          <p style={{ margin: 0 }}>
            Check by hand: <M>{'\\partial f/\\partial x = y(y + \\cos x) = 2(2.540) = 5.081'}</M> and <M>{'\\partial f/\\partial y = 2xy + \\sin x = 4.841'}</M>. Exact, not approximate.
          </p>
        </Worked>
        <Deeper title="The whole engine, in a dozen lines">
          <p>
            Lemma's figure runs on a real implementation (<code>src/math/autodiff.ts</code>). Values are recorded on a tape in creation order. This is its backward sweep:
          </p>
          <pre style={{ font: '12.5px/1.55 var(--mono)', background: 'var(--paper-2)', padding: '12px 14px', borderRadius: 6, overflowX: 'auto' }}>
            {`backward(out) {
  const adj = this.nodes.map(() => 0)
  adj[out] = 1                          // seed: ∂f/∂f = 1
  for (let i = out; i >= 0; i--) {      // reverse creation order
    const loc = this.local(i)           // ∂node/∂arg from the table
    this.nodes[i].args.forEach((a, k) =>
      adj[a] += loc[k] * adj[i])        // accumulate, never overwrite
  }
  return adj
}`}
          </pre>
          <p style={{ margin: 0 }}>
            The <code>+=</code> is the fan-out sum. PyTorch keeps the same habit across calls: gradients accumulate in <code>.grad</code>, which is why training loops call{' '}
            <code>zero_grad()</code>.
          </p>
        </Deeper>
      </Section>

      <Section id="modes" no="§4" title="Forward mode, and why ML runs in reverse">
        <p>
          There is a second way to apply the chain rule. Pick one input, say <M>x</M>, and carry along each node its <em>tangent</em> <M>{'\\ce{\\dot v} = \\partial v/\\partial x'}</M> during the
          forward pass:
        </p>
        <MB>{'\\ce{\\dot v} \\;=\\; \\sum_{u\\ \\text{used by}\\ v} \\frac{\\partial v}{\\partial u}\\;\\ce{\\dot u}, \\qquad \\ce{\\dot x} = 1,\\ \\text{other inputs } 0'}</MB>
        <p>
          In words: a node's rate of change is the sum of its inputs' rates, each times the local slope. It is the mirror image of the backward rule. But one sweep answers one question:{' '}
          <M>{'\\partial f/\\partial x'}</M>. For <M>{'\\partial f/\\partial y'}</M> you sweep again.
        </p>
        <ForwardModeFigure no="2" />
        <p>
          The cost argument follows directly. A function with <M>n</M> inputs and <M>m</M> outputs needs <M>n</M> forward-mode sweeps or <M>m</M> reverse-mode sweeps for all partial derivatives.
          Training has one output (the loss) and millions of inputs (the weights), so reverse mode wins by a factor of millions.
        </p>
        <CostFigure no="3" />
        <p>
          Reverse mode has one price: the backward sweep needs many of the forward values (the local slopes use them), so they must be stored until it runs, or computed again. That stored set is the activation
          memory that makes training far hungrier than inference.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>
              <code>loss.backward()</code> is the backward sweep.
            </strong>{' '}
            PyTorch records a graph while your forward code runs and walks it in reverse. <Term t="backprop">Backpropagation</Term> is reverse-mode autodiff applied to a network.
          </p>
          <p>
            <strong>Activation memory and checkpointing.</strong> Large models run out of memory storing forward values for the backward pass. Gradient checkpointing stores only some of them and
            recomputes the rest, trading compute for memory.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Both modes are exposed.</strong> JAX offers <code>jvp</code> (forward mode, a Jacobian-vector product) and <code>vjp</code> (reverse mode, a vector-Jacobian product). Forward mode
            wins when there are few inputs and many outputs.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Overwriting instead of accumulating.</strong> A node used twice must receive both contributions: <M>{'\\bar x \\mathrel{+}= \\dots'}</M>. Overwrite and you silently drop a path.
            </>,
            <>
              <strong>Processing nodes in the wrong order.</strong> A node may pass its adjoint back only after every node that uses it has reported. Reverse creation order guarantees this.
            </>,
            <>
              <strong>Calling autodiff “numerical differentiation”.</strong> Finite differences approximate slopes with small steps. Autodiff applies exact local derivatives; its only error is
              floating-point rounding.
            </>,
            <>
              <strong>Calling it symbolic differentiation.</strong> No formula for the derivative is ever built. Autodiff works with numbers at one point, so it handles loops and branches that would
              make a symbolic expression explode.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="xy-plus-x"
          prompt={
            <>
              For <M>{'f = x\\cdot y + x'}</M> at <M>{'(x, y) = (3, 4)'}</M>, what is <M>{'\\bar x'}</M> after the backward pass?
            </>
          }
          answer={5}
          tol={0}
          hint="x is used twice: once by the product (local slope y) and once by the sum (local slope 1). Add both contributions."
          solution={
            <>
              <M>{'\\bar x = y\\cdot 1 + 1\\cdot 1 = 4 + 1 = 5'}</M>.
            </>
          }
        />
        <NumQ
          id="sum-times-x"
          prompt={
            <>
              For <M>{'f = (x + y)\\cdot x'}</M> at <M>{'(2, 1)'}</M>, compute <M>{'\\bar x'}</M>.
            </>
          }
          answer={5}
          tol={0}
          hint="Let s = x + y. The product s·x sends x a contribution of s, and sends s̄ = x back to s, which passes it to x unchanged."
          solution={
            <>
              <M>{'s = 3'}</M>, so <M>{'\\bar x = s + x = 3 + 2 = 5'}</M>. Check: <M>{'f = x^2 + xy'}</M>, <M>{'\\partial f/\\partial x = 2x + y = 5'}</M>.
            </>
          }
        />
        <MCQ
          id="which-mode"
          prompt="A model has 10 million weights and one scalar loss. Which mode computes the full gradient most cheaply?"
          choices={[
            { t: 'Forward mode', why: 'Forward mode needs one sweep per input: ten million sweeps.' },
            { t: 'Reverse mode', ok: true, why: 'Reverse mode needs one sweep per output. With a single loss, one backward sweep gives all ten million partials.' },
            { t: 'Finite differences', why: 'That needs ten million and one forward passes, and the answers are only approximate.' },
          ]}
        />
        <MCQ
          id="accumulate"
          prompt="Starting from empty gradients, you run the same forward pass and loss.backward() twice without zeroing in between. What does w.grad hold?"
          choices={[
            { t: 'The gradient from the second call only', why: 'Frameworks accumulate into .grad rather than overwrite it, for the same reason the backward rule uses +=.' },
            { t: 'Twice the gradient', ok: true, why: 'Both sweeps add their contribution into .grad. That is why training loops call zero_grad() before each backward pass.' },
            { t: 'Zero, because the two calls cancel', why: 'Both calls add the same positive or negative amounts; nothing subtracts.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        You have now seen the full machinery: local derivatives, the chain rule and a backward sweep. The backpropagation lesson applies it to a real network, layer by layer, and trains it.
      </Callout>
    </>
  )
}
