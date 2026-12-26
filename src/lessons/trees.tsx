import { useMemo, useState } from 'react'
import { mulberry32 } from '../math/prob'
import { accuracy, bestSplit, grow, imp, leaves, nSplits, nodes, prune, split, type Axis, type CPt, type Crit, type Node } from '../math/trees'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const COL = ['var(--cb)', 'var(--ca)']
const small = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const AX = ['x₁', 'x₂']
const ITEX: Record<Crit, string> = { entropy: 'H', gini: 'G' }

/** Uniform points; red in two axis-aligned regions; 12% of labels flipped as noise. */
function tdata(seed: number, n: number): CPt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const x = +(-2.9 + 5.8 * r()).toFixed(2)
    const y = +(-2.9 + 5.8 * r()).toFixed(2)
    let c: 0 | 1 = (x > 0.3 && y > -0.8) || (x < -1.2 && y < -1.2) ? 1 : 0
    if (r() < 0.12) c = (1 - c) as 0 | 1
    return { x, y, c }
  })
}
const WORKED: CPt[] = [
  { x: -2, y: 1, c: 0 },
  { x: -1.5, y: -1, c: 0 },
  { x: -1, y: 2, c: 0 },
  { x: -0.5, y: -2, c: 0 },
  { x: -1, y: 0, c: 1 },
  { x: 0.5, y: 1, c: 1 },
  { x: 1, y: -1, c: 1 },
  { x: 1.5, y: 2, c: 1 },
  { x: 2, y: -0.5, c: 1 },
  { x: 1, y: 0.5, c: 0 },
]
const mixFill = (n0: number, n1: number) => (n0 + n1 ? `color-mix(in oklab, var(--ca) ${Math.round((100 * n1) / (n0 + n1))}%, var(--cb))` : 'var(--ink-4)')

function Dots({ s, pts }: { s: { x: (v: number) => number; y: (v: number) => number }; pts: CPt[] }) {
  return (
    <g pointerEvents="none">
      {pts.map((p, i) =>
        p.c ? (
          <circle key={i} cx={s.x(p.x)} cy={s.y(p.y)} r={4.6} fill={COL[1]} stroke="var(--sheet)" strokeWidth={1} />
        ) : (
          <rect key={i} x={s.x(p.x) - 4.2} y={s.y(p.y) - 4.2} width={8.4} height={8.4} rx={1.2} fill={COL[0]} stroke="var(--sheet)" strokeWidth={1} />
        ),
      )}
    </g>
  )
}

/** Impurity curve with the two children, their chord, and the gain as the gap between curve and chord. */
function Chord({ r, k }: { r: ReturnType<typeof split>; k: Crit }) {
  const [pl, il, pr, ir, p, ch, ip] = useGlide([r.l.p, r.iL, r.r.p, r.iR, r.par.p, r.child, r.iP], 0.04)
  return (
    <Plot dom={[0, 1, 0, 1.08]} aspect={1.45} maxH={200} label="Impurity curve, children on it, parent above the chord" xlabel="red share p" grid={false}>
      {(s) => (
        <>
          <path d={fnPath(s, (x) => imp(x, k))} fill="none" stroke="var(--ink-2)" strokeWidth={1.4} />
          {r.l.n > 0 && r.r.n > 0 && <line x1={s.x(pl)} y1={s.y(il)} x2={s.x(pr)} y2={s.y(ir)} stroke="var(--ce)" strokeWidth={1.3} />}
          <line x1={s.x(p)} x2={s.x(p)} y1={s.y(ch)} y2={s.y(ip)} stroke="var(--cd)" strokeWidth={3} strokeLinecap="round" />
          {r.l.n > 0 && <circle cx={s.x(pl)} cy={s.y(il)} r={4} fill="var(--ce)" />}
          {r.r.n > 0 && <circle cx={s.x(pr)} cy={s.y(ir)} r={4} fill="var(--ce)" />}
          <circle cx={s.x(p)} cy={s.y(ch)} r={3.5} fill="var(--sheet)" stroke="var(--ce)" strokeWidth={1.5} />
          <circle cx={s.x(p)} cy={s.y(ip)} r={3.5} fill="var(--ink)" />
          {r.l.n > 0 && (
            <text x={s.x(pl)} y={s.y(il) + 16} textAnchor="middle" style={{ ...small, fill: 'var(--ce)' }}>
              left
            </text>
          )}
          {r.r.n > 0 && (
            <text x={s.x(pr)} y={s.y(ir) + 16} textAnchor="middle" style={{ ...small, fill: 'var(--ce)' }}>
              right
            </text>
          )}
          <text x={s.x(p) + 7} y={(s.y(ch) + s.y(ip)) / 2 + 4} style={{ font: '600 11px var(--sans)', fill: 'var(--cd)' }}>
            gain
          </text>
        </>
      )}
    </Plot>
  )
}

type S1 = { axis: Axis; t: number; crit: Crit; pts: CPt[]; seed: number }
const DEF1: S1 = { axis: 0, t: 1.2, crit: 'entropy', pts: tdata(8, 60), seed: 8 }

export function SplitFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S1>('trees-split', DEF1)
  const { axis, t, crit, pts } = st
  const r = split(pts, axis, t, crit)
  const key = `${axis}|${crit}|${pts.length}|${pts.map((p) => p.x + p.y * 7 + p.c).reduce((a, b) => a + b, 0)}`
  const curve = useMemo(() => Array.from({ length: 601 }, (_, i) => -3 + i * 0.01).map((v) => [v, split(pts, axis, v, crit).gain]), [key]) // eslint-disable-line react-hooks/exhaustive-deps
  const best = useMemo(() => bestSplit(pts, crit), [key]) // eslint-disable-line react-hooks/exhaustive-deps
  const bestHere = curve.reduce((a, c) => (c[1] > a[1] + 1e-12 ? c : a), curve[0])
  const gmax = Math.max(0.15, bestHere[1]) * 1.3
  const I = ITEX[crit]
  const sideLabel = (c: { n0: number; n1: number }) => `${c.n0} blue · ${c.n1} red`
  return (
    <Figure
      no={no}
      title="Drag a split: impurity on each side and the information gain"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\text{IG} = \\underbrace{${fmt(r.iP, 3)}}_{${I}(\\text{parent})} - \\tfrac{${r.l.n}}{${r.par.n}}\\underbrace{${fmt(r.iL, 3)}}_{${I}(\\text{left})} - \\tfrac{${r.r.n}}{${r.par.n}}\\underbrace{${fmt(r.iR, 3)}}_{${I}(\\text{right})} = \\cd{${fmt(r.gain, 3)}}`, true),
            }}
          />
          <Chord r={r} k={crit} />
          <div className="hint">
            The violet dots are the two sides, placed by their red share. The parent sits on the chord between them at the size-weighted average (hollow), and on the curve at its own impurity (black). The green gap is the gain.
          </div>
          <Seg value={axis} label="Split on" options={[{ v: 0 as Axis, l: <>cut <M>{'x_1'}</M></> }, { v: 1 as Axis, l: <>cut <M>{'x_2'}</M></> }]} onChange={(a) => set((s) => ({ ...s, axis: a }))} />
          <Seg value={crit} label="Impurity" options={[{ v: 'entropy' as Crit, l: 'Entropy' }, { v: 'gini' as Crit, l: 'Gini' }]} onChange={(c) => set((s) => ({ ...s, crit: c }))} />
          <button className="btn" onClick={() => best && set((s) => ({ ...s, axis: best.a, t: +best.t.toFixed(3) }))}>
            <Icon name="target" size={13} /> Jump to the best split
          </button>
          {best && (
            <div className="hint">
              Best over both features: <M>{`${best.a ? 'x_2' : 'x_1'} < ${fmt(best.t, 2)}`}</M> with gain {fmt(best.gain, 3)}.
            </div>
          )}
        </>
      }
      foot={
        <>
          <Seg value="" label="Data" options={[{ v: 'data', l: 'Noisy regions' }, { v: 'worked', l: 'Worked example' }]} onChange={(v) => set((s) => (v === 'worked' ? { ...s, pts: WORKED, axis: 0, t: 0 } : { ...s, pts: tdata(s.seed, 60) }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, pts: tdata(s.seed + 1, 60) }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
          <span>
            Drag the black handle, or focus it and use the arrow keys. The condition is <M>{`${axis ? 'x_2' : 'x_1'} < t`}</M>.
          </span>
        </>
      }
    >
      <Plot dom={[-3, 3, -3, 3]} equal maxH={420} label={`Data with a split on ${AX[axis]}`} xlabel="x₁" ylabel="x₂">
        {(s) => {
          const L = axis === 0 ? [-3, t, -3, 3] : [-3, 3, -3, t]
          const R = axis === 0 ? [t, 3, -3, 3] : [-3, 3, t, 3]
          const box = (b: number[], c: { n0: number; n1: number }) => (
            <rect x={s.x(b[0])} y={s.y(b[3])} width={Math.max(0, s.x(b[1]) - s.x(b[0]))} height={Math.max(0, s.y(b[2]) - s.y(b[3]))} fill={mixFill(c.n0, c.n1)} fillOpacity={0.12} />
          )
          return (
            <>
              {box(L, r.l)}
              {box(R, r.r)}
              <Dots s={s} pts={pts} />
              {axis === 0 ? (
                <>
                  <line x1={s.x(t)} x2={s.x(t)} y1={s.y(-3)} y2={s.y(3)} stroke="var(--ink)" strokeWidth={1.6} />
                  <text x={s.x(t) - 8} y={s.y(2.75)} textAnchor="end" style={{ ...small, fill: 'var(--ink-2)' }}>
                    {sideLabel(r.l)}
                  </text>
                  <text x={s.x(t) + 8} y={s.y(2.75)} style={{ ...small, fill: 'var(--ink-2)' }}>
                    {sideLabel(r.r)}
                  </text>
                  <Handle s={s} x={t} y={-2.6} shape="square" color="var(--ink)" label={`Threshold on x₁, ${t.toFixed(2)}`} onMove={(x) => set((o) => ({ ...o, t: +x.toFixed(2) }))} />
                </>
              ) : (
                <>
                  <line x1={s.x(-3)} x2={s.x(3)} y1={s.y(t)} y2={s.y(t)} stroke="var(--ink)" strokeWidth={1.6} />
                  <text x={s.x(2.9)} y={s.y(t) + 16} textAnchor="end" style={{ ...small, fill: 'var(--ink-2)' }}>
                    {sideLabel(r.l)}
                  </text>
                  <text x={s.x(2.9)} y={s.y(t) - 8} textAnchor="end" style={{ ...small, fill: 'var(--ink-2)' }}>
                    {sideLabel(r.r)}
                  </text>
                  <Handle s={s} x={-2.6} y={t} shape="square" color="var(--ink)" label={`Threshold on x₂, ${t.toFixed(2)}`} onMove={(_, y) => set((o) => ({ ...o, t: +y.toFixed(2) }))} />
                </>
              )}
            </>
          )
        }}
      </Plot>
      <div style={{ fontSize: 12.5, color: 'var(--ink-3)', margin: '8px 0 0' }}>Information gain for every threshold on {AX[axis]}</div>
      <Plot dom={[-3, 3, 0, gmax]} aspect={3.4} maxH={150} label="Information gain as a function of the threshold" xlabel={`threshold on ${AX[axis]}`} ylabel="gain">
        {(s) => (
          <>
            <path d={pathOf(s, curve) + `L${s.x(3)} ${s.y(0)}L${s.x(-3)} ${s.y(0)}Z`} fill="color-mix(in oklab, var(--cd) 12%, transparent)" stroke="none" />
            <path d={pathOf(s, curve)} fill="none" stroke="var(--cd)" strokeWidth={1.5} />
            <circle cx={s.x(bestHere[0])} cy={s.y(bestHere[1])} r={6} fill="none" stroke="var(--cd)" />
            <text x={s.x(bestHere[0])} y={s.y(bestHere[1]) - 10} textAnchor="middle" style={{ ...small, fill: 'var(--cd)' }}>
              best on {AX[axis]}
            </text>
            <line x1={s.x(t)} x2={s.x(t)} y1={s.y(0)} y2={s.y(gmax)} stroke="var(--ink)" strokeDasharray="3 3" />
            <circle cx={s.x(t)} cy={s.y(r.gain)} r={4} fill="var(--ink)" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Greedy growth ---------- */

/** Node positions for the diagram: leaves of the visible tree spaced evenly, parents centred over children. */
function layout(root: Node, maxD: number) {
  const pos = new Map<number, { x: number; d: number }>()
  let leaf = 0
  const place = (n: Node): number => {
    const x = n.kids && n.depth < maxD ? (place(n.kids[0]) + place(n.kids[1])) / 2 : leaf++
    pos.set(n.id, { x, d: n.depth })
    return x
  }
  place(root)
  return { pos, width: Math.max(1, leaf) }
}

function TreeDiagram({ root, newest }: { root: Node; newest: number }) {
  const MAXD = 4
  const { pos, width } = layout(root, MAXD)
  const shown = nodes(root).filter((n) => n.depth <= MAXD)
  const deeper = nodes(root).some((n) => n.depth > MAXD)
  const W = 600
  const dy = 50
  const H = (Math.min(MAXD, Math.max(...shown.map((n) => n.depth))) + 1) * dy + 6
  const X = (x: number) => ((x + 0.5) / width) * W
  const bw = Math.min(46, (W / width) * 0.8)
  return (
    <svg viewBox={`0 0 ${W} ${H + (deeper ? 14 : 0)}`} width="100%" role="img" aria-label="The tree as a diagram: each node shows its blue and red counts" style={{ display: 'block' }}>
      {shown.map((n) =>
        n.kids && n.depth < MAXD
          ? n.kids.map((k) => <line key={`${n.id}-${k.id}`} x1={X(pos.get(n.id)!.x)} y1={n.depth * dy + 22} x2={X(pos.get(k.id)!.x)} y2={k.depth * dy + 6} stroke="var(--rule)" strokeWidth={1.2} />)
          : null,
      )}
      {shown.map((n) => {
        const p = pos.get(n.id)!
        const tot = n.n0 + n.n1 || 1
        const x = X(p.x) - bw / 2
        const y = p.d * dy + 6
        const isNew = n.split?.order === newest
        return (
          <g key={n.id}>
            <rect x={x} y={y} width={(bw * n.n0) / tot} height={11} fill="var(--cb)" fillOpacity={0.85} />
            <rect x={x + (bw * n.n0) / tot} y={y} width={(bw * n.n1) / tot} height={11} fill="var(--ca)" fillOpacity={0.85} />
            <rect x={x} y={y} width={bw} height={11} fill="none" stroke={isNew ? 'var(--ink)' : 'var(--rule)'} strokeWidth={isNew ? 1.8 : 1} />
            {n.split && n.depth < 3 && (
              <text x={X(p.x)} y={y + 23} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-2)' }}>
                {`${AX[n.split.a]} < ${n.split.t.toFixed(2)}`}
              </text>
            )}
          </g>
        )
      })}
      {deeper && (
        <text x={W - 4} y={H + 10} textAnchor="end" style={small}>
          deeper levels continue below (not drawn)
        </text>
      )}
    </svg>
  )
}

function DepthChart({ rows, depth }: { rows: { d: number; tr: number; te: number }[]; depth: number }) {
  const last = rows[rows.length - 1]
  return (
    <Plot dom={[0, 10, 0.5, 1.02]} aspect={1.8} maxH={150} label="Training and test accuracy for each depth limit" xlabel="max depth" ylabel="accuracy">
      {(s) => (
        <>
          <line x1={s.x(depth)} x2={s.x(depth)} y1={s.y(0.5)} y2={s.y(1.02)} stroke="var(--ce)" strokeDasharray="3 3" />
          <path d={pathOf(s, rows.map((r) => [r.d, r.tr]))} fill="none" stroke="var(--ink-3)" strokeWidth={1.3} strokeDasharray="4 3" />
          <path d={pathOf(s, rows.map((r) => [r.d, r.te]))} fill="none" stroke="var(--cd)" strokeWidth={1.7} />
          <circle cx={s.x(depth)} cy={s.y(rows[depth].te)} r={3.5} fill="var(--cd)" />
          <text x={s.x(10) - 3} y={s.y(last.tr) - 5} textAnchor="end" style={small}>
            train
          </text>
          <text x={s.x(10) - 3} y={s.y(last.te) + 13} textAnchor="end" style={{ ...small, fill: 'var(--cd)' }}>
            test
          </text>
        </>
      )}
    </Plot>
  )
}

export function GrowFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('trees-grow', { depth: 3, crit: 'entropy' as Crit, seed: 8, test: false })
  const [steps, setSteps] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const train = useMemo(() => tdata(st.seed, 60), [st.seed])
  const test = useMemo(() => tdata(st.seed + 1000, 300), [st.seed])
  const full = useMemo(() => grow(train, st.depth, st.crit), [train, st.depth, st.crit])
  const rows = useMemo(() => Array.from({ length: 11 }, (_, d) => {
    const t = grow(train, d, st.crit)
    return { d, tr: accuracy(t, train), te: accuracy(t, test) }
  }), [train, test, st.crit])
  const total = nSplits(full)
  const k = Math.min(steps ?? total, total)
  const tree = prune(full, k)
  const [gk] = useGlide([k], 0.5)
  const prog = Math.max(0, Math.min(1, gk - (k - 1)))
  const lv = leaves(tree)
  useLoop(() => (k >= total ? (setPlaying(false), setSteps(null)) : setSteps(k + 1)), playing, 1.4)
  const restart = () => (setPlaying(false), setSteps(null))
  return (
    <Figure
      no={no}
      title="Greedy growth: each split cuts one rectangle in two"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{max depth}" value={st.depth} min={0} max={10} step={1} digits={0} color="var(--ce)" onChange={(v) => (restart(), set((s) => ({ ...s, depth: Math.round(v) })))} />
          <Readout
            rows={[
              ['Splits made', `${k} of ${total}`],
              ['Leaves (rectangles)', lv.length],
              ['Training accuracy', `${fmt(accuracy(tree, train) * 100, 0)}%`],
              [<span key="t" className="c-d">Test accuracy (300 new points)</span>, `${fmt(accuracy(tree, test) * 100, 0)}%`],
            ]}
          />
          <DepthChart rows={rows} depth={st.depth} />
          <Seg value={st.crit} label="Impurity" options={[{ v: 'entropy' as Crit, l: 'Entropy' }, { v: 'gini' as Crit, l: 'Gini' }]} onChange={(c) => (restart(), set((s) => ({ ...s, crit: c })))} />
          <Toggle checked={st.test} onChange={(b) => set((s) => ({ ...s, test: b }))}>
            Show test points
          </Toggle>
          <div className="hint">Each rectangle is a leaf, shaded by its majority and its purity. Past depth 3 the new rectangles mostly wrap single noisy points: training accuracy climbs, test accuracy falls.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && k >= total && setSteps(0), setPlaying(p))} onStep={() => setSteps(k >= total ? 0 : k + 1)} stepLabel="Next split" onReset={restart} counter={`split ${k} of ${total}`} />
          <button className="btn ghost" onClick={() => (restart(), set((s) => ({ ...s, seed: s.seed + 1 })))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
        </>
      }
    >
      <Plot dom={[-3, 3, -3, 3]} equal maxH={430} label="The plane partitioned into leaf rectangles by the tree" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {lv.map((l) => {
              const [x0, x1, y0, y1] = l.box
              const n = l.n0 + l.n1
              const pur = n ? Math.abs(l.n1 - l.n0) / n : 0
              return <rect key={l.id} x={s.x(x0)} y={s.y(y1)} width={s.x(x1) - s.x(x0)} height={s.y(y0) - s.y(y1)} fill={n ? COL[l.n1 > l.n0 ? 1 : 0] : 'transparent'} fillOpacity={0.05 + 0.2 * pur} style={{ transition: 'fill-opacity 300ms' }} />
            })}
            {nodes(tree)
              .filter((n) => n.split && n.kids)
              .map((n) => {
                const sp = n.split!
                const [x0, x1, y0, y1] = n.box
                const f = sp.order === k - 1 ? prog : 1
                const w = Math.max(0.8, 2.2 - 0.35 * n.depth)
                return sp.a === 0 ? (
                  <line key={n.id} x1={s.x(sp.t)} x2={s.x(sp.t)} y1={s.y(y0)} y2={s.y(y0 + (y1 - y0) * f)} stroke="var(--ink)" strokeWidth={w} />
                ) : (
                  <line key={n.id} x1={s.x(x0)} x2={s.x(x0 + (x1 - x0) * f)} y1={s.y(sp.t)} y2={s.y(sp.t)} stroke="var(--ink)" strokeWidth={w} />
                )
              })}
            {st.test && (
              <g pointerEvents="none">
                {test.map((p, i) => (
                  <circle key={i} cx={s.x(p.x)} cy={s.y(p.y)} r={2.4} fill="none" stroke={COL[p.c]} strokeWidth={1} strokeOpacity={0.8} />
                ))}
              </g>
            )}
            <Dots s={s} pts={train} />
          </>
        )}
      </Plot>
      <div style={{ fontSize: 12.5, color: 'var(--ink-3)', margin: '10px 0 4px' }}>The same tree as a flowchart. Each bar shows a node’s blue and red counts; the outlined node is the newest split.</div>
      <TreeDiagram root={tree} newest={k - 1} />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SplitFigure />
    <GrowFigure />
  </>
)

export default function Trees() {
  return (
    <>
      <Question>How can a model learn a flowchart of yes-or-no questions from data, and how does it decide which question to ask first?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A decision tree plays twenty questions with your data. “Is <M>{'x_1 < 0.3'}</M>?” If yes, go left; if no, go right; then ask another question, until you reach a <em>leaf</em> that predicts
          the majority class of the training points that ended up there. Each question cuts the plane with one vertical or horizontal line, so the leaves are rectangles.
        </p>
        <p>
          A good question leaves each side as one-coloured as possible. We measure how mixed a group is with an <strong>impurity</strong>: the <Term t="entropy">entropy</Term> from the earlier
          lesson, or a cheaper cousin called Gini. <strong>Information gain</strong> is how much a question lowers impurity.
        </p>
      </Section>

      <Predict
        prompt="Drag the split line across the data. Where will the information gain be highest?"
        answer={1}
        options={['Where both sides hold the same number of points', 'Where each side is as one-coloured as possible', 'At the edge, where one side is empty']}
        reveal="An empty side gives zero gain: nothing was learned. Equal counts do not matter by themselves; purity does. Watch the green curve under the plot."
      />
      <SplitFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Take a group of <M>n</M> points of which a share <M>p</M> are red. Its impurity is either the binary entropy (in bits) or the Gini impurity:
        </p>
        <MB>{'H(p) = -p\\log_2 p - (1-p)\\log_2(1-p), \\qquad G(p) = 2p(1-p)'}</MB>
        <p>
          Both are 0 for a pure group (<M>{'p = 0'}</M> or <M>{'p = 1'}</M>) and largest for a 50/50 mix. Entropy is the average number of yes-or-no questions needed per point to name the colours, when many points are asked about together as cleverly as possible;
          Gini is the chance that two points drawn at random (putting the first back before drawing the second) have different colours.
        </p>
        <p>
          A split sends <M>{'n_L'}</M> points left (red share <M>{'p_L'}</M>) and <M>{'n_R'}</M> right (red share <M>{'p_R'}</M>). Writing <M>I</M> for whichever impurity you chose:
        </p>
        <MB>{'\\text{IG} = \\underbrace{I(p)}_{\\text{before}} - \\underbrace{\\Big(\\tfrac{n_L}{n}\\,I(p_L) + \\tfrac{n_R}{n}\\,I(p_R)\\Big)}_{\\text{after, weighted by size}}'}</MB>
        <p>
          In words: impurity before the split, minus the average impurity after it, where each side counts in proportion to how many points it holds. The weights stop a tiny side from looking
          important just because it is pure. To grow a tree, try every threshold on every feature (only midpoints between neighbouring data values can differ), keep the one with the largest gain,
          and repeat on each side.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Choose <b>Worked example</b> in Figure 1. Ten points, 5 blue and 5 red, split at <M>{'x_1 < 0'}</M>: the left side gets 4 blue and 1 red, the right side 1 blue and 4 red.
          </p>
          <ol>
            <li>
              Parent: <M>{'p = 0.5'}</M>, so <M>{'H = 1'}</M> bit.
            </li>
            <li>
              Left: <M>{'p_L = 0.2'}</M>, so <M>{'H(0.2) = 0.2\\log_2 5 + 0.8\\log_2 1.25 \\approx 0.464 + 0.258 = 0.722'}</M> bits. The right side (<M>{'p_R = 0.8'}</M>) also gives 0.722.
            </li>
            <li>
              Weighted after: <M>{'\\tfrac{5}{10}(0.722) + \\tfrac{5}{10}(0.722) = 0.722'}</M>.
            </li>
            <li>
              Gain: <M>{'1 - 0.722 = 0.278'}</M> bits. With Gini: <M>{'G(0.5) = 0.5'}</M>, <M>{'G(0.2) = 2(0.2)(0.8) = 0.32'}</M>, so the gain is <M>{'0.5 - 0.32 = 0.18'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Switch between Entropy and Gini in the figure and read both values in the live equation.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why a split never makes things worse">
        <p>The chord picture in Figure 1 is a proof. It needs one fact about the parent’s red share:</p>
        <Steps
          rows={[
            ['p = \\tfrac{n_L}{n}\\,p_L + \\tfrac{n_R}{n}\\,p_R', 'Count reds: the parent’s reds are the left reds plus the right reds. Divide by n.'],
            ['\\Big(p,\\; \\tfrac{n_L}{n} I(p_L) + \\tfrac{n_R}{n} I(p_R)\\Big) \\text{ lies on the chord}', 'Averaging two points with weights n_L/n and n_R/n lands on the segment joining them. Its height is the weighted impurity after the split (the hollow dot).'],
            ['I(p) \\;\\ge\\; \\tfrac{n_L}{n} I(p_L) + \\tfrac{n_R}{n} I(p_R)', 'H and G are concave: they bulge upward like a hill, so the curve is never below a chord drawn between two of its points.'],
            ['\\text{IG} \\ge 0, \\text{ with equality only when } p_L = p_R', 'The gain is the vertical gap between curve and chord (the green segment). It closes only when both sides keep the parent’s mix.'],
          ]}
        />
        <Deeper title="Where Gini’s formula comes from">
          <p>For two classes Gini impurity is defined as 1 minus the sum of squared class shares. Simplify:</p>
          <Steps
            rows={[
              ['G = 1 - p^2 - (1-p)^2', 'Definition: the chance that two random draws (with replacement) differ is 1 minus the chance they match.'],
              ['= 1 - p^2 - (1 - 2p + p^2)', 'Expand (1 − p)².'],
              ['= 2p - 2p^2 = 2p(1-p)', 'Collect terms. A parabola with its peak 0.5 at p = 0.5, close in shape to entropy but cheaper (no logarithms).'],
            ]}
          />
        </Deeper>
      </Section>

      <Section id="grow" no="§5" title="Growing a tree, and knowing when to stop">
        <p>
          Repeating the best split on every new piece is called <strong>greedy</strong> growth: each step takes the best question available now, without planning ahead. Press Play in Figure 2 to watch
          the plane get cut, one rectangle at a time, in the order the algorithm chooses.
        </p>
        <GrowFigure no="2" />
        <p>
          Raise the depth limit and watch the chart. Training accuracy climbs to 100% because the tree keeps carving rectangles until every leaf is pure, including leaves around single mislabelled
          points. Turn on the test points: those slivers misclassify new data. That is <Term t="overfit">overfitting</Term>, and the cures are a depth limit chosen on held-out data, pruning, or
          averaging many trees.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Random forests and gradient boosting.</strong> A single deep tree overfits, but averages of hundreds of trees (random forests) or sums of small trees fitted one after another
            (gradient boosting, as in XGBoost and LightGBM) are among the strongest methods for tabular data.
          </p>
          <p>
            <strong>Feature importance.</strong> Adding up the information gain each feature contributes across all its splits, with each split weighted by the share of points that reach it, gives a quick ranking of which inputs the model relies on.
          </p>
          <p style={{ margin: 0 }}>
            <strong>No scaling needed.</strong> A split only asks whether a value is below a threshold, so stretching a feature’s units changes nothing. Compare k-nearest neighbours, where units
            change the distances.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Choosing depth by training accuracy.</strong> A deep enough tree reaches 100% on its training data unless two points with the same inputs carry different labels. Judge depth on data the tree has not seen.
            </>,
            <>
              <strong>Assuming greedy means optimal.</strong> On XOR-shaped data no single split has any gain, yet two levels of splits classify perfectly. The greedy rule can stall or pick a poor first question.
            </>,
            <>
              <strong>Forgetting the weights.</strong> Without the <M>{'n_L/n'}</M> and <M>{'n_R/n'}</M> factors, peeling off one point into a pure side would look like a great split.
            </>,
            <>
              <strong>Expecting diagonal boundaries.</strong> Every cut is parallel to an axis, so a diagonal boundary becomes a staircase of many small splits.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="h75"
          prompt="A leaf holds 3 red and 1 blue point. What is its entropy in bits? Give three decimals."
          answer={0.8113}
          tol={0.003}
          hint="p = 0.75. Compute −0.75 log₂ 0.75 − 0.25 log₂ 0.25."
          solution={<M>{'0.75(0.415) + 0.25(2) = 0.311 + 0.5 = 0.811'}</M>}
        />
        <NumQ
          id="gini"
          prompt="A node has 3 red and 3 blue points. A split sends 2 red left, and 1 red plus 3 blue right. What is the Gini gain?"
          answer={0.25}
          tol={0.01}
          hint="Parent G = 0.5. Left is pure (G = 0). Right has p = 1/4, so G = 2(1/4)(3/4). Weight each side by its share of the 6 points."
          solution={<M>{'0.5 - \\big(\\tfrac26\\cdot 0 + \\tfrac46\\cdot 0.375\\big) = 0.5 - 0.25 = 0.25'}</M>}
        />
        <MCQ
          id="xor"
          prompt="Red points fill the top-left and bottom-right quadrants, blue the other two (an XOR pattern). What is the information gain of the split x₁ < 0?"
          choices={[
            { t: 'About 0', ok: true, why: 'Each side still holds one red and one blue quadrant, so p_L = p_R = 0.5 and the chord touches the curve. Yet a second split on x₂ makes both sides pure: greedy search can miss this.' },
            { t: 'About 0.5 bits', why: 'Gain needs the two sides to differ in their red share. Here both sides are still 50/50.' },
            { t: '1 bit, the maximum', why: 'That would require both sides to become pure, which a single vertical line cannot do for XOR.' },
          ]}
        />
        <MCQ
          id="overfit"
          prompt="At depth 10 training accuracy is 100%, but test accuracy fell from 79% at depth 3 to 65%. What is the best explanation?"
          choices={[
            { t: 'The tree needs to be deeper still', why: 'It is already pure on the training data; more depth cannot add anything except more splits around noise.' },
            { t: 'The extra splits fit noise in the training data', ok: true, why: 'Deep leaves wrap individual mislabelled points. Those rectangles carry wrong labels into regions where new data mostly has the other class.' },
            { t: 'Entropy is the wrong criterion; Gini would fix it', why: 'The two criteria pick very similar splits. The problem is how far the tree grows, not how it scores splits.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Information gain measured how much a split tells you about the label. Mutual information generalizes that idea: how much knowing any one variable reduces uncertainty about another.
      </Callout>
    </>
  )
}
