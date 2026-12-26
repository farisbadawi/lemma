import { useMemo, useRef, useState } from 'react'
import { adjacency, history, hops, meanAdj, propagate, spread, toggleEdge, type Edge } from '../math/gnn'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { easeOut, REDUCED } from '../ui/motion'
import { Plot, pathOf } from '../ui/Plot'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const NAMES = 'ABCDEFG'
const N = 7
const POS0: [number, number][] = [[64, 172], [170, 88], [170, 256], [286, 172], [400, 88], [400, 256], [516, 88]]
const EDGES0: Edge[] = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6]]
const WPRE: Record<string, number[][]> = { Identity: [[1, 0], [0, 1]], Swap: [[0, 1], [1, 0]], Mix: [[0.5, 0.5], [0.5, 0.5]], Rotate: [[0, 1], [-1, 0]] }
const R = 23

type Feat = 'one' | 'random'
type St = { pos: [number, number][]; edges: Edge[]; focus: number; dims: 1 | 2; w: number; Wname: string; relu: boolean; feat: Feat }
const INIT: St = { pos: POS0, edges: EDGES0, focus: 0, dims: 1, w: 1, Wname: 'Identity', relu: false, feat: 'one' }

function initialH(s: St): number[][] {
  if (s.feat === 'random') {
    const r = mulberry32(9)
    return Array.from({ length: N }, () => Array.from({ length: s.dims }, () => +r().toFixed(2)))
  }
  const d = hops(N, s.edges, s.focus)
  const far = d.reduce((b, v, i) => (isFinite(v) && v >= d[b] ? i : b), s.focus)
  return Array.from({ length: N }, (_, i) => (s.dims === 1 ? [i === s.focus ? 1 : 0] : [i === s.focus ? 1 : 0, i === far && far !== s.focus ? 1 : 0]))
}
/** Fill for one channel: blue (or violet for channel 2) by size relative to the largest; negatives in grey. */
const chan = (v: number, mx: number, c: string) => {
  const t = Math.min(1, Math.abs(v) / (mx || 1))
  return t < 0.004 ? 'var(--paper-2)' : `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : c} ${Math.round(12 + 80 * t)}%, var(--sheet))`
}

export function GNNFigure({ no }: { no?: string }) {
  const [st, set, resetAll] = usePersistent<St>('gnn-fig1', INIT)
  const fresh = (s: St) => {
    const H = initialH(s)
    return { H, k: 0, hist: [spread(H)] }
  }
  const [run, setRun] = useState(() => fresh(st))
  const [sel, setSel] = useState<number | null>(null)
  const [anim, setAnim] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const svg = useRef<SVGSVGElement>(null)
  const drag = useRef<{ i: number; moved: boolean; x: number; y: number } | null>(null)
  const A = adjacency(N, st.edges)
  const Ah = meanAdj(A)
  const W = st.dims === 1 ? [[st.w]] : WPRE[st.Wname]
  const d = hops(N, st.edges, st.focus)
  const { H, k } = run
  const next = propagate(Ah, H, W, st.relu)
  const restart = (s: St) => (setPlaying(false), setAnim(null), setRun(fresh(s)))
  const update = (patch: Partial<St>, restartRun = true) => {
    const s = { ...st, ...patch }
    set(s)
    if (restartRun) restart(s)
  }
  const apply = (n = 1) =>
    setRun((r) => {
      let Hc = r.H
      const hist = [...r.hist]
      for (let i = 0; i < n; i++) (Hc = propagate(Ah, Hc, W, st.relu), hist.push(spread(Hc)))
      return { H: Hc, k: r.k + n, hist }
    })
  const startStep = () => (REDUCED ? apply() : setAnim(0))
  useLoop(
    () => {
      if (anim === null) return playing && startStep()
      if (anim + 0.03 >= 1) (setAnim(null), apply())
      else setAnim(anim + 0.03)
    },
    anim !== null || playing,
    60,
  )
  const toSvg = (e: React.PointerEvent) => {
    const p = svg.current!.createSVGPoint()
    p.x = e.clientX
    p.y = e.clientY
    const q = p.matrixTransform(svg.current!.getScreenCTM()!.inverse())
    return [Math.max(R + 4, Math.min(590 - R - 4, q.x)), Math.max(R + 18, Math.min(340 - R - 4, q.y))] as [number, number]
  }
  const click = (i: number) => {
    if (sel === null) return setSel(i)
    if (sel !== i) update({ edges: toggleEdge(st.edges, sel, i) })
    setSel(null)
  }
  const mx = [0, 1].map((c) => Math.max(1e-9, ...H.map((h) => Math.abs(h[c] ?? 0))))
  const p = anim === null ? 0 : easeOut(Math.min(1, anim / 0.8))
  const f = st.focus
  const nb = A[f].map((v, j) => (v ? j : -1)).filter((j) => j >= 0)
  const mean = H[0].map((_, c) => (H[f][c] + nb.reduce((s, j) => s + H[j][c], 0)) / (nb.length + 1))
  const vec = (v: number[]) => (v.length === 1 ? fmt(v[0]) : `(${v.map((x) => fmt(x)).join(', ')})`)
  const live =
    st.dims === 1
      ? `\\begin{aligned} \\cd{h_${NAMES[f]}'} &= \\tfrac{1}{${nb.length} + 1}\\big(\\cb{h_${NAMES[f]}} ${nb.map((j) => ` + \\cb{h_${NAMES[j]}}`).join('')}\\big)\\,\\ca{w} \\\\ &= \\tfrac{1}{${nb.length + 1}}\\big(${[f, ...nb].map((j) => fmt(H[j][0])).join(' + ')}\\big)\\cdot ${fmt(st.w)} = \\cd{${fmt(next[f][0], 3)}} \\end{aligned}`
      : `\\begin{aligned} \\mathbf m_${NAMES[f]} &= \\tfrac{1}{${nb.length + 1}}\\big(\\cb{\\mathbf h_${NAMES[f]}} ${nb.map((j) => ` + \\cb{\\mathbf h_${NAMES[j]}}`).join('')}\\big) = ${vec(mean)} \\\\ \\cd{\\mathbf h_${NAMES[f]}'} &= \\mathbf m_${NAMES[f]}\\,\\ca{W} = \\cd{${vec(next[f])}} \\end{aligned}`
  return (
    <Figure
      no={no}
      title="Message passing: every node averages its neighbourhood, then applies a shared weight"
      actions={
        <button className="btn ghost" onClick={() => (resetAll(), restart(INIT), setSel(null))}>
          <Icon name="reset" size={13} /> Reset graph
        </button>
      }
      side={
        <>
          <Seg value={st.dims} label="Feature size" options={[{ v: 1, l: '1 number' }, { v: 2, l: '2 numbers' }]} onChange={(dims) => update({ dims })} />
          {st.dims === 1 ? (
            <Slider label="\ca{w}\ \text{(shared weight)}" value={st.w} min={-1.5} max={1.5} color="var(--ca)" onChange={(w) => update({ w }, false)} />
          ) : (
            <div className="ctl">
              <span>
                Weight matrix <M>{'\\ca{W}'}</M>
              </span>
              <Seg value={st.Wname} label="Weight matrix" options={Object.keys(WPRE).map((v) => ({ v, l: v }))} onChange={(Wname) => update({ Wname }, false)} />
            </div>
          )}
          <Toggle checked={st.relu} onChange={(relu) => update({ relu }, false)}>
            ReLU after each layer
          </Toggle>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout
            rows={[
              ['Layers applied k', String(k)],
              [<Key c="ce">{'\\text{nodes within } k \\text{ hops of } ' + NAMES[f]}</Key>, String(d.filter((v) => v <= k).length)],
              ['Relative spread', fmt(run.hist[run.hist.length - 1], 3)],
            ]}
          />
          <Plot dom={[0, Math.max(10, k), 0, Math.max(1, ...run.hist)]} aspect={1.9} maxH={120} xlabel="layer k" ylabel="spread" label="Relative spread of node features after each layer">
            {(s) => <path d={pathOf(s, run.hist.map((v, i) => [i, v]))} fill="none" stroke="var(--ce)" strokeWidth={1.8} />}
          </Plot>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={startStep} stepLabel="One layer" onReset={() => restart(st)} counter={`k = ${k}`} disabled={anim !== null && !playing} />
          <button className="btn" onClick={() => (setPlaying(false), setAnim(null), apply(30))}>
            Apply 30 layers
          </button>
          <Seg value={st.focus} label="Focus node" options={Array.from({ length: N }, (_, i) => ({ v: i, l: NAMES[i] }))} onChange={(focus) => update({ focus })} />
          <Seg value={st.feat} label="Starting features" options={[{ v: 'one', l: 'One source' }, { v: 'random', l: 'Random' }]} onChange={(feat) => update({ feat })} />
        </>
      }
    >
      <svg
        ref={svg}
        viewBox="0 0 590 340"
        width="100%"
        role="img"
        aria-label="Editable graph of seven nodes; node colour shows its feature"
        style={{ display: 'block', touchAction: 'none', userSelect: 'none' }}
        onPointerDown={(e) => e.target === e.currentTarget && setSel(null)}
      >
        {st.edges.map(([i, j]) => (
          <line key={`${i}-${j}`} x1={st.pos[i][0]} y1={st.pos[i][1]} x2={st.pos[j][0]} y2={st.pos[j][1]} stroke="var(--ink-3)" strokeWidth={1.5} />
        ))}
        {st.pos.map((q, i) =>
          d[i] <= k && i !== f ? <circle key={'hop' + i} cx={q[0]} cy={q[1]} r={R + 7} fill="none" stroke="var(--ce)" strokeWidth={1.4} strokeDasharray="4 3" style={{ transition: 'opacity 300ms' }} /> : null,
        )}
        <circle cx={st.pos[f][0]} cy={st.pos[f][1]} r={R + 7} fill="none" stroke="var(--ce)" strokeWidth={2.2} />
        {anim !== null &&
          st.edges.flatMap(([i, j]) =>
            [[i, j], [j, i]].map(([a, b]) => (
              <circle
                key={`m${a}-${b}`}
                cx={st.pos[a][0] + (st.pos[b][0] - st.pos[a][0]) * p * 0.82}
                cy={st.pos[a][1] + (st.pos[b][1] - st.pos[a][1]) * p * 0.82}
                r={5}
                fill={chan(H[a][0], mx[0], 'var(--cb)')}
                stroke="var(--ink-3)"
                strokeWidth={0.6}
                opacity={1 - Math.max(0, (anim - 0.8) / 0.2)}
              />
            )),
          )}
        {st.pos.map((q, i) => (
          <g
            key={i}
            tabIndex={0}
            role="button"
            aria-label={`Node ${NAMES[i]}, feature ${vec(H[i])}${sel === i ? ', selected' : ''}`}
            style={{ cursor: 'pointer', outline: 'none' }}
            onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), click(i))}
            onPointerDown={(e) => {
              e.stopPropagation()
              ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
              drag.current = { i, moved: false, x: e.clientX, y: e.clientY }
            }}
            onPointerMove={(e) => {
              const g = drag.current
              if (!g || g.i !== i) return
              if (!g.moved && Math.hypot(e.clientX - g.x, e.clientY - g.y) < 4) return
              g.moved = true
              const xy = toSvg(e)
              set((s) => ({ ...s, pos: s.pos.map((o, m) => (m === i ? xy : o)) }))
            }}
            onPointerUp={() => {
              if (drag.current && !drag.current.moved) click(i)
              drag.current = null
            }}
          >
            {st.dims === 1 ? (
              <circle cx={q[0]} cy={q[1]} r={R} fill={chan(H[i][0], mx[0], 'var(--cb)')} style={{ transition: 'fill 280ms' }} />
            ) : (
              <>
                <path d={`M${q[0]} ${q[1] - R}A${R} ${R} 0 0 0 ${q[0]} ${q[1] + R}Z`} fill={chan(H[i][0], mx[0], 'var(--cb)')} style={{ transition: 'fill 280ms' }} />
                <path d={`M${q[0]} ${q[1] - R}A${R} ${R} 0 0 1 ${q[0]} ${q[1] + R}Z`} fill={chan(H[i][1], mx[1], 'var(--ce)')} style={{ transition: 'fill 280ms' }} />
              </>
            )}
            <circle cx={q[0]} cy={q[1]} r={R} fill="none" stroke={sel === i ? 'var(--ink)' : 'var(--ink-3)'} strokeWidth={sel === i ? 2.6 : 1} />
            <text x={q[0]} y={q[1] - R - 12} textAnchor="middle" style={{ font: '600 13px var(--sans)', fill: i === f ? 'var(--ce)' : 'var(--ink-2)' }}>
              {NAMES[i]}
            </text>
            {st.dims === 1 ? (
              <text x={q[0]} y={q[1] + 4} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ink)' }}>
                {fmt(H[i][0])}
              </text>
            ) : (
              [0, 1].map((c) => (
                <text key={c} x={q[0] + (c ? 11 : -11)} y={q[1] + 4} textAnchor="middle" style={{ font: '500 9.5px var(--mono)', fill: 'var(--ink)' }}>
                  {fmt(H[i][c], 1)}
                </text>
              ))
            )}
          </g>
        ))}
        <text x={8} y={332} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          {sel === null ? 'Click two nodes to add or remove an edge. Drag a node to move it.' : `Node ${NAMES[sel]} selected: click another node to toggle the edge (editing restarts at k = 0).`}
        </text>
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, marginTop: 10, justifyContent: 'center' }}>
        <MatrixView A={Ah} rows={NAMES.split('')} cols={NAMES.split('')} cell={32} digits={2} color="var(--ce)" highlight={(i) => i === f} label={<M>{'\\hat A = \\tilde D^{-1}(A + I)'}</M>} />
        <span style={{ fontSize: 18, color: 'var(--ink-3)' }}>·</span>
        <MatrixView A={H} rows={NAMES.split('')} cell={40} digits={2} color="var(--cb)" label={<M>{`\\cb{H^{(${k})}}`}</M>} />
        <span style={{ fontSize: 18, color: 'var(--ink-3)' }}>·</span>
        <MatrixView A={W} cell={40} digits={2} color="var(--ca)" label={<M>{'\\ca{W}'}</M>} />
        <span style={{ fontSize: 18, color: 'var(--ink-3)' }}>=</span>
        <MatrixView A={next} rows={NAMES.split('')} cell={40} digits={2} color="var(--cd)" highlight={(i) => i === f} label={<M>{`\\cd{H^{(${k + 1})}}`}</M>} />
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: over-smoothing as a space-time picture ---------- */

type G = { n: number; edges: Edge[]; pos: [number, number][] }
const ring = (n: number, cx: number, cy: number, r: number, a0 = 0) => Array.from({ length: n }, (_, i) => [cx + r * Math.cos(a0 + (2 * Math.PI * i) / n), cy + r * Math.sin(a0 + (2 * Math.PI * i) / n)] as [number, number])
const GRAPHS: Record<string, G> = {
  'Lesson graph': { n: 7, edges: EDGES0, pos: POS0.map(([x, y]) => [x / 2.9 + 12, y / 2.9 - 6] as [number, number]) },
  Path: { n: 7, edges: [0, 1, 2, 3, 4, 5].map((i) => [i, i + 1] as Edge), pos: Array.from({ length: 7 }, (_, i) => [18 + i * 30, 55] as [number, number]) },
  Star: { n: 7, edges: [1, 2, 3, 4, 5, 6].map((i) => [0, i] as Edge), pos: [[110, 55] as [number, number], ...ring(6, 110, 55, 40)] },
  'Two clusters': {
    n: 8,
    edges: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [4, 5], [4, 6], [4, 7], [5, 6], [5, 7], [6, 7], [3, 4]],
    pos: [[20, 30], [20, 80], [62, 30], [62, 80], [158, 30], [158, 80], [200, 30], [200, 80]],
  },
}

export function SmoothFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('gnn-smooth', { g: 'Two clusters', K: 40 })
  const g = GRAPHS[st.g]
  const H0 = useMemo(() => {
    const r = mulberry32(5)
    return Array.from({ length: g.n }, () => [+r().toFixed(2)])
  }, [g])
  const hist = useMemo(() => history(meanAdj(adjacency(g.n, g.edges)), H0, [[1]], st.K), [g, H0, st.K])
  const sp = hist.map(spread)
  const settle = sp.findIndex((v) => v < 0.01)
  const lo = Math.min(...H0.map((h) => h[0]))
  const hi = Math.max(...H0.map((h) => h[0]))
  const cellW = 560 / (st.K + 1)
  return (
    <Figure
      no={no}
      title="Over-smoothing: every layer blurs the nodes toward one shared value"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <svg viewBox="0 0 220 110" width="100%" role="img" aria-label={`The ${st.g} graph`} style={{ display: 'block' }}>
            {g.edges.map(([i, j]) => (
              <line key={`${i}-${j}`} x1={g.pos[i][0]} y1={g.pos[i][1]} x2={g.pos[j][0]} y2={g.pos[j][1]} stroke="var(--ink-3)" strokeWidth={1.2} />
            ))}
            {g.pos.map((q, i) => (
              <g key={i}>
                <circle cx={q[0]} cy={q[1]} r={9} fill={chan(H0[i][0] - lo, hi - lo, 'var(--cb)')} stroke="var(--ink-3)" strokeWidth={0.8} />
                <text x={q[0]} y={q[1] + 3.5} textAnchor="middle" style={{ font: '600 9px var(--sans)', fill: 'var(--ink)' }}>
                  {i + 1}
                </text>
              </g>
            ))}
          </svg>
          <Slider label="\text{layers } K" value={st.K} min={5} max={80} step={1} digits={0} onChange={(K) => set((s) => ({ ...s, K: Math.round(K) }))} />
          <Readout
            rows={[
              ['Spread at start', fmt(sp[0], 3)],
              ['Layers until spread < 0.01', settle < 0 ? `more than ${st.K}` : String(settle)],
            ]}
          />
        </>
      }
      foot={<Seg value={st.g} label="Graph" options={Object.keys(GRAPHS).map((v) => ({ v, l: v }))} onChange={(gname) => set((s) => ({ ...s, g: gname }))} />}
    >
      <svg viewBox={`0 0 620 ${g.n * 22 + 40}`} width="100%" role="img" aria-label="Node features (rows) after each layer (columns)" style={{ display: 'block' }}>
        {hist.map((Hk, kk) =>
          Hk.map((h, i) => (
            <rect key={`${kk}-${i}`} x={44 + kk * cellW} y={8 + i * 22} width={Math.max(1, cellW - 1)} height={20} fill={chan(h[0] - lo, hi - lo, 'var(--cb)')} style={{ transition: 'fill 300ms' }}>
              <title>{`node ${i + 1}, layer ${kk}: ${fmt(h[0], 3)}`}</title>
            </rect>
          )),
        )}
        {H0.map((_, i) => (
          <text key={i} x={36} y={22 + i * 22} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
            node {i + 1}
          </text>
        ))}
        <text x={44} y={g.n * 22 + 26} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          layer 0
        </text>
        <text x={604} y={g.n * 22 + 26} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          layer {st.K} →
        </text>
      </svg>
      <Plot dom={[0, st.K, -4, 0.2]} aspect={3.6} maxH={150} xlabel="layer k" ylabel="log₁₀ spread" label="Relative spread on a log scale">
        {(s) => (
          <>
            <line x1={s.x(0)} x2={s.x(st.K)} y1={s.y(-2)} y2={s.y(-2)} stroke="var(--ink-4)" strokeDasharray="4 4" />
            <path d={pathOf(s, sp.map((v, i) => [i, Math.max(-4, Math.log10(Math.max(v, 1e-9)))]))} fill="none" stroke="var(--ce)" strokeWidth={2} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GNNFigure />
    <SmoothFigure />
  </>
)

export default function GNN() {
  return (
    <>
      <Question>Molecules, road maps and friendships are networks, not grids or lists. How can a neural network learn from data where each item’s meaning depends on what it is connected to?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <strong>graph</strong> is a set of nodes joined by edges. Each node carries a few numbers, its <strong>features</strong>: an atom’s type, a user’s age, a road’s speed limit. A
          graph neural network updates every node using its neighbours, so a carbon atom’s representation comes to reflect the atoms bonded to it.
        </p>
        <p>
          One layer does three things. Every node sends its features to its neighbours (the messages). Every node averages what it receives together with its own features. Then every node
          multiplies the average by the same learned weight. Stack <M>k</M> layers and news travels <M>k</M> edges.
        </p>
      </Section>

      <Predict
        prompt="Only node A starts with a feature of 1; the rest hold 0. After two layers, which nodes hold a non-zero value?"
        answer={2}
        why="Each layer passes values one step along the links. After two layers the signal from A has travelled at most two steps."
        options={['Only A', 'A and its direct neighbours', 'Every node within two edges of A', 'Every node']}
        reveal="Press One layer twice and watch the dashed violet rings: they mark nodes within k hops of A, and exactly those nodes turn blue."
      />
      <GNNFigure no="1" />
      <p>
        The dots that fly along the edges are the messages, each coloured by its sender’s value. Node A has two neighbours, so it averages three numbers (theirs and its own), and its
        highlighted row of <M>{'\\hat A'}</M> holds three entries of 0.33. Make D the focus: four neighbours, five entries of 0.2.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Number the nodes <M>{'1, \\dots, n'}</M>. The <strong>adjacency matrix</strong> <M>A</M> has <M>{'A_{ij} = 1'}</M> when nodes <M>i</M> and <M>j</M> share an edge, else 0. The
          degree <M>{'d_i'}</M> counts node <M>i</M>’s neighbours <M>{'\\mathcal N(i)'}</M>. Stack the feature rows into a matrix <M>{'\\cb{H}'}</M> with one row per node, and let{' '}
          <M>{'\\ca{W}'}</M> be the learned weight matrix shared by every node.
        </p>
        <Steps
          rows={[
            ['\\mathbf m_i = \\frac{1}{d_i + 1}\\Big(\\mathbf h_i + \\sum_{j \\in \\mathcal N(i)} \\mathbf h_j\\Big)', 'Node i averages itself with its d_i neighbours: d_i + 1 vectors in all.'],
            ['\\mathbf m_i = \\sum_{j=1}^{n} \\hat A_{ij}\\,\\mathbf h_j, \\quad \\hat A_{ij} = \\frac{(A + I)_{ij}}{d_i + 1}', <>(A + I) has a 1 for every neighbour and for i itself, so summing over all j picks out exactly the vectors being averaged.</>],
            ['M = \\hat A H, \\quad \\hat A = \\tilde D^{-1}(A + I)', <>Row i of <M>{'\\hat A H'}</M> is that weighted sum. <M>{'\\tilde D'}</M> is the diagonal matrix of <M>{'d_i + 1'}</M>, so multiplying by its inverse divides each row by its count.</>],
            ['H\' = \\sigma\\big(\\hat A\\, H\\, W\\big)', <>Every node’s average is multiplied by the same <M>W</M>, then an optional nonlinearity <M>{'\\sigma'}</M> such as ReLU is applied.</>],
          ]}
        />
        <MB>{'\\cd{H^{(k+1)}} = \\sigma\\big(\\ce{\\hat A}\\, \\cb{H^{(k)}}\\, \\ca{W^{(k)}}\\big)'}</MB>
        <p>
          Read it as: average over neighbourhoods (<M>{'\\ce{\\hat A}'}</M>), then transform features (<M>{'\\ca{W}'}</M>). The graph decides who talks to whom; the weights decide what
          is said. Because <M>W</M> is shared, the same layer works on graphs of any size, just as one conv filter works on images of any size.
        </p>
        <p>
          Why <M>k</M> hops? Without weights or ReLU, <M>k</M> layers give <M>{'\\hat A^k H'}</M>. The entry <M>{'(\\hat A^k)_{ij}'}</M> is positive exactly when some walk of at most{' '}
          <M>k</M> edges joins <M>i</M> and <M>j</M>, because each factor of <M>{'\\hat A'}</M> moves one edge or stays put on the self-loop.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset the graph: one feature per node, <M>{'h_A = 1'}</M>, all others 0, <M>{'w = 1'}</M>. A’s neighbours are B and C; B’s are A and D; D’s are B, C, E and F.
          </p>
          <ol>
            <li>
              Layer 1, node A: <M>{'\\tfrac13(1 + 0 + 0) = 0.333'}</M>. Nodes B and C each see A once: <M>{'\\tfrac13(0 + 1 + 0) = 0.333'}</M>. D sees no 1 yet:{' '}
              <M>{'\\tfrac15 \\cdot 0 = 0'}</M>.
            </li>
            <li>
              Layer 2, node B averages itself, A and D: <M>{'\\tfrac13(0.333 + 0.333 + 0) = 0.222'}</M>.
            </li>
            <li>
              Layer 2, node D averages itself, B, C, E, F: <M>{'\\tfrac15(0 + 0.333 + 0.333 + 0 + 0) = 0.133'}</M>. The signal has reached two hops.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press One layer twice and compare with the node labels and the green matrix.</p>
        </Worked>
      </Section>

      <Section id="smoothing" no="§4" title="Over-smoothing">
        <p>
          Averaging is blurring. One layer mixes each node with its neighbours; many layers mix everything with everything, until every node holds the same value and the graph’s
          structure is washed out. Press <b>Apply 30 layers</b> in Figure 1: all seven nodes approach 0.143, and the spread falls toward 0.
        </p>
        <SmoothFigure no="2" />
        <p>
          Each column is one layer, each row one node. The stripes fade into a single colour from left to right. How fast depends on the graph: the Star blurs within a few layers because
          every node is at most two steps from every other, while Two clusters joined by a single edge first agree inside each cluster and only slowly agree with each other. That is why most GNNs
          use only two to four layers.
        </p>
        <Deeper title="Where the common value comes from">
          <p>
            Every row of <M>{'\\hat A'}</M> sums to 1, so <M>{'\\hat A'}</M> describes a random walk: from node <M>i</M>, step to itself or a neighbour, each with probability{' '}
            <M>{'1/(d_i + 1)'}</M>. On a connected graph, <M>{'\\hat A^k'}</M> converges to a matrix whose rows are all the same vector <M>{'\\boldsymbol\\pi'}</M>, the long-run share of
            time the walk spends at each node: <M>{'\\pi_j = (d_j + 1) / \\sum_m (d_m + 1)'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            So every node ends at <M>{'\\sum_j \\pi_j h_j'}</M>. In Figure 1 only A starts non-zero, with <M>{'d_A + 1 = 3'}</M>, and <M>{'\\sum_m (d_m + 1) = 2 \\cdot 7 + 7 = 21'}</M>{' '}
            (each edge counts twice), giving <M>{'3/21 \\approx 0.143'}</M>. The GCN paper uses the symmetric version <M>{'\\tilde D^{-1/2}(A + I)\\tilde D^{-1/2}'}</M>, which smooths
            just as fast, but towards values proportional to <M>{'\\sqrt{d_i + 1}'}</M> instead of one shared value.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Molecules and materials.</strong> Atoms are nodes, bonds are edges. GNNs predict toxicity, solubility and binding strength, and screen millions of candidate drugs or
            crystals.
          </p>
          <p>
            <strong>Recommendations and traffic.</strong> Pinterest’s PinSage runs message passing over billions of pins and boards. Google Maps has used GNNs over road segments to predict
            travel times.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Transformers are GNNs on a complete graph.</strong> In attention every token talks to every other token, and the averaging weights are computed from the features instead
            of fixed by edges. Replace <M>{'\\hat A'}</M> with the softmax attention matrix and you have the attention update.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting the self-loop.</strong> Averaging only the neighbours throws away a node’s own features. Adding <M>I</M> to <M>A</M> keeps them in the mix.
            </>,
            <>
              <strong>Summing without normalizing.</strong> With a plain sum, a hub with 1,000 neighbours gets values 1,000 times larger than a leaf. Dividing by <M>{'d_i + 1'}</M> keeps
              every node on the same scale.
            </>,
            <>
              <strong>Stacking layers like a CNN.</strong> Fifty layers of averaging erase the differences between nodes. More depth needs residual connections or other tricks against
              over-smoothing.
            </>,
            <>
              <strong>Feeding a flattened adjacency matrix to an ordinary network.</strong> Renumbering the nodes would change the input completely. Message passing gives the same answer
              for any numbering, with the outputs renumbered to match.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="node"
          prompt={
            <>
              A node with value 0.8 has three neighbours with values 0.2, 0.4 and 0.6. With mean aggregation including itself and weight <M>{'w = 2'}</M>, what is its new value?
            </>
          }
          answer={1}
          tol={0.001}
          hint="Average four numbers (its own and the three neighbours), then multiply by w."
          solution={<M>{'\\tfrac14(0.8 + 0.2 + 0.4 + 0.6)\\cdot 2 = 0.5 \\cdot 2 = 1'}</M>}
        />
        <NumQ
          id="path"
          prompt="Seven nodes form a path, 1, 2, 3, 4, 5, 6, 7 in order. Only node 1 starts non-zero. How many layers until node 7 receives any signal?"
          answer={6}
          tol={0}
          hint="Each layer moves information one edge. Count the edges between node 1 and node 7."
          solution="Node 7 is 6 edges from node 1, so it first becomes non-zero after 6 layers."
        />
        <MCQ
          id="smooth"
          prompt="A 40-layer GNN with mean aggregation gives nearly the same output for every node. What is the most direct cause?"
          choices={[
            { t: 'The learning rate is too high', why: 'This happens even with no training at all: it is a property of repeated averaging.' },
            { t: 'Averaging pulls all features together', ok: true, why: 'Â is an averaging (row-stochastic) matrix; its powers converge to identical rows, so all nodes converge.' },
            { t: 'The weight matrix W is not shared', why: 'Sharing W is standard; over-smoothing comes from Â, not from W.' },
            { t: 'The graph has too few edges', why: 'More edges usually make the blur faster, not slower. Over-smoothing happens on any connected graph.' },
          ]}
        />
        <MCQ
          id="perm"
          prompt="You renumber the nodes of a graph (same edges, same features, new labels) and run the same GNN. What happens to the outputs?"
          choices={[
            { t: 'They change unpredictably', why: 'Every operation is defined by edges and shared weights, not by node numbers.' },
            { t: 'They follow their nodes, unchanged', ok: true, why: 'Message passing is permutation-equivariant: relabelling inputs relabels outputs and changes nothing else.' },
            { t: 'They all become identical', why: 'Renumbering does not average anything; only many layers of averaging do that.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        So far every input passes through the same weights. Mixture-of-experts models instead route each input to a few specialised sub-networks chosen on the fly, letting a model grow
        huge while each input uses only a small part of it.
      </Callout>
    </>
  )
}
