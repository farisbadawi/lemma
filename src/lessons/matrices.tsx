import { useEffect, useState, type CSSProperties } from 'react'
import { det2, matmul, matvec, type Mat } from '../math/linalg'
import { F_SHAPE, columnPicture, mapPts, productTerms, projection, reflection, rotation, sameMat, scaling, shear } from '../math/matrices'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'
import { GridTransform, MatrixView } from '../ui/viz'

const I2: Mat = [[1, 0], [0, 1]]
/** Straight-line blend of two matrices: (1 − t)P + tQ. Every blend is itself linear, so grid lines stay straight throughout a morph. */
const lerpM = (P: Mat, Q: Mat, t: number): Mat => P.map((r, i) => r.map((v, j) => v + (Q[i][j] - v) * t))
const toM = (g: number[]): Mat => [[g[0], g[1]], [g[2], g[3]]]
const easeInOut = (k: number) => (k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2)

const PRESETS: Record<string, Mat> = {
  Identity: [[1, 0], [0, 1]],
  'Rotate 90°': rotation(90),
  'Rotate 30°': rotation(30),
  Scale: scaling(2, 0.5),
  Shear: shear(1),
  Reflect: reflection(0),
  Project: projection(0),
}
const MAPS = ['Rotate 90°', 'Scale', 'Shear', 'Reflect', 'Project']

/** Number for TeX: whole numbers without decimals, everything else to two places. */
const n = (v: number) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v) || 0) : fmt(v, 2))
/** A matrix as TeX; `cols` optionally wraps each column in a colour macro. */
const bm = (A: Mat, cols?: string[]) => `\\begin{bmatrix}${A.map((r) => r.map((v, j) => (cols?.[j] ? `\\${cols[j]}{${n(v)}}` : n(v))).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`
const cv = (v: number[], c?: string) => `\\begin{bmatrix}${v.map((x) => (c ? `\\${c}{${n(x)}}` : n(x))).join(' \\\\ ')}\\end{bmatrix}`
const pt = (v: number[]) => `(${fmtPlain(v[0], 2)}, ${fmtPlain(v[1], 2)})`
const LBL: CSSProperties = { font: 'italic 600 14px var(--serif)' }
/** A label written on the diagram next to a point, so the figure needs no legend. */
const tag = (s: Scale, p: number[], t: string, c: string, dx = 8, dy = -8) => (
  <text x={s.x(p[0]) + dx} y={s.y(p[1]) + dy} style={{ ...LBL, fontSize: 13, fill: c, paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }}>
    {t}
  </text>
)

/** The integer grid after x ↦ Ax, drawn like GridTransform so every figure in the lesson looks the same. */
function MappedGrid({ s, A, k = 8 }: { s: Scale; A: Mat; k?: number }) {
  const T = (p: number[]) => matvec(A, p)
  const segs: number[][][] = []
  for (let i = -k; i <= k; i++) segs.push([T([i, -k]), T([i, k])], [T([-k, i]), T([k, i])])
  return (
    <g aria-hidden="true">
      {segs.map(([a, b], i) => (
        <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--cb)" strokeOpacity={0.22} />
      ))}
    </g>
  )
}

const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)

/* ---------- Figure 1: the plane under A ---------- */
export function MapFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('matrices-map', { A: [[2, -1], [1, 1]] as Mat, circle: false })
  const A = st.A
  const d = det2(A)
  // Morph: t = 0 shows the untouched plane (the identity), t = 1 shows A. Presets play the morph.
  const [t, setT] = useState(1)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setT((v) => Math.min(1, v + 1 / 80)), playing, 60)
  useEffect(() => {
    if (playing && t >= 1) setPlaying(false)
  }, [playing, t])
  const play = () => (setT(0), setPlaying(true))
  const shown = lerpM(I2, toM(useGlide(A.flat(), 0.25)), t)
  const setA = (i: number, j: number, v: number) => (setPlaying(false), setT(1), set((s) => ({ ...s, A: s.A.map((r, a) => r.map((y, b) => (a === i && b === j ? v : y))) })))
  const preset = Object.keys(PRESETS).find((k) => sameMat(PRESETS[k], A)) ?? ''
  const hint =
    Math.abs(d) < 1e-9
      ? 'The plane has been flattened: both columns lie on one line, so every point lands on that line.'
      : d < 0
        ? 'The square turned violet: A flips the plane over, like a mirror.'
        : 'Grid lines stay straight, parallel and evenly spaced, and the origin stays put. That is what makes the map linear.'
  return (
    <Figure
      no={no}
      title="A matrix moves every point of the plane"
      actions={<ResetBtn onClick={() => (reset(), setPlaying(false), setT(1))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`A = ${bm(A, ['ca', 'cb'])}`, true) }} />
          <div className="hint">Column 1: where <span className="c-a">e₁</span> lands</div>
          <Slider label="a_{11}\ \text{(its x-coordinate)}" value={A[0][0]} min={-3} max={3} step={0.1} color="var(--ca)" onChange={(v) => setA(0, 0, v)} />
          <Slider label="a_{21}\ \text{(its y-coordinate)}" value={A[1][0]} min={-3} max={3} step={0.1} color="var(--ca)" onChange={(v) => setA(1, 0, v)} />
          <div className="hint">Column 2: where <span className="c-b">e₂</span> lands</div>
          <Slider label="a_{12}\ \text{(its x-coordinate)}" value={A[0][1]} min={-3} max={3} step={0.1} color="var(--cb)" onChange={(v) => setA(0, 1, v)} />
          <Slider label="a_{22}\ \text{(its y-coordinate)}" value={A[1][1]} min={-3} max={3} step={0.1} color="var(--cb)" onChange={(v) => setA(1, 1, v)} />
          <Readout
            rows={[
              [<Key c="ca" name="Where e₁ lands">{'A\\mathbf e_1'}</Key>, pt([A[0][0], A[1][0]])],
              [<Key c="cb" name="Where e₂ lands">{'A\\mathbf e_2'}</Key>, pt([A[0][1], A[1][1]])],
              [<Key c={d < 0 ? 'ce' : 'cc'}>{'\\text{square area}'}</Key>, fmtPlain(Math.abs(d), 2)],
            ]}
          />
          <div className="hint">{hint}</div>
          <Slider label="\text{morph from } I \text{ to } A" value={t} min={0} max={1} step={0.01} color="var(--ink-2)" onChange={(v) => (setPlaying(false), setT(v))} />
          <div className="hint">At 0 nothing has moved (the identity matrix I). Every in-between stage is linear too: the grid lines never bend.</div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={play} disabled={playing}>
            <Icon name="play" size={13} /> Morph from identity
          </button>
          <Seg value={preset} label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => (set((s) => ({ ...s, A: PRESETS[k] })), play())} />
          <Toggle checked={st.circle} onChange={(b) => set((s) => ({ ...s, circle: b }))}>
            Unit circle
          </Toggle>
        </>
      }
    >
      <GridTransform A={shown} showCircle={st.circle} label="The grid of the plane after applying A, with the images of e1 and e2" />
    </Figure>
  )
}

/* ---------- Figure 2: Ax as a combination of the columns ---------- */
export function ColumnsFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('matrices-cols', { a1: [2, 1], a2: [-1, 1], x: [1, 2] })
  const A: Mat = [[st.a1[0], st.a2[0]], [st.a1[1], st.a2[1]]]
  const c = columnPicture(A, st.x)
  const [x1, x2] = st.x
  const r1 = (a: number, b: number) => [+a.toFixed(1), +b.toFixed(1)]
  const colView = `\\begin{aligned} A\\vx &= \\ce{x_1}\\ca{\\mathbf a_1} + \\ce{x_2}\\cb{\\mathbf a_2} \\\\ &= \\ce{${n(x1)}}${cv(c.a1, 'ca')} + \\ce{${n(x2)}}${cv(c.a2, 'cb')} \\\\ &= \\cd{${cv(c.end)}} \\end{aligned}`
  const rowLine = (i: number) => `(\\ca{${n(A[i][0])}})(\\ce{${n(x1)}}) + (\\cb{${n(A[i][1])}})(\\ce{${n(x2)}}) &= \\cd{${n(c.end[i])}}`
  const rowView = `\\begin{aligned} ${rowLine(0)} \\\\ ${rowLine(1)} \\end{aligned}`
  return (
    <Figure
      no={no}
      title="Same recipe, new ingredients: Ax from the columns of A"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(colView, true) }} />
          <div className="hint">Row view, one output entry per row of A:</div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(rowView, true) }} />
          <div className="hint">
            Drag the violet <M>{'\\ce{\\vx}'}</M> on the left. Drag the square handles on the right to move the columns <M>{'\\ca{\\mathbf a_1}'}</M> and <M>{'\\cb{\\mathbf a_2}'}</M>, which changes A itself.
          </div>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 12 }}>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Input: x = x₁e₁ + x₂e₂
          </div>
          <Plot dom={[-3, 3, -3, 3]} equal maxH={340} label="Input vector x, built from x1 steps along e1 and x2 steps along e2" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                <Arrow s={s} from={[0, 0]} to={[x1, 0]} color="var(--ca)" width={1.8} />
                <Arrow s={s} from={[x1, 0]} to={[x1, x2]} color="var(--cb)" width={1.8} />
                <Arrow s={s} from={[0, 0]} to={st.x} color="var(--ce)" width={2.2} />
                {tag(s, [x1 / 2, 0], 'x₁e₁', 'var(--ca)', 0, x2 >= 0 ? 16 : -8)}
                {tag(s, [x1, x2 / 2], 'x₂e₂', 'var(--cb)', x1 >= 0 ? 8 : -36, 4)}
                {tag(s, st.x, 'x', 'var(--ce)', 10, -10)}
                <Handle s={s} x={x1} y={x2} color="var(--ce)" label="Input vector x" onMove={(a, b) => set((q) => ({ ...q, x: r1(a, b) }))} />
              </>
            )}
          </Plot>
        </div>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Output: Ax = x₁a₁ + x₂a₂
          </div>
          <Plot dom={[-5, 5, -5, 5]} equal maxH={340} label="Output Ax, built tip to tail from x1 copies of column 1 and x2 copies of column 2" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                <MappedGrid s={s} A={A} />
                <Arrow s={s} from={[0, 0]} to={c.a1} color="var(--ca)" width={1.3} dash="4 3" />
                <Arrow s={s} from={[0, 0]} to={c.a2} color="var(--cb)" width={1.3} dash="4 3" />
                <Arrow s={s} from={[0, 0]} to={c.mid} color="var(--ca)" width={1.8} />
                <Arrow s={s} from={c.mid} to={c.end} color="var(--cb)" width={1.8} />
                <Arrow s={s} from={[0, 0]} to={c.end} color="var(--cd)" width={2.4} />
                {tag(s, c.a1, 'a₁', 'var(--ca)', 10, 16)}
                {tag(s, c.a2, 'a₂', 'var(--cb)', 10, 16)}
                {tag(s, [c.mid[0] / 2, c.mid[1] / 2], 'x₁a₁', 'var(--ca)', 6, 14)}
                {tag(s, [(c.mid[0] + c.end[0]) / 2, (c.mid[1] + c.end[1]) / 2], 'x₂a₂', 'var(--cb)', 8, -6)}
                {tag(s, c.end, 'Ax', 'var(--cd)', 10, -10)}
                <Handle s={s} x={c.a1[0]} y={c.a1[1]} shape="square" r={6} color="var(--ca)" label="Column a1, where e1 lands" onMove={(a, b) => set((q) => ({ ...q, a1: r1(a, b) }))} />
                <Handle s={s} x={c.a2[0]} y={c.a2[1]} shape="square" r={6} color="var(--cb)" label="Column a2, where e2 lands" onMove={(a, b) => set((q) => ({ ...q, a2: r1(a, b) }))} />
              </>
            )}
          </Plot>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: composition, A then B versus B then A ---------- */
function MapPlot({ A, label }: { A: Mat; label: string }) {
  return (
    <Plot dom={[-3.5, 3.5, -3.5, 3.5]} equal maxH={300} label={label}>
      {(s) => (
        <>
          <MappedGrid s={s} A={A} />
          <path d={pathOf(s, F_SHAPE) + 'Z'} fill="none" stroke="var(--ink-4)" strokeDasharray="3 3" />
          <path d={pathOf(s, mapPts(A, F_SHAPE)) + 'Z'} fill="var(--cd)" fillOpacity={0.25} stroke="var(--cd)" strokeWidth={1.6} strokeLinejoin="round" />
          <Arrow s={s} from={[0, 0]} to={[A[0][0], A[1][0]]} color="var(--ca)" />
          <Arrow s={s} from={[0, 0]} to={[A[0][1], A[1][1]]} color="var(--cb)" />
        </>
      )}
    </Plot>
  )
}

export function ComposeFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('matrices-compose', { a: 'Rotate 90°', b: 'Shear' })
  const A = PRESETS[st.a] ?? PRESETS['Rotate 90°']
  const B = PRESETS[st.b] ?? PRESETS.Shear
  const BA = matmul(B, A)
  const AB = matmul(A, B)
  const same = sameMat(AB, BA)
  // Clock q runs 0 → 2.5: first map during [0, 1], a short hold, second map during [1.5, 2.5]. p is the stage shown (0 → 2).
  const [q, setQ] = useState(2.5)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setQ((v) => Math.min(2.5, v + 1 / 60)), playing, 60)
  useEffect(() => {
    if (playing && q >= 2.5) setPlaying(false)
  }, [playing, q])
  const p = q <= 1 ? q : q < 1.5 ? 1 : q - 0.5
  // Stage 2 blends X toward YX, which equals applying the partial map (1 − s)I + sY to the already-moved plane.
  const stage = (X: Mat, Y: Mat) => (p <= 1 ? lerpM(I2, X, easeInOut(p)) : lerpM(X, matmul(Y, X), easeInOut(p - 1)))
  const g = useGlide([...stage(A, B).flat(), ...stage(B, A).flat()], 0.3)
  const L = toM(g.slice(0, 4))
  const R = toM(g.slice(4))
  const opts = MAPS.map((k) => ({ v: k, l: k }))
  const pick = (patch: Partial<typeof st>) => (set((s) => ({ ...s, ...patch })), setQ(0), setPlaying(true))
  const head = (first: string, second: string) => (p < 1 ? `Step 1: apply ${first}` : `Step 2: then ${second}, giving ${second}${first}`)
  return (
    <Figure
      no={no}
      title="Order matters: A then B versus B then A"
      actions={<ResetBtn onClick={() => (reset(), setPlaying(false), setQ(2.5))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} A &= ${bm(A)} \\quad B = ${bm(B)} \\\\[6pt] BA &= ${bm(B)}${bm(A)} = \\cd{${bm(BA)}} \\\\[6pt] AB &= ${bm(A)}${bm(B)} = \\cd{${bm(AB)}} \\end{aligned}`, true) }} />
          <div>
            <span className={same ? 'badge ok' : 'badge warn'}>{same ? 'AB = BA for this pair' : 'AB ≠ BA: order matters'}</span>
          </div>
          <Slider label="\text{progress}" value={p} min={0} max={2} step={0.01} color="var(--ink-2)" onChange={(v) => (setPlaying(false), setQ(v <= 1 ? v : v + 0.5))} />
          <div className="hint">
            The dashed outline is the original letter F; the green F is where it ends up. Read <M>{'BA\\vx = B(A\\vx)'}</M> right to left: <M>A</M> sits next to <M>{'\\vx'}</M>, so it acts first.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && q >= 2.5 && setQ(0), setPlaying(v))} onReset={() => (setPlaying(false), setQ(0))} counter={p < 1 ? 'first map' : p < 2 ? 'second map' : 'done'} />
          <span>
            <M>A</M> = <Seg value={st.a} label="Matrix A" options={opts} onChange={(a) => pick({ a })} />
          </span>
          <span>
            <M>B</M> = <Seg value={st.b} label="Matrix B" options={opts} onChange={(b) => pick({ b })} />
          </span>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            {head('A', 'B')}
          </div>
          <MapPlot A={L} label="The letter F after applying A, then B" />
        </div>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            {head('B', 'A')}
          </div>
          <MapPlot A={R} label="The letter F after applying B, then A" />
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 4: rows times columns ---------- */
/** The products of one row·column sum laid tip to tail on a number line, so cancelling terms are visible as walking back. */
function TermWalk({ terms }: { terms: number[] }) {
  const cum = terms.reduce<number[]>((acc, t) => [...acc, acc[acc.length - 1] + t], [0])
  const lo = Math.min(0, ...cum)
  const hi = Math.max(0, ...cum)
  const span = Math.max(1, hi - lo)
  const W = 260
  const X = (v: number) => 14 + ((v - lo) / span) * (W - 28)
  const base = 14 + terms.length * 12
  const total = cum[cum.length - 1]
  return (
    <svg viewBox={`0 0 ${W} ${base + 24}`} width="100%" role="img" aria-label={`The products ${terms.join(', ')} added one after another reach ${total}`}>
      <line x1={8} x2={W - 8} y1={base} y2={base} stroke="var(--rule)" />
      <line x1={X(0)} x2={X(0)} y1={base - 4} y2={base + 4} stroke="var(--ink-3)" />
      <text x={X(0)} y={base + 16} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
        0
      </text>
      {terms.map((t, k) => {
        const y = 8 + k * 12
        return (
          <g key={k} style={{ transition: 'opacity 200ms' }} opacity={t === 0 ? 0.35 : 1}>
            <line x1={X(cum[k])} x2={X(cum[k + 1])} y1={y} y2={y} stroke="var(--ink-2)" strokeWidth={2} strokeLinecap="round" />
            <circle cx={X(cum[k + 1])} cy={y} r={2.5} fill="var(--ink-2)" />
            <line x1={X(cum[k + 1])} x2={X(cum[k + 1])} y1={y} y2={base} stroke="var(--rule)" strokeDasharray="2 3" />
            <text x={Math.max(X(cum[k]), X(cum[k + 1])) + 6} y={y + 3.5} style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
              {(t >= 0 ? '+' : '−') + Math.abs(t)}
            </text>
          </g>
        )
      })}
      <circle cx={X(total)} cy={base} r={4.5} fill="var(--cd)" />
      {total !== 0 && (
        <text x={X(total)} y={base + 16} textAnchor="middle" style={{ font: '600 10.5px var(--mono)', fill: 'var(--cd)' }}>
          {String(total).replace('-', '−')}
        </text>
      )}
    </svg>
  )
}

const PA: Mat = [[1, 2, 0], [-1, 3, 1]]
const PB: Mat = [[2, 1], [0, -1], [4, 2]]

export function ProductFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('matrices-product', { A: PA, B: PB, i: 0, j: 0, seed: 0 })
  const C = matmul(st.A, st.B)
  const { i, j } = st
  const terms = productTerms(st.A, st.B, i, j)
  const pick = (a: number, b: number) => set((s) => ({ ...s, i: a, j: b }))
  const shuffle = () => {
    const g = mulberry32(st.seed + 1)
    const r = () => Math.floor(g() * 7) - 3
    set((s) => ({ ...s, seed: s.seed + 1, A: [[r(), r(), r()], [r(), r(), r()]], B: [[r(), r()], [r(), r()], [r(), r()]] }))
  }
  const sum = st.A[i].map((a, k) => `(\\ce{${n(a)}})(\\cb{${n(st.B[k][j])}})`).join(' + ')
  const eq = `\\begin{aligned} \\cd{c_{${i + 1}${j + 1}}} &= \\ce{\\text{row } ${i + 1}\\text{ of }A}\\cdot\\cb{\\text{col } ${j + 1}\\text{ of }B} \\\\ &= ${sum} \\\\ &= ${terms.map(n).join(' + ').replace(/\+ -/g, '- ')} = \\cd{${n(C[i][j])}} \\end{aligned}`
  const op: CSSProperties = { font: '400 22px var(--serif)', color: 'var(--ink-3)', alignSelf: 'center', paddingTop: 22 }
  return (
    <Figure
      no={no}
      title="Matrix multiplication: each output cell is a row times a column"
      actions={
        <>
          <button className="btn ghost" onClick={shuffle}>
            <Icon name="shuffle" size={13} /> New numbers
          </button>
          <ResetBtn onClick={reset} />
        </>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(eq, true) }} />
          <TermWalk terms={terms} />
          <Readout
            rows={[
              ['Shape of A', '2 × 3'],
              ['Shape of B', '3 × 2'],
              ['Shape of AB', '2 × 2'],
            ]}
          />
          <div className="hint">
            Hover or tap a green cell (or use the buttons below). The outlined row of A and column of B are the two lists that get multiplied pair by pair. Both have 3 entries: that shared 3 is why the shapes fit.
          </div>
        </>
      }
      foot={
        <Seg
          value={`${i}${j}`}
          label="Output cell"
          options={['00', '01', '10', '11'].map((v) => ({ v, l: <M>{`c_{${+v[0] + 1}${+v[1] + 1}}`}</M> }))}
          onChange={(v) => pick(+v[0], +v[1])}
        />
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, justifyContent: 'center', padding: '18px 0' }}>
        <MatrixView A={st.A} color="var(--ce)" digits={0} label={<M>{'\\ce{A}\\ (2\\times 3)'}</M>} highlight={(a) => a === i} />
        <span style={op}>×</span>
        <MatrixView A={st.B} color="var(--cb)" digits={0} label={<M>{'\\cb{B}\\ (3\\times 2)'}</M>} highlight={(_, b) => b === j} />
        <span style={op}>=</span>
        <MatrixView A={C} color="var(--cd)" digits={0} label={<M>{'\\cd{AB}\\ (2\\times 2)'}</M>} highlight={(a, b) => a === i && b === j} onCell={pick} />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MapFigure />
    <ColumnsFigure />
    <ComposeFigure />
    <ProductFigure />
  </>
)

export default function Matrices() {
  return (
    <>
      <Question>A layer of a neural network is “multiply the input by a matrix”. What does multiplying by a matrix actually do to your data?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Think of a <Term t="matrix">matrix</Term> as a machine that moves every point of the plane at once: feed it a point, get back a new point. Not every way of moving points
          qualifies. A matrix keeps the origin fixed and keeps grid lines straight, parallel and evenly spaced. Maps with that property are called <em>linear</em>.
        </p>
        <p>
          That rule buys a huge shortcut. Every point is a recipe: “go <M>{'x_1'}</M> steps along <M>{'\\ca{\\mathbf e_1} = (1, 0)'}</M>, then <M>{'x_2'}</M> steps along{' '}
          <M>{'\\cb{\\mathbf e_2} = (0, 1)'}</M>”. A linear map keeps the recipe and only moves the two ingredients. So once you know where <M>{'\\mathbf e_1'}</M> and{' '}
          <M>{'\\mathbf e_2'}</M> land, you know where everything lands. Those two landing spots are exactly the two columns of the matrix.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Take <M>{'A = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}'}</M>. Where does <M>{'\\mathbf e_1 = (1, 0)'}</M> land?
          </>
        }
        answer={0}
        why={"The first column of a matrix is where the arrow \"1 right\" lands. Here that column is (0, 1)."}
        options={['(0, 1)', '(1, 0)', '(0, −1)', '(−1, 0)']}
        reveal="Pick the Rotate 90° preset. The red arrow is column 1, (0, 1): the whole plane turned a quarter turn counterclockwise."
      />
      <MapFigure no="1" />
      <p>
        Each preset plays as a morph from the untouched plane, so you can watch the two arrows travel to their columns. Shear leaves <M>{'\\mathbf e_1'}</M> alone and tilts <M>{'\\mathbf e_2'}</M>, so the squares lean over. Project sends{' '}
        <M>{'\\mathbf e_2'}</M> to zero, and the whole plane collapses onto the horizontal axis. Reflect turns the square violet: the plane has been flipped like a page.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          A 2×2 matrix is a grid of four numbers. The entry <M>{'a_{ij}'}</M> sits in row <M>i</M>, column <M>j</M>. Group the entries by column and give each column a name:
        </p>
        <MB>{'A = \\begin{bmatrix} \\ca{a_{11}} & \\cb{a_{12}} \\\\ \\ca{a_{21}} & \\cb{a_{22}} \\end{bmatrix} = \\begin{bmatrix} \\ca{\\mathbf a_1} & \\cb{\\mathbf a_2} \\end{bmatrix}'}</MB>
        <p>
          In words: the red first column <M>{'\\ca{\\mathbf a_1}'}</M> is where <M>{'\\mathbf e_1'}</M> lands, and the blue second column <M>{'\\cb{\\mathbf a_2}'}</M> is where{' '}
          <M>{'\\mathbf e_2'}</M> lands. Multiplying <M>A</M> by a vector <M>{'\\ce{\\vx} = (\\ce{x_1}, \\ce{x_2})'}</M> applies the old recipe to the new ingredients:
        </p>
        <MB>{'A\\ce{\\vx} = \\ce{x_1}\\,\\ca{\\mathbf a_1} + \\ce{x_2}\\,\\cb{\\mathbf a_2}'}</MB>
        <p>
          Read it as: “take <M>{'x_1'}</M> copies of the first column and <M>{'x_2'}</M> copies of the second, then add”. A sum of scaled vectors like this is called a{' '}
          <em>linear combination</em>. Write the same sum out entry by entry and you get the row view, where each output entry is the <Term t="dot">dot product</Term> of one row of{' '}
          <M>A</M> with <M>{'\\vx'}</M>:
        </p>
        <MB>{'A\\ce{\\vx} = \\begin{bmatrix} \\ca{a_{11}}\\ce{x_1} + \\cb{a_{12}}\\ce{x_2} \\\\ \\ca{a_{21}}\\ce{x_1} + \\cb{a_{22}}\\ce{x_2} \\end{bmatrix}'}</MB>
        <p>
          Same numbers, two readings. The column view is the picture; the row view is how you compute by hand. Figure 2 draws the column view tip to tail and prints the row view
          beside it.
        </p>
        <ColumnsFigure no="2" />
        <p>
          Nothing here needs a square matrix. An <M>{'m\\times n'}</M> matrix (<M>m</M> rows, <M>n</M> columns) takes a vector with <M>n</M> entries and returns one with <M>m</M>{' '}
          entries: it has <M>n</M> columns, each an <M>m</M>-entry vector, and <M>{'\\vx'}</M> says how much of each to use.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take <M>{'A = \\begin{bmatrix} 2 & -1 \\\\ 1 & 1 \\end{bmatrix}'}</M> and <M>{'\\vx = (1, 2)'}</M>, the default of Figure 2.
          </p>
          <ol>
            <li>
              Read off the columns: <M>{'\\ca{\\mathbf a_1} = (2, 1)'}</M> and <M>{'\\cb{\\mathbf a_2} = (-1, 1)'}</M>.
            </li>
            <li>
              Column view: <M>{'1\\cdot(2, 1) + 2\\cdot(-1, 1) = (2, 1) + (-2, 2) = (0, 3)'}</M>.
            </li>
            <li>
              Row view: row 1 gives <M>{'(2)(1) + (-1)(2) = 0'}</M>; row 2 gives <M>{'(1)(1) + (1)(2) = 3'}</M>.
            </li>
            <li>
              Both views give <M>{'A\\vx = (0, 3)'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 2: the green arrow ends at (0, 3), and the red leg (one copy of column 1) turns the corner at (2, 1).</p>
        </Worked>
      </Section>

      <Section id="compose" no="§4" title="Doing one map after another">
        <p>
          Apply <M>A</M>, then apply <M>B</M> to the result. Straight lines stay straight through both steps, so the combined map is linear too, which means it is a matrix. We call it
          the product <M>BA</M>, with <M>B</M> on the left because <M>B</M> acts last. Read products right to left, the way you read <M>{'f(g(x))'}</M>.
        </p>
        <Steps
          rows={[
            ['(BA)\\vx = B(A\\vx)', 'Definition of the product: A first, then B.'],
            ['= B(\\ce{x_1}\\ca{\\mathbf a_1} + \\ce{x_2}\\cb{\\mathbf a_2})', 'Column view of Ax.'],
            ['= \\ce{x_1}(B\\ca{\\mathbf a_1}) + \\ce{x_2}(B\\cb{\\mathbf a_2})', 'B is linear: the image of a sum is the sum of the images, and scalars pass straight through.'],
            ['\\Rightarrow\\; BA = \\begin{bmatrix} B\\ca{\\mathbf a_1} & B\\cb{\\mathbf a_2} \\end{bmatrix}', 'Match against the column view: the columns of BA are where e₁ and e₂ end up after both maps.'],
          ]}
        />
        <p>
          Does the order matter? Rotating a letter and then shearing it sounds different from shearing it and then rotating it. Pick two maps below: each choice plays both orders side by side, one step at a time, so you can see where the two green letters part ways.
        </p>
        <ComposeFigure no="3" />
        <p>
          Usually <M>{'AB \\neq BA'}</M>. A few pairs do agree (try Scale with Reflect: both only stretch or flip along the axes, so their order is irrelevant), but you may never
          assume it.
        </p>
        <p>
          To compute a product by hand, apply the last step of the derivation entry by entry. Each entry of <M>{'B\\mathbf a_j'}</M> is a row of <M>B</M> dotted with a column of{' '}
          <M>A</M>. Renaming the matrices to <M>{'\\ce{A}\\cb{B} = \\cd{C}'}</M> gives the rule everybody memorises:
        </p>
        <MB>{'\\cd{c_{ij}} = \\ce{a_{i1}}\\cb{b_{1j}} + \\ce{a_{i2}}\\cb{b_{2j}} + \\dots + \\ce{a_{in}}\\cb{b_{nj}} = \\sum_{k=1}^{n} \\ce{a_{ik}}\\,\\cb{b_{kj}}'}</MB>
        <p>
          In words: walk along row <M>i</M> of <M>A</M> and down column <M>j</M> of <M>B</M> together, multiply the pairs, and add. The walk only works if both lists have the same
          length <M>n</M>. So an <M>{'m\\times n'}</M> matrix can multiply an <M>{'n\\times p'}</M> one, and the result is <M>{'m\\times p'}</M>.
        </p>
        <ProductFigure no="4" />
        <Deeper title="Why every linear map is a matrix">
          <p>
            Call a map <M>T</M> linear when <M>{'T(\\vu + \\vv) = T(\\vu) + T(\\vv)'}</M> and <M>{'T(c\\vu) = c\\,T(\\vu)'}</M> for every scalar <M>c</M>. Then:
          </p>
          <Steps
            rows={[
              ['\\vx = x_1\\mathbf e_1 + x_2\\mathbf e_2', 'Every vector is a recipe in e₁ and e₂.'],
              ['T(\\vx) = x_1T(\\mathbf e_1) + x_2T(\\mathbf e_2)', 'Apply both linearity rules.'],
              ['T(\\vx) = \\begin{bmatrix} T(\\mathbf e_1) & T(\\mathbf e_2) \\end{bmatrix}\\vx', 'That is the column view of a matrix whose columns are T(e₁) and T(e₂).'],
            ]}
          />
          <p>
            So knowing <M>n</M> vectors (the images of <M>{'\\mathbf e_1, \\dots, \\mathbf e_n'}</M>) pins down a linear map completely. The same argument shows{' '}
            <M>{'(AB)C = A(BC)'}</M>: both sides mean “<M>C</M>, then <M>B</M>, then <M>A</M>”, so brackets can move freely even though order cannot.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>A dense layer is a matrix product.</strong> A layer computes <M>{'\\mathbf y = W\\vx + \\mathbf b'}</M>. With 784 inputs and 128 outputs, <M>W</M> is 128×784. Each
            output neuron is one row of <M>W</M> dotted with <M>{'\\vx'}</M> (the row view).
          </p>
          <p>
            <strong>Batches are matrix products too.</strong> Stack 64 inputs as the rows of a 64×784 matrix <M>X</M>; then <M>{'XW^{\\top}'}</M> multiplies all of them by <M>W</M> at once. Here <M>{'W^{\\top}'}</M>, the transpose, is <M>W</M> with its rows written as columns. The bias is then added to every row.
            This is why GPUs are built to multiply matrices fast.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Stacked linear layers collapse into one.</strong> <M>{'W_2(W_1\\vx) = (W_2W_1)\\vx'}</M>, a single matrix. Without a nonlinear activation between them, a hundred
            linear layers can do no more than one. Activations exist to break this.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading the rows as the landing spots.</strong> It is the columns of <M>A</M> that say where <M>{'\\mathbf e_1'}</M> and <M>{'\\mathbf e_2'}</M> go. The rows are
              what you dot with <M>{'\\vx'}</M> when computing by hand.
            </>,
            <>
              <strong>Writing the order backwards.</strong> “<M>A</M>, then <M>B</M>” is <M>BA</M>, because <M>{'BA\\vx = B(A\\vx)'}</M>. The matrix nearest the vector acts first.
            </>,
            <>
              <strong>Assuming AB = BA.</strong> Figure 3 shows rotate-then-shear and shear-then-rotate give different letters. Commuting pairs are the exception.
            </>,
            <>
              <strong>Multiplying entry by entry.</strong> The matrix product pairs a row with a column. Multiplying matching entries is a different operation (the elementwise or
              Hadamard product) and needs equal shapes, not matching inner sizes.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="ax"
          prompt={
            <>
              Let <M>{'A = \\begin{bmatrix} 3 & 1 \\\\ -2 & 4 \\end{bmatrix}'}</M> and <M>{'\\vx = (2, -1)'}</M>. What is the second entry of <M>{'A\\vx'}</M>?
            </>
          }
          answer={-8}
          tol={0}
          hint="Row view: dot the second row of A, (−2, 4), with x = (2, −1)."
          solution={
            <>
              <M>{'(-2)(2) + (4)(-1) = -4 - 4 = -8'}</M>. The column view agrees: <M>{'2\\cdot(3, -2) + (-1)\\cdot(1, 4) = (5, -8)'}</M>.
            </>
          }
        />
        <NumQ
          id="entry"
          prompt={
            <>
              With <M>{'A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}'}</M> and <M>{'B = \\begin{bmatrix} 0 & 1 \\\\ 5 & -2 \\end{bmatrix}'}</M>, what is entry <M>{'(2,1)'}</M> of{' '}
              <M>AB</M>?
            </>
          }
          answer={20}
          tol={0}
          hint="Entry (2, 1) is row 2 of A dotted with column 1 of B."
          solution={
            <>
              Row 2 of <M>A</M> is <M>{'(3, 4)'}</M>, column 1 of <M>B</M> is <M>{'(0, 5)'}</M>: <M>{'3\\cdot 0 + 4\\cdot 5 = 20'}</M>.
            </>
          }
        />
        <MCQ
          id="rot"
          prompt="Which matrix rotates the plane 90° counterclockwise?"
          choices={[
            { t: <M>{'\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}'}</M>, ok: true, why: 'Column 1 is (0, 1): e₁ swings up to e₂. Column 2 is (−1, 0): e₂ swings left. Both a quarter turn counterclockwise.' },
            { t: <M>{'\\begin{bmatrix} 0 & 1 \\\\ -1 & 0 \\end{bmatrix}'}</M>, why: 'Column 1 is (0, −1): e₁ swings down. That is a clockwise quarter turn.' },
            { t: <M>{'\\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}'}</M>, why: 'This swaps e₁ and e₂: a mirror in the diagonal line, which flips the plane over rather than turning it.' },
            { t: <M>{'\\begin{bmatrix} -1 & 0 \\\\ 0 & -1 \\end{bmatrix}'}</M>, why: 'Both basis vectors point backwards: a half turn (180°).' },
          ]}
        />
        <MCQ
          id="collapse"
          prompt={
            <>
              A network applies two linear layers with no activation: <M>{'\\mathbf y = W_2(W_1\\vx)'}</M>, where <M>{'W_1'}</M> is 64×100 and <M>{'W_2'}</M> is 10×64. Which is true?
            </>
          }
          choices={[
            { t: 'It equals one layer with matrix W₂W₁, of shape 10×100', ok: true, why: 'Composition is a product, nearest matrix first: W₂W₁. Shapes (10×64)(64×100) fit and give 10×100.' },
            { t: 'It equals one layer with matrix W₁W₂', why: 'Wrong order, and the shapes (64×100)(10×64) do not even fit: 100 ≠ 10.' },
            { t: 'It can represent maps that no single linear layer can', why: 'A composition of linear maps is linear, so a single matrix does the same job.' },
            { t: 'The combined matrix is 64×64', why: 'The shared size 64 is used up in the multiplication; the result keeps the outer sizes, 10×100.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Project flattened the whole plane onto a line. The lesson on span asks exactly which outputs a matrix can reach (its span and rank) and which inputs it erases to zero (its null space).
      </Callout>
    </>
  )
}
