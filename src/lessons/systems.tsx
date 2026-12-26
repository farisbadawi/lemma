import { useEffect, useMemo, useState, type CSSProperties, type SVGProps } from 'react'
import { det2, matvec, type Mat, type Vec } from '../math/linalg'
import { gaussJordan, inv2, lineThrough, solve2, type ElimStep, type RowOp } from '../math/systems'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, type Scale } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'
import { MatrixView } from '../ui/viz'

/** Number for TeX: whole numbers without decimals, everything else to two places. */
const n = (v: number) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v) || 0) : fmt(v, 2))
const I2: Mat = [[1, 0], [0, 1]]
const lerpM = (P: Mat, Q: Mat, t: number): Mat => P.map((r, i) => r.map((v, j) => v + (Q[i][j] - v) * t))
const toM = (g: number[]): Mat => [[g[0], g[1]], [g[2], g[3]]]
const LBL: CSSProperties = { font: 'italic 600 13px var(--serif)', paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }
const VARS = ['x', 'y', 'z']

/** One side of an equation, e.g. "x - 2y" from coefficients (1, −2). Zero terms vanish; a row of zeros reads "0". */
function lhs(coef: number[], plain = false) {
  let s = ''
  coef.forEach((k, j) => {
    if (Math.abs(k) < 1e-12) return
    const mag = Math.abs(k)
    const sign = k < 0 ? (s ? ' - ' : '-') : s ? ' + ' : ''
    s += `${sign}${Math.abs(mag - 1) < 1e-12 ? '' : n(mag)}${VARS[j]}`
  })
  s = s || '0'
  return plain ? s.replace(/-/g, '−') : s
}
const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)
const longLine = (s: Scale, p: Vec, d: Vec, props: SVGProps<SVGLineElement>) => (
  <line x1={s.x(p[0] - 40 * d[0])} y1={s.y(p[1] - 40 * d[1])} x2={s.x(p[0] + 40 * d[0])} y2={s.y(p[1] + 40 * d[1])} {...props} />
)

/* ---------- Figure 1: two equations, two lines ---------- */
type Lines = { P1: Vec; Q1: Vec; P2: Vec; Q2: Vec }
const LINES: Record<string, Lines> = {
  'One crossing': { P1: [-3, -1], Q1: [3, 2], P2: [-1, 3], Q2: [3, -1] },
  'Nearly parallel': { P1: [-3, -1], Q1: [3, 2], P2: [-4, -2], Q2: [4, 1] },
  Parallel: { P1: [-3, -1], Q1: [3, 2], P2: [-3, 1], Q2: [3, 4] },
  'Same line': { P1: [-3, -1], Q1: [3, 2], P2: [-5, -2], Q2: [3, 2] },
}
/** Handles snap to whole numbers. A keyboard nudge arrives as exactly ±0.1, so it counts as one whole step. */
const snapTo = (v: number, cur: number) => {
  const d = v - cur
  const next = Math.abs(Math.abs(d) - 0.1) < 1e-9 ? cur + Math.sign(d) : Math.round(v)
  return Math.max(-5, Math.min(5, next))
}

export function LinesFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<Lines>('systems-lines', LINES['One crossing'])
  const L1 = lineThrough(st.P1, st.Q1)
  const L2 = lineThrough(st.P2, st.Q2)
  const A: Mat = [[L1.a, L1.b], [L2.a, L2.b]]
  const b = [L1.c, L2.c]
  const d = det2(A)
  const out = solve2(A, b)
  const move = (key: keyof Lines, other: keyof Lines) => (x: number, y: number) =>
    set((s) => {
      const p = [snapTo(x, s[key][0]), snapTo(y, s[key][1])]
      return p[0] === s[other][0] && p[1] === s[other][1] ? s : { ...s, [key]: p }
    })
  const preset = Object.keys(LINES).find((k) => JSON.stringify(LINES[k]) === JSON.stringify(st)) ?? ''
  const sys = `\\begin{aligned} \\ca{${lhs([L1.a, L1.b])}} &\\ca{= ${n(L1.c)}} \\\\ \\cb{${lhs([L2.a, L2.b])}} &\\cb{= ${n(L2.c)}} \\end{aligned}`
  const mat = `\\begin{bmatrix} \\ca{${n(L1.a)}} & \\ca{${n(L1.b)}} \\\\ \\cb{${n(L2.a)}} & \\cb{${n(L2.b)}} \\end{bmatrix}\\begin{bmatrix} x \\\\ y \\end{bmatrix} = \\begin{bmatrix} \\ca{${n(L1.c)}} \\\\ \\cb{${n(L2.c)}} \\end{bmatrix}`
  const detEq = `\\det A = (\\ca{${n(L1.a)}})(\\cb{${n(L2.b)}}) - (\\ca{${n(L1.b)}})(\\cb{${n(L2.a)}}) = \\mathbf{${n(d)}}`
  const sol = out.kind === 'unique' ? out.x : null
  const offChart = sol && (Math.abs(sol[0]) > 5 || Math.abs(sol[1]) > 5)
  const badge =
    out.kind === 'unique' ? <span className="badge ok">One solution</span> : out.kind === 'none' ? <span className="badge warn">No solution</span> : <span className="badge ok">Infinitely many solutions</span>
  const hint =
    out.kind === 'unique'
      ? offChart
        ? 'The lines are close to parallel, so they cross far away: a small tilt moves the answer a long way. Notice how small det A is.'
        : 'Each line is every point that satisfies one equation. The crossing satisfies both: it is the solution.'
      : out.kind === 'none'
        ? 'Parallel lines never meet: no point satisfies both equations. det A = 0.'
        : 'Both equations describe the same line, so every point on it is a solution. det A = 0 here too.'
  const tagAt = (s: Scale, p: Vec, t: string, c: string) => (
    <text x={s.x(p[0]) + 9} y={s.y(p[1]) - 9} style={{ ...LBL, font: '500 12px var(--sans)', fill: c }}>
      {t}
    </text>
  )
  return (
    <Figure
      no={no}
      title="Two equations are two lines; the solution is where they cross"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(sys, true) }} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(mat, true) }} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(detEq, true) }} />
          <div>{badge}</div>
          <Readout rows={[[<Key c="cd" name="Solution">{'(x, y)'}</Key>, sol ? `(${fmtPlain(sol[0], 2)}, ${fmtPlain(sol[1], 2)})${offChart ? ', off the chart' : ''}` : out.kind === 'none' ? 'none' : 'every point on the line']]} />
          <div className="hint">{hint}</div>
        </>
      }
      foot={<Seg value={preset} label="Presets" options={Object.keys(LINES).map((k) => ({ v: k, l: k }))} onChange={(k) => set(LINES[k])} />}
    >
      <Plot dom={[-5, 5, -5, 5]} equal maxH={460} label="Two lines, one per equation, and their crossing point" xlabel="x" ylabel="y">
        {(s) => {
          const d1 = [st.Q1[0] - st.P1[0], st.Q1[1] - st.P1[1]]
          const d2 = [st.Q2[0] - st.P2[0], st.Q2[1] - st.P2[1]]
          return (
            <>
              {out.kind === 'infinite' && longLine(s, st.P1, d1, { stroke: 'var(--cd)', strokeOpacity: 0.35, strokeWidth: 9, strokeLinecap: 'round' })}
              {longLine(s, st.P1, d1, { stroke: 'var(--ca)', strokeWidth: 1.8 })}
              {longLine(s, st.P2, d2, { stroke: 'var(--cb)', strokeWidth: 1.8, strokeDasharray: out.kind === 'infinite' ? '6 5' : undefined })}
              {tagAt(s, st.Q1, `${lhs([L1.a, L1.b], true)} = ${fmtPlain(L1.c, 0)}`, 'var(--ca)')}
              {tagAt(s, st.Q2, `${lhs([L2.a, L2.b], true)} = ${fmtPlain(L2.c, 0)}`, 'var(--cb)')}
              {sol && !offChart && (
                <>
                  <circle cx={s.x(sol[0])} cy={s.y(sol[1])} r={6} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
                  <text x={s.x(sol[0]) + 10} y={s.y(sol[1]) + 18} style={{ ...LBL, font: '600 12px var(--mono)', fill: 'var(--cd)' }}>
                    ({fmtPlain(sol[0], 2)}, {fmtPlain(sol[1], 2)})
                  </text>
                </>
              )}
              <Handle s={s} x={st.P1[0]} y={st.P1[1]} r={5} color="var(--ca)" label="Line 1, first point" onMove={move('P1', 'Q1')} />
              <Handle s={s} x={st.Q1[0]} y={st.Q1[1]} r={5} color="var(--ca)" label="Line 1, second point" onMove={move('Q1', 'P1')} />
              <Handle s={s} x={st.P2[0]} y={st.P2[1]} r={5} color="var(--cb)" label="Line 2, first point" onMove={move('P2', 'Q2')} />
              <Handle s={s} x={st.Q2[0]} y={st.Q2[1]} r={5} color="var(--cb)" label="Line 2, second point" onMove={move('Q2', 'P2')} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: Gauss-Jordan elimination, one row operation per step ---------- */
const SYSTEMS: Record<string, Mat> = {
  'One solution': [[1, 1, 1, 6], [2, 1, -1, 1], [1, -1, 2, 5]],
  'No solution': [[1, 1, 1, 6], [2, 1, -1, 1], [3, 2, 0, 5]],
  'Infinitely many': [[1, 1, 1, 6], [2, 1, -1, 1], [3, 2, 0, 7]],
}
const R = (i: number) => `R_{${i + 1}}`
function opTex(op: RowOp) {
  if (op.kind === 'swap') return `${R(op.i)} \\leftrightarrow ${R(op.j)}`
  if (op.kind === 'scale') return `${R(op.i)} \\leftarrow ${R(op.i)} \\div ${op.p < 0 ? `(${n(op.p)})` : n(op.p)}`
  const k = Math.abs(op.f)
  return `${R(op.i)} \\leftarrow ${R(op.i)} ${op.f < 0 ? '-' : '+'} ${Math.abs(k - 1) < 1e-12 ? '' : n(k)}${R(op.j)}`
}
function why(s: ElimStep) {
  const { op, col } = s
  const v = VARS[col]
  if (op.kind === 'swap') return `The pivot spot (row ${op.i + 1}, the ${v} column) holds 0, and we will need to divide by it. Swap in row ${op.j + 1}, which has a nonzero ${v} entry.`
  if (op.kind === 'scale') return `Divide row ${op.i + 1} by its pivot, ${fmtPlain(op.p, 2)}, so the pivot becomes 1. Dividing both sides of an equation by the same number keeps it true.`
  const k = Math.abs(op.f)
  const amount = `${Math.abs(k - 1) < 1e-12 ? '' : fmtPlain(k, 2) + ' × '}row ${op.j + 1}`
  const verb = op.f < 0 ? `Subtract ${amount} from` : `Add ${amount} to`
  if (s.why === 'below') return `${verb} row ${op.i + 1}. That makes its ${v} entry 0, so equation ${op.i + 1} no longer mentions ${v}. We are working down to a staircase of zeros.`
  return `${verb} row ${op.i + 1} to clear the ${v} entry above the pivot. This is back-substitution, done as a row operation.`
}
const eqLines = (Mx: Mat, mark: number[]) =>
  `\\begin{aligned} ${Mx.map((r, i) => {
    const row = `${lhs(r.slice(0, 3))} &= ${n(r[3])}`
    return mark.includes(i) ? `\\cd{${lhs(r.slice(0, 3))}} &\\cd{= ${n(r[3])}}` : row
  }).join(' \\\\ ')} \\end{aligned}`

export function ElimFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('systems-elim', { sys: 'One solution' })
  const [k, setK] = useState(0)
  const start = SYSTEMS[st.sys] ?? SYSTEMS['One solution']
  const e = useMemo(() => gaussJordan(start), [start])
  const N = e.steps.length
  const step = k > 0 ? e.steps[k - 1] : null
  const cur = step ? step.after : start
  const changed = step ? (step.op.kind === 'swap' ? [step.op.i, step.op.j] : [step.op.i]) : []
  const src = step?.op.kind === 'add' ? step.op.j : -1 // the row that was used, outlined in the Before matrix
  const done = k === N
  let verdict = ''
  if (done && e.kind === 'unique' && e.solution) verdict = `Done. The left block is now the identity, so each row reads off one unknown: ${e.solution.map((v, j) => `${VARS[j]} = ${fmtPlain(v, 2)}`).join(', ')}.`
  if (done && e.kind === 'none') verdict = `Row ${(e.contradiction ?? 0) + 1} now reads 0x + 0y + 0z = ${fmtPlain(e.final[e.contradiction ?? 0][3], 2)}, that is, 0 = ${fmtPlain(e.final[e.contradiction ?? 0][3], 2)}. No numbers make that true, so the system has no solution.`
  if (done && e.kind === 'infinite') {
    const f = e.free[0]
    const forms = e.final
      .map((r) => {
        const c = r.slice(0, 3).findIndex((v) => Math.abs(v) > 1e-9)
        if (c < 0 || c === f) return ''
        const t = -r[f]
        return `${VARS[c]} = ${fmtPlain(r[3], 2)} ${t < 0 ? '−' : '+'} ${Math.abs(Math.abs(t) - 1) < 1e-9 ? '' : fmtPlain(Math.abs(t), 2)}${VARS[f]}`
      })
      .filter(Boolean)
    verdict = `The last row became 0 = 0: that equation repeated the others. ${VARS[f]} has no pivot, so it is free: pick any ${VARS[f]}, then ${forms.join(' and ')}. Infinitely many solutions.`
  }
  const cols = ['x', 'y', 'z', '= b']
  const rows = ['R₁', 'R₂', 'R₃']
  return (
    <Figure
      no={no}
      title="Elimination: one row operation at a time"
      actions={<ResetBtn onClick={() => (reset(), setK(0))} />}
      side={
        <>
          {step ? <div className="live" dangerouslySetInnerHTML={{ __html: tex(opTex(step.op), true) }} /> : <div className="hint">Start: the augmented matrix holds the coefficients and, in the last column, the right-hand sides.</div>}
          {step && <div style={{ fontSize: 13, lineHeight: 1.5 }}>{why(step)}</div>}
          <div className="hint">Outlined: the row used (before) and the row changed (after). The same system as equations, changed rows in green:</div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(eqLines(cur, changed), true) }} />
          {done && <div className={'badge ' + (e.kind === 'none' ? 'warn' : 'ok')} style={{ height: 'auto', padding: '6px 8px', lineHeight: 1.45, whiteSpace: 'normal' }}>{verdict}</div>}
        </>
      }
      foot={
        <>
          <button className="btn" onClick={() => setK((v) => Math.max(0, v - 1))} disabled={k === 0}>
            Back
          </button>
          <button className="btn primary" onClick={() => setK((v) => Math.min(N, v + 1))} disabled={done}>
            <Icon name="step" size={13} /> Next step
          </button>
          <span className="counter">
            step {k} of {N}
          </span>
          <Seg value={st.sys} label="System" options={Object.keys(SYSTEMS).map((v) => ({ v, l: v }))} onChange={(sys) => (set({ sys }), setK(0))} />
        </>
      }
    >
      <style>{'.elim .matrix-grid span{transition:background-color .35s ease-out,box-shadow .35s ease-out}'}</style>
      <div className="elim" style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center', justifyContent: 'center', padding: '18px 0' }}>
        {step && (
          <>
            <MatrixView A={step.before} color="var(--cb)" cols={cols} rows={rows} digits={2} cell={46} label="Before" highlight={(i) => i === src} />
            <div style={{ textAlign: 'center', minWidth: 120 }}>
              <div dangerouslySetInnerHTML={{ __html: tex(opTex(step.op)) }} />
              <svg width="110" height="14" viewBox="0 0 110 14" aria-hidden="true">
                <path d="M4 7 H100 M94 2 L102 7 L94 12" fill="none" stroke="var(--ink-3)" strokeWidth={1.4} />
              </svg>
            </div>
          </>
        )}
        <MatrixView A={cur} color="var(--cb)" cols={cols} rows={rows} digits={2} cell={46} label={step ? 'After' : 'Start'} highlight={(i) => changed.includes(i)} />
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: the determinant as signed area, and the inverse undoing A ---------- */
const AREAS: Record<string, Mat> = {
  'Worked example': [[3, 1], [1, 2]],
  Shear: [[1, 1], [0, 1]],
  Flip: [[0, 1], [1, 0]],
  'Nearly flat': [[2, 1.8], [1, 1]],
  Flat: [[2, 1], [1, 0.5]],
}

function AreaPlot({ A }: { A: Mat }) {
  const d = det2(A)
  const flat = Math.abs(d) < 1e-9
  const col = d < 0 ? 'var(--ce)' : 'var(--cc)'
  const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map((p) => matvec(A, p))
  const mid = matvec(A, [0.5, 0.5])
  const segs: number[][][] = []
  for (let i = -8; i <= 8; i++) segs.push([matvec(A, [i, -8]), matvec(A, [i, 8])], [matvec(A, [-8, i]), matvec(A, [8, i])])
  return (
    <Plot dom={[-4, 4, -4, 4]} equal maxH={460} label="The unit square after A becomes a parallelogram whose area is the absolute value of det A" xlabel="x₁" ylabel="x₂">
      {(s) => (
        <>
          {segs.map(([a, b], i) => (
            <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--cb)" strokeOpacity={0.2} />
          ))}
          <rect x={s.x(0)} y={s.y(1)} width={s.x(1) - s.x(0)} height={s.y(0) - s.y(1)} fill="none" stroke="var(--ink-4)" strokeDasharray="3 3" />
          <path d={sq.map((p, i) => `${i ? 'L' : 'M'}${s.x(p[0])} ${s.y(p[1])}`).join('') + 'Z'} fill={col} fillOpacity={0.2} stroke={col} strokeWidth={1.4} strokeLinejoin="round" />
          <Arrow s={s} from={[0, 0]} to={sq[1]} color="var(--ca)" width={2} />
          <Arrow s={s} from={[0, 0]} to={sq[3]} color="var(--cb)" width={2} />
          <text x={s.x(sq[1][0]) + 8} y={s.y(sq[1][1]) + 16} style={{ ...LBL, fill: 'var(--ca)' }}>
            a₁
          </text>
          <text x={s.x(sq[3][0]) + 8} y={s.y(sq[3][1]) - 8} style={{ ...LBL, fill: 'var(--cb)' }}>
            a₂
          </text>
          <text x={s.x(mid[0])} y={s.y(mid[1]) + 4} textAnchor="middle" style={{ ...LBL, font: '600 12.5px var(--sans)', fill: flat ? 'var(--ink-2)' : col }}>
            {flat ? 'area 0: flattened' : `area ${fmtPlain(Math.abs(d), 2)}${d < 0 ? ', flipped' : ''}`}
          </text>
        </>
      )}
    </Plot>
  )
}

export function AreaFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('systems-area', { A: [[3, 1], [1, 2]] as Mat, view: 'A' })
  const A = st.A
  const d = det2(A)
  const inv = inv2(A)
  const view = inv ? st.view : 'A'
  const target = view === 'undo' && inv ? I2 : view === 'inv' && inv ? inv : A
  // Morph from the identity: t = 0 is the untouched plane. Watching det pass through 0 shows the square flatten, then flip.
  const [t, setT] = useState(1)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setT((v) => Math.min(1, v + 1 / 100)), playing, 60)
  useEffect(() => {
    if (playing && t >= 1) setPlaying(false)
  }, [playing, t])
  const shown = lerpM(I2, toM(useGlide(target.flat(), 0.3, 900)), t)
  const setA = (i: number, j: number, v: number) => (setPlaying(false), setT(1), set((s) => ({ ...s, view: 'A', A: s.A.map((r, a) => r.map((y, b) => (a === i && b === j ? v : y))) })))
  const preset = Object.keys(AREAS).find((k) => JSON.stringify(AREAS[k]) === JSON.stringify(A)) ?? ''
  const detEq = `\\det A = \\ca{${n(A[0][0])}}\\cdot\\cb{${n(A[1][1])}} - \\cb{${n(A[0][1])}}\\cdot\\ca{${n(A[1][0])}} = \\mathbf{${n(d)}}`
  const invEq = inv
    ? `A^{-1} = \\frac{1}{${n(d)}}\\begin{bmatrix} ${n(A[1][1])} & ${n(-A[0][1])} \\\\ ${n(-A[1][0])} & ${n(A[0][0])} \\end{bmatrix} = \\begin{bmatrix} ${n(inv[0][0])} & ${n(inv[0][1])} \\\\ ${n(inv[1][0])} & ${n(inv[1][1])} \\end{bmatrix}`
    : `A^{-1} \\text{ does not exist: } \\det A = 0`
  const caption = view === 'undo' ? 'Showing A⁻¹ applied after A: everything is back where it started.' : view === 'inv' ? 'Showing A⁻¹ on its own: it stretches where A squashed and turns back where A turned.' : 'Showing A.'
  return (
    <Figure
      no={no}
      title="The determinant is the area of the transformed square; the inverse undoes the map"
      actions={<ResetBtn onClick={() => (reset(), setPlaying(false), setT(1))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(detEq, true) }} />
          <Slider label="a_{11}\ \text{(row 1, column 1)}" value={A[0][0]} min={-3} max={3} step={0.1} color="var(--ca)" onChange={(v) => setA(0, 0, v)} />
          <Slider label="a_{21}\ \text{(row 2, column 1)}" value={A[1][0]} min={-3} max={3} step={0.1} color="var(--ca)" onChange={(v) => setA(1, 0, v)} />
          <Slider label="a_{12}\ \text{(row 1, column 2)}" value={A[0][1]} min={-3} max={3} step={0.1} color="var(--cb)" onChange={(v) => setA(0, 1, v)} />
          <Slider label="a_{22}\ \text{(row 2, column 2)}" value={A[1][1]} min={-3} max={3} step={0.1} color="var(--cb)" onChange={(v) => setA(1, 1, v)} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(invEq, true) }} />
          <Readout
            rows={[
              ['Area scale |det A|', fmtPlain(Math.abs(d), 3)],
              ['Orientation', Math.abs(d) < 1e-9 ? 'flattened' : d < 0 ? 'flipped' : 'kept'],
              [<>Determinant of the inverse <M>{'\\det A^{-1} = 1/\\det A'}</M></>, inv ? fmtPlain(1 / d, 3) : 'undefined'],
            ]}
          />
          <Seg
            value={view}
            label="Show"
            options={[
              { v: 'A', l: 'A' },
              { v: 'undo', l: 'Undo with A⁻¹' },
              { v: 'inv', l: 'A⁻¹ alone' },
            ]}
            onChange={(v) => (setPlaying(false), setT(1), set((s) => ({ ...s, view: v })))}
          />
          {!inv ? <span className="badge warn">No inverse: the plane is flattened, so points that landed together cannot be pulled apart again.</span> : <div className="hint">{caption}</div>}
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (set((s) => ({ ...s, view: 'A' })), setT(0), setPlaying(true))} disabled={playing}>
            <Icon name="play" size={13} /> Morph from identity
          </button>
          <Seg value={preset} label="Presets" options={Object.keys(AREAS).map((k) => ({ v: k, l: k }))} onChange={(k) => (set((s) => ({ ...s, A: AREAS[k], view: 'A' })), setT(0), setPlaying(true))} />
        </>
      }
    >
      <AreaPlot A={shown} />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <LinesFigure />
    <ElimFigure />
    <AreaFigure />
  </>
)

export default function Systems() {
  return (
    <>
      <Question>If you know a matrix and its output, can you recover the input? Solving Ax = b is running a matrix backwards, and it does not always work.</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          An equation in two unknowns, like <M>{'x - 2y = -1'}</M>, is satisfied by infinitely many pairs <M>{'(x, y)'}</M>. Plot them all and they form a line. A second equation
          is a second line. A pair that satisfies <em>both</em> equations has to sit on both lines, so solving the system means finding where the lines cross.
        </p>
        <p>
          Two lines can cross once, never (parallel), or everywhere (the same line drawn twice). Those three outcomes are the only ones possible, and they stay the only ones for systems
          of any size. This lesson is about telling them apart and computing the answer.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Tilt the <span className="c-b">blue line</span> slowly towards being parallel with the <span className="c-a">red</span> one. What happens to the crossing point?
          </>
        }
        answer={1}
        why="The closer two lines are to parallel, the further you must travel before they meet. They stop meeting only when they are exactly parallel."
        options={['It stays near the middle', 'It runs off further and further away', 'It disappears the moment the lines start to turn']}
        reveal="Try the Nearly parallel preset: the crossing is off the chart. At exactly parallel it is gone, and det A reads 0."
      />
      <LinesFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Collect the coefficients into a matrix and the system becomes one equation, <M>{'A\\vx = \\mathbf b'}</M>. Row <M>i</M> of <M>A</M> holds the coefficients of equation{' '}
          <M>i</M>, and <M>{'\\mathbf b'}</M> holds the right-hand sides:
        </p>
        <MB>{'\\begin{aligned} \\ca{a_{11}}x + \\ca{a_{12}}y &= \\ca{b_1} \\\\ \\cb{a_{21}}x + \\cb{a_{22}}y &= \\cb{b_2} \\end{aligned} \\quad\\Longleftrightarrow\\quad \\begin{bmatrix} \\ca{a_{11}} & \\ca{a_{12}} \\\\ \\cb{a_{21}} & \\cb{a_{22}} \\end{bmatrix} \\begin{bmatrix} x \\\\ y \\end{bmatrix} = \\begin{bmatrix} \\ca{b_1} \\\\ \\cb{b_2} \\end{bmatrix}'}</MB>
        <p>One number decides whether the 2×2 system has exactly one solution. It is the <strong>determinant</strong>:</p>
        <MB>{'\\det A = \\ca{a_{11}}\\,\\cb{a_{22}} - \\ca{a_{12}}\\,\\cb{a_{21}}'}</MB>
        <p>
          In words: multiply down the main diagonal, subtract the product of the other diagonal. If <M>{'\\det A \\neq 0'}</M> there is exactly one solution. If{' '}
          <M>{'\\det A = 0'}</M> the lines are parallel, and there are none or infinitely many depending on <M>{'\\mathbf b'}</M>. Here is why parallel lines give zero (the reverse also holds, as long as each equation describes a line):
        </p>
        <Steps
          rows={[
            ['\\text{parallel} \\iff (\\cb{a_{21}}, \\cb{a_{22}}) = k\\,(\\ca{a_{11}}, \\ca{a_{12}})', 'Two lines are parallel when their coefficient rows point the same way, one a multiple k of the other.'],
            ['\\det A = \\ca{a_{11}}(k\\ca{a_{12}}) - \\ca{a_{12}}(k\\ca{a_{11}})', 'Substitute the second row into the formula.'],
            ['= 0', 'The two products are identical, so they cancel.'],
          ]}
        />
        <p>
          The column picture from the span lesson says the same thing: <M>{'A\\vx = \\mathbf b'}</M> asks for a recipe <M>{'x\\,\\mathbf a_1 + y\\,\\mathbf a_2 = \\mathbf b'}</M>.
          Independent columns reach every <M>{'\\mathbf b'}</M> exactly once. Columns on one line reach only that line: <M>{'\\mathbf b'}</M> off it has no recipe, and{' '}
          <M>{'\\mathbf b'}</M> on it has infinitely many, thanks to the null space.
        </p>
      </Section>

      <Section id="elimination" no="§3" title="Solving by elimination">
        <p>
          For bigger systems, guessing lines is hopeless. <strong>Gaussian elimination</strong> uses three moves that never change the set of solutions: swap two equations, multiply
          one by a nonzero number, and add a multiple of one equation to another. We apply them to the <strong>augmented matrix</strong> <M>{'[A \\mid \\mathbf b]'}</M>, which is just the
          equations with the letters dropped.
        </p>
        <p>
          The plan: use each row's first nonzero entry (its <strong>pivot</strong>) to wipe out the entries below it, making a staircase of zeros. Then work back up, scaling each pivot to 1
          and clearing above it. Step through it below; the equations beside the matrix change in step.
        </p>
        <ElimFigure no="2" />
        <Worked title="Worked example: elimination">
          <p style={{ margin: 0 }}>
            Solve <M>{'x + y + z = 6'}</M>, <M>{'2x + y - z = 1'}</M>, <M>{'x - y + 2z = 5'}</M> (the One solution system).
          </p>
          <ol>
            <li>
              <M>{'R_2 - 2R_1'}</M> and <M>{'R_3 - R_1'}</M> give <M>{'-y - 3z = -11'}</M> and <M>{'-2y + z = -1'}</M>: <M>x</M> is gone from both.
            </li>
            <li>
              <M>{'R_3 - 2R_2'}</M> gives <M>{'7z = 21'}</M>, so <M>{'z = 3'}</M>.
            </li>
            <li>
              Back up: <M>{'-y - 9 = -11'}</M> gives <M>{'y = 2'}</M>; then <M>{'x + 2 + 3 = 6'}</M> gives <M>{'x = 1'}</M>.
            </li>
            <li>
              Check in the third original equation: <M>{'1 - 2 + 6 = 5'}</M>. Correct.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Figure 2 does the same thing as eight row operations and ends at x = 1, y = 2, z = 3.</p>
        </Worked>
        <Deeper title="Why row operations never change the answer, and what computers do differently">
          <p>
            If <M>{'(x, y, z)'}</M> satisfies equations <M>{'E_1'}</M> and <M>{'E_2'}</M>, it satisfies <M>{'E_2 + kE_1'}</M>: you are adding equal amounts to both sides. The move is also
            reversible (subtract <M>{'kE_1'}</M> again), so no solution is gained or lost. The same goes for swapping and for scaling by a nonzero number.
          </p>
          <p style={{ margin: 0 }}>
            Here we only swap when a pivot is exactly 0, to keep the numbers whole. Real software swaps in the row whose pivot is <em>largest in size, ignoring its sign</em> (partial pivoting), because dividing by a
            tiny pivot magnifies rounding errors. Library solvers such as LAPACK, which NumPy calls, do this.
          </p>
        </Deeper>
      </Section>

      <Section id="det-inverse" no="§4" title="Determinant as area, and the inverse">
        <p>
          The determinant has a picture. From the matrices lesson, <M>A</M> sends the unit square (sides <M>{'\\mathbf e_1, \\mathbf e_2'}</M>) to the parallelogram with sides{' '}
          <M>{'\\ca{\\mathbf a_1}'}</M> and <M>{'\\cb{\\mathbf a_2}'}</M>, the columns. Its area is <M>{'|\\det A|'}</M>, and every grid cell scales the same way, so{' '}
          <M>{'|\\det A|'}</M> is the factor by which <M>A</M> multiplies every area. The sign records orientation: negative means the plane was flipped over.
        </p>
        <p>Writing the columns as <M>{'(a, c)'}</M> and <M>{'(b, d)'}</M>, so that <M>{'\\det A = ad - bc'}</M>, here is the area for the case where all four numbers are positive and <M>{'ad > bc'}</M>:</p>
        <Steps
          rows={[
            ['(a + b)(c + d)', 'Area of the smallest axis-aligned box around the parallelogram.'],
            ['- 2\\cdot\\tfrac12 ac - 2\\cdot\\tfrac12 bd', 'Cut off two right triangles with legs a, c and two with legs b, d (the corners of the box).'],
            ['- 2bc', 'Cut off the two leftover b × c rectangles.'],
            ['= ac + ad + bc + bd - ac - bd - 2bc = ad - bc', 'Expand and cancel: what is left is the parallelogram, with area ad − bc.'],
          ]}
        />
        <p>
          Now the <strong>inverse</strong>. If <M>A</M> moves the plane without flattening it, some matrix moves everything back. That is <M>{'A^{-1}'}</M>, defined by{' '}
          <M>{'A^{-1}A = I'}</M>, where <M>I</M> is the identity matrix that changes nothing. Then <M>{'A\\vx = \\mathbf b'}</M> solves as <M>{'\\vx = A^{-1}\\mathbf b'}</M>. For 2×2
          matrices there is a formula:
        </p>
        <Steps
          rows={[
            ['\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix} = \\begin{bmatrix} ad - bc & -ab + ba \\\\ cd - dc & -cb + da \\end{bmatrix}', 'Multiply rows by columns: swap the diagonal, negate the off-diagonal.'],
            ['= (ad - bc)\\,I', 'The off-diagonal entries cancel; the diagonal is det A twice.'],
            ['\\Rightarrow\\; A^{-1} = \\dfrac{1}{ad - bc}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}', 'Divide by det A. This is only possible when det A ≠ 0.'],
          ]}
        />
        <p>
          The division by <M>{'\\det A'}</M> is the whole story: a flattened plane (area 0) cannot be unflattened, because many points landed on the same spot. Areas also undo:{' '}
          <M>{'\\det A^{-1} = 1/\\det A'}</M>. Press Morph from identity in Figure 3 with the Flip preset and watch the square shrink to a sliver, pass through area 0, and come out
          violet on the other side.
        </p>
        <AreaFigure no="3" />
        <Worked title="Worked example: determinant and inverse">
          <ol style={{ marginTop: 0 }}>
            <li>
              <M>{'A = \\begin{bmatrix} 3 & 1 \\\\ 1 & 2 \\end{bmatrix}'}</M>: <M>{'\\det A = 3\\cdot 2 - 1\\cdot 1 = 5'}</M>, so the unit square becomes a parallelogram of area 5.
            </li>
            <li>
              <M>{'A^{-1} = \\frac15\\begin{bmatrix} 2 & -1 \\\\ -1 & 3 \\end{bmatrix} = \\begin{bmatrix} 0.4 & -0.2 \\\\ -0.2 & 0.6 \\end{bmatrix}'}</M>, with{' '}
              <M>{'\\det A^{-1} = 0.4\\cdot 0.6 - 0.04 = 0.2 = 1/5'}</M>.
            </li>
            <li>
              Solve <M>{'A\\vx = (5, 5)'}</M>: <M>{'\\vx = A^{-1}(5, 5) = (2 - 1,\\; -1 + 3) = (1, 2)'}</M>. Check: <M>{'3 + 2 = 5'}</M> and <M>{'1 + 4 = 5'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Pick the Worked example preset in Figure 3: the area label reads 5 and the inverse readout matches step 2.</p>
        </Worked>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Least squares is a linear system.</strong> The best weights for linear regression solve <M>{'(X^{\\top}X)\\,\\vw = X^{\\top}\\mathbf y'}</M>, the normal equation.
            Widely used libraries avoid inverting <M>{'X^{\\top}X'}</M>. Most do not even form it: they factorize <M>X</M> itself, which loses less accuracy.
          </p>
          <p>
            <strong>Nearly duplicate columns are a warning.</strong> Nearly duplicate features make <M>{'X^{\\top}X'}</M> nearly flat, like the nearly parallel lines in Figure 1: tiny changes in
            the data swing the weights wildly. Ridge regression adds <M>{'\\lambda I'}</M> to push it away from flat.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Determinants measure volume change.</strong> Gaussian likelihoods contain <M>{'\\log\\det\\Sigma'}</M>, and normalizing flows track how much each layer stretches
            probability by <M>{'|\\det|'}</M> of its Jacobian.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Computing A⁻¹ to solve one system.</strong> Elimination is faster and more accurate. The inverse is a concept and a formula for 2×2, not the way to compute.
            </>,
            <>
              <strong>Reading a small determinant as “nearly singular”.</strong> <M>{'0.1\\,I'}</M> has determinant 0.01 yet is perfectly easy to invert. Size alone misleads; compare
              how parallel the rows are.
            </>,
            <>
              <strong>Forgetting the right-hand side.</strong> A row operation applies to the whole row of the augmented matrix, including the <M>{'\\mathbf b'}</M> column.
            </>,
            <>
              <strong>
                Writing <M>{'(AB)^{-1} = A^{-1}B^{-1}'}</M>.
              </strong>{' '}
              To undo “<M>B</M>, then <M>A</M>” you undo <M>A</M> first: <M>{'(AB)^{-1} = B^{-1}A^{-1}'}</M>, like taking off shoes before socks.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="det"
          prompt={
            <>
              What is <M>{'\\det\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}'}</M>?
            </>
          }
          answer={10}
          tol={0}
          hint="Main diagonal product minus the other diagonal product."
          solution={<M>{'4\\cdot 3 - 1\\cdot 2 = 12 - 2 = 10'}</M>}
        />
        <NumQ
          id="solve"
          prompt={
            <>
              Solve <M>{'2x + y = 5'}</M> and <M>{'x - y = 1'}</M>. What is <M>x</M>?
            </>
          }
          answer={2}
          tol={0}
          hint="Add the two equations: y cancels."
          solution={
            <>
              Adding gives <M>{'3x = 6'}</M>, so <M>{'x = 2'}</M> and then <M>{'y = 1'}</M>. Check: <M>{'4 + 1 = 5'}</M>.
            </>
          }
        />
        <MCQ
          id="negdet"
          prompt={
            <>
              A 2×2 matrix has <M>{'\\det A = -2'}</M>. What does it do to the unit square?
            </>
          }
          choices={[
            { t: 'Doubles its area and flips it over', ok: true, why: '|det| = 2 is the area factor; the negative sign means orientation is reversed, like a mirror.' },
            { t: 'Halves its area', why: 'That would be |det| = 0.5. The area factor is |det A| = 2.' },
            { t: 'Shrinks it to nothing', why: 'Only det = 0 flattens the square. A negative determinant is not "less than nothing".' },
            { t: 'Doubles its area and keeps orientation', why: 'The minus sign says the plane is flipped.' },
          ]}
        />
        <MCQ
          id="row"
          prompt={
            <>
              Elimination on a 3×3 system leaves the row <M>{'[\\,0 \\;\\; 0 \\;\\; 0 \\mid 4\\,]'}</M>. What does that tell you?
            </>
          }
          choices={[
            { t: 'There is no solution', ok: true, why: 'The row says 0x + 0y + 0z = 4, i.e. 0 = 4, which no numbers satisfy.' },
            { t: 'One variable is free, so there are infinitely many solutions', why: 'That happens for the row [0 0 0 | 0], which says 0 = 0.' },
            { t: 'z = 4', why: 'z has coefficient 0 in this row, so the row says nothing about z.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Most directions get turned by a matrix. A few special ones are only stretched. Those are the eigenvectors, and their lesson also shows why the determinant equals the product of the stretches.
      </Callout>
    </>
  )
}
