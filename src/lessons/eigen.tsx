import { useState } from 'react'
import { dot, eigSym2, matvec, norm, type Mat } from '../math/linalg'
import { definiteness, eig2, lineAngle, powerIteration, probe, quadForm, rayleigh, symFromEig } from '../math/eigen'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { easeOut, useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, clean, fmt, tex } from '../ui/Tex'

const DEG = Math.PI / 180
const pm = (A: Mat, d = 2) => `\\begin{pmatrix} ${fmt(A[0][0], d)} & ${fmt(A[0][1], d)} \\\\ ${fmt(A[1][0], d)} & ${fmt(A[1][1], d)} \\end{pmatrix}`
const col = (v: number[], c: string, d = 2) => `\\begin{pmatrix} \\${c}{${fmt(v[0], d)}} \\\\ \\${c}{${fmt(v[1], d)}} \\end{pmatrix}`
const angOf = (v: number[]) => ((Math.atan2(v[1], v[0]) / DEG) % 180 + 180) % 180
const lab = (fill: string, size = 13) => ({ font: `600 ${size}px var(--sans)`, fill })

/** The images of the integer grid lines under x ↦ Ax. */
function gridLines(A: Mat, n = 7) {
  const out: number[][][] = []
  for (let k = -n; k <= n; k++) {
    out.push([matvec(A, [k, -n]), matvec(A, [k, n])])
    out.push([matvec(A, [-n, k]), matvec(A, [n, k])])
  }
  return out
}
const ring = (s: Scale, A: Mat, r = 1) => pathOf(s, Array.from({ length: 97 }, (_, i) => matvec(A, [r * Math.cos((i * Math.PI) / 48), r * Math.sin((i * Math.PI) / 48)])))
const longLine = (s: Scale, d: number[], stroke: string, op: number, dash?: string, w = 1.2) => (
  <line x1={s.x(-d[0] * 20)} y1={s.y(-d[1] * 20)} x2={s.x(d[0] * 20)} y2={s.y(d[1] * 20)} stroke={stroke} strokeOpacity={op} strokeDasharray={dash} strokeWidth={w} />
)

function MatSliders({ A, onChange, min = -2, max = 3 }: { A: Mat; onChange: (i: number, j: number, x: number) => void; min?: number; max?: number }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px 14px' }}>
      {[0, 1].flatMap((i) => [0, 1].map((j) => <Slider key={`${i}${j}`} label={`a_{${i + 1}${j + 1}}`} value={A[i][j]} min={min} max={max} step={0.05} onChange={(x) => onChange(i, j, x)} />))}
    </div>
  )
}

/* ---------- Figure 1: hunting for eigenvectors ---------- */

const PRESETS: Record<string, Mat> = {
  Symmetric: [[2, 1], [1, 2]],
  Stretch: [[2, 0], [0, 0.5]],
  Lopsided: [[1.5, 1], [0.25, 1]],
  Flip: [[1, 2], [2, 1]],
  Rotation: [[0.8, -0.6], [0.6, 0.8]],
}
const INIT1 = { A: PRESETS.Symmetric, th: 20, sym: true, grid: true, reveal: false }

export function EigenFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('eigen-fig1', INIT1)
  const [t, setT] = useState(1) // morph parameter: the plane shows (1 − t)I + tA
  const [morph, setMorph] = useState(false)
  const [sweep, setSweep] = useState(false)
  useLoop(() => setT((q) => (q >= 1 ? (setMorph(false), 1) : Math.min(1, q + 0.015))), morph, 40)
  useLoop(() => set((s) => ({ ...s, th: +((s.th + 1) % 360).toFixed(1) })), sweep, 24)
  const g = useGlide(st.A.flat(), 0.2)
  const e = easeOut(t)
  const A: Mat = [[1 - e + e * g[0], e * g[1]], [e * g[2], 1 - e + e * g[3]]]
  const { v, Av, along, side } = probe(A, st.th * DEG)
  const nAv = norm(Av)
  const ang = nAv < 1e-9 ? 0 : lineAngle(v, Av)
  const hit = nAv < 0.03 || ang < 1.5
  const E = eig2(A)
  const sym = Math.abs(A[0][1] - A[1][0]) < 1e-9
  const showEig = (st.reveal || t < 1) && E.real
  const setA = (i: number, j: number, x: number) =>
    set((s) => {
      const B = s.A.map((r) => [...r])
      B[i][j] = x
      if (s.sym && i !== j) B[j][i] = x
      return { ...s, A: B }
    })
  // Strip chart: the along and sideways parts of Av for every probe direction in [0°, 180°).
  const samples = Array.from({ length: 181 }, (_, i) => probe(A, i * DEG))
  const lo = Math.min(-0.5, ...samples.map((p) => Math.min(p.along, p.side))) - 0.4
  const hi = Math.max(0.5, ...samples.map((p) => Math.max(p.along, p.side))) + 1
  const iMax = samples.reduce((b, p, i) => (p.along > samples[b].along ? i : b), 0)
  const iMin = samples.reduce((b, p, i) => (p.side < samples[b].side ? i : b), 0)
  const eigInfo = !E.real
    ? `No real eigen-direction: the eigenvalues are complex, ${fmt(E.values[0])} ± ${fmt(E.im)}i. Every vector gets turned.`
    : E.defective
      ? `Only one eigen-direction (${fmt(angOf(E.vectors[0]), 1)}°) with repeated λ = ${fmt(E.values[0])}. A shear-like matrix.`
      : `λ₁ = ${fmt(E.values[0])} at ${fmt(angOf(E.vectors[0]), 1)}°, λ₂ = ${fmt(E.values[1])} at ${fmt(angOf(E.vectors[1]), 1)}°. They are ${fmt(lineAngle(E.vectors[0], E.vectors[1]), 1)}° apart${sym ? ', as they must be for a symmetric matrix.' : '.'}`
  return (
    <Figure
      no={no}
      title="Turn v until A stops turning it"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setSweep(false), setT(1))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`A\\ca{\\vv} = ${pm(A)}${col(v.map(clean), 'ca')} = ${col(Av.map(clean), 'cd')}`, true) }} />
          <Readout
            rows={[
              [<Key c="cd">{'\\vv\\cdot A\\vv\\ \\text{(along)}'}</Key>, fmt(clean(along))],
              [<Key c="cc">{'\\vv^{\\perp}\\cdot A\\vv\\ \\text{(sideways)}'}</Key>, fmt(clean(side))],
              ['Angle between v and Av', `${fmt(ang, 1)}°`],
            ]}
          />
          <div className="hint">
            {hit ? (
              <>
                <span className="badge ok">Eigenvector</span> <M>{'A\\vv = \\ce{\\lambda}\\vv'}</M> with <M>{`\\ce{\\lambda} = ${fmt(along)}`}</M>.{' '}
                {along < -0.03 ? 'Negative: A flips v to point backwards.' : Math.abs(along) <= 0.03 ? 'Zero: A flattens this direction to nothing.' : Math.abs(along - 1) < 0.005 ? 'One: A leaves this direction as it is.' : along < 1 ? 'Below 1: A only shrinks this direction.' : 'A only stretches this direction.'}{' '}
                The opposite arrow, at {fmt((st.th + 180) % 360, 1)}°, lies on the same line, so it counts as the same eigen-direction.
              </>
            ) : (
              <>A knocks v {fmt(ang, 1)}° off its own line. Keep turning v.</>
            )}
          </div>
          <Slider label="\theta\ \text{(direction of }\mathbf v)" value={st.th} min={0} max={360} step={0.5} digits={1} color="var(--ca)" onChange={(th) => set((s) => ({ ...s, th }))} />
          <MatSliders A={st.A} onChange={setA} />
          <Toggle checked={st.sym} onChange={(b) => set((s) => ({ ...s, sym: b, A: b ? [[s.A[0][0], s.A[0][1]], [s.A[0][1], s.A[1][1]]] : s.A }))}>
            Keep A symmetric (<M>{'a_{21} = a_{12}'}</M>)
          </Toggle>
          {st.reveal && <div className="hint">{eigInfo}</div>}
        </>
      }
      foot={
        <>
          <Seg value="" label="Matrix presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, A: PRESETS[k], sym: PRESETS[k][0][1] === PRESETS[k][1][0] }))} />
          <button className="btn" onClick={() => (setT(0), setMorph(true))} disabled={morph}>
            <Icon name="play" size={13} /> Apply A slowly
          </button>
          <button className="btn ghost" onClick={() => setSweep((q) => !q)}>
            <Icon name={sweep ? 'pause' : 'play'} size={13} /> {sweep ? 'Stop sweep' : 'Sweep v around'}
          </button>
          <Toggle checked={st.grid} onChange={(b) => set((s) => ({ ...s, grid: b }))}>
            Grid
          </Toggle>
          <Toggle checked={st.reveal} onChange={(b) => set((s) => ({ ...s, reveal: b }))}>
            Reveal eigen-directions
          </Toggle>
          {st.reveal &&
            E.real &&
            E.vectors.slice(0, E.defective ? 1 : 2).map((ev, k) => (
              <button key={k} className="btn ghost" onClick={() => (setSweep(false), set((s) => ({ ...s, th: +angOf(ev).toFixed(2) })))}>
                <Icon name="target" size={13} /> Snap to v{k + 1}
              </button>
            ))}
        </>
      }
    >
      <Plot dom={[-3.6, 3.6, -3.6, 3.6]} equal maxH={430} label="The probe vector v, its image Av, and the plane after the matrix A acts" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {st.grid && gridLines(A).map(([a, b], i) => <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--cb)" strokeOpacity={0.14} />)}
            <path d={ring(s, [[1, 0], [0, 1]])} fill="none" stroke="var(--ink-4)" strokeDasharray="2 4" />
            <path d={ring(s, A)} fill="none" stroke="var(--cb)" strokeOpacity={0.55} strokeWidth={1.2} />
            {showEig &&
              E.vectors.slice(0, E.defective ? 1 : 2).map((ev, k) => (
                <g key={k}>
                  {longLine(s, ev, 'var(--ce)', 0.7, '6 5')}
                  <text x={s.x(ev[0] * 3.1) + (ev[0] > 0 ? -4 : 4)} y={s.y(ev[1] * 3.1) - 6} textAnchor={ev[0] > 0 ? 'end' : 'start'} style={lab('var(--ce)', 12)}>
                    λ{k + 1} = {fmt(E.values[k])}
                  </text>
                </g>
              ))}
            {longLine(s, v, 'var(--ca)', hit ? 0.55 : 0.2)}
            <Arrow s={s} from={[0, 0]} to={Av} color="var(--cd)" width={hit ? 3.6 : 2.2} />
            <Arrow s={s} from={[0, 0]} to={v} color="var(--ca)" width={2.4} />
            <text x={s.x(Av[0] * 1.1)} y={s.y(Av[1] * 1.1) + 5} textAnchor="middle" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--cd)' }}>
              Av
            </text>
            <text x={s.x(v[0] * 0.55) + 6} y={s.y(v[1] * 0.55) - 6} style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ca)' }}>
              v
            </text>
            {t < 1 && (
              <text x={s.x(-3.45)} y={s.y(3.25)} style={lab('var(--ink-2)', 12)}>
                (1 − t)I + tA, t = {fmt(e)}
              </text>
            )}
            <Handle s={s} x={v[0]} y={v[1]} color="var(--ca)" label="Probe vector v (drag around the circle)" onMove={(x, y) => (setSweep(false), set((q) => ({ ...q, th: +((((Math.atan2(y, x) / DEG) % 360) + 360) % 360).toFixed(1) })))} />
          </>
        )}
      </Plot>
      <Plot dom={[0, 180, lo, hi]} aspect={3.4} maxH={170} label="Along and sideways components of Av for every direction of v" xlabel="θ (degrees)">
        {(s) => (
          <>
            <path d={fnPath(s, (q) => probe(A, q * DEG).along)} fill="none" stroke="var(--cd)" strokeWidth={1.8} />
            <path d={fnPath(s, (q) => probe(A, q * DEG).side)} fill="none" stroke="var(--cc)" strokeWidth={1.8} />
            <text x={s.x(Math.min(150, Math.max(8, iMax)))} y={s.y(samples[iMax].along) - 7} textAnchor="middle" style={lab('var(--cd)', 11.5)}>
              along
            </text>
            <text x={s.x(Math.min(150, Math.max(14, iMin)))} y={s.y(samples[iMin].side) + 15} textAnchor="middle" style={lab('var(--cc)', 11.5)}>
              sideways
            </text>
            <line x1={s.x(st.th % 180)} x2={s.x(st.th % 180)} y1={s.y(lo)} y2={s.y(hi)} stroke="var(--ca)" strokeWidth={1.2} />
            <circle cx={s.x(st.th % 180)} cy={s.y(side)} r={4} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.5} />
            {showEig && E.vectors.map((ev, k) => <circle key={k} cx={s.x(angOf(ev))} cy={s.y(0)} r={4.5} fill="none" stroke="var(--ce)" strokeWidth={2} />)}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: power iteration ---------- */

const PMATS = {
  fast: { l1: 3, l2: 0.6, l: 'λ₂/λ₁ = 0.2' },
  slow: { l1: 3, l2: 2.7, l: 'λ₂/λ₁ = 0.9' },
  tie: { l1: 2, l2: -2, l: 'λ₂ = −λ₁' },
}
type PK = keyof typeof PMATS
const KMAX = 40
const V1 = [Math.cos(30 * DEG), Math.sin(30 * DEG)]

export function PowerFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('eigen-fig2', { kind: 'fast' as PK, x0: [-0.45, 0.89] })
  const [k, setK] = useState(0)
  const [playing, setPlaying] = useState(false)
  const P = PMATS[st.kind]
  const A = symFromEig(P.l1, P.l2, 30)
  const all = powerIteration(A, st.x0, KMAX)
  const x = all[k]
  const Ax = matvec(A, x)
  const errs = all.map((q) => Math.max(1e-6, lineAngle(q, V1)))
  const step = () => setK((q) => (q >= KMAX ? (setPlaying(false), q) : q + 1))
  useLoop(step, playing, 2.5)
  const ratio = Math.abs(P.l2 / P.l1)
  return (
    <Figure
      no={no}
      title="Power iteration: multiply by A, rescale, repeat"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ca{\\vx_{${k + 1}}} = \\frac{A\\ca{\\vx_{${k}}}}{\\|A\\ca{\\vx_{${k}}}\\|} = \\frac{1}{${fmt(norm(Ax))}}${col(Ax, 'cd')}`, true) }} />
          <Readout
            rows={[
              [<Key c="ca" name="Current vector">{'\\vx_k'}</Key>, `(${fmt(x[0], 3)}, ${fmt(x[1], 3)})`],
              [<>Eigenvalue estimate <M>{'\\hat\\lambda = \\vx_k^{\\top}A\\vx_k'}</M></>, fmt(rayleigh(A, x), 4)],
              [<Key c="ce">{'\\lambda_1\\ \\text{(true)}'}</Key>, fmt(P.l1, 4)],
              ['Angle to v₁', `${fmt(lineAngle(x, V1), 3)}°`],
            ]}
          />
          <Plot dom={[0, KMAX, -6, 2.2]} aspect={1.7} maxH={170} label="Angle error on a log scale against step" xlabel="step k" ylabel="log₁₀ error (°)">
            {(s) => (
              <>
                {ratio < 1 && <path d={fnPath(s, (q) => Math.log10(errs[0]) + q * Math.log10(ratio))} fill="none" stroke="var(--ink-4)" strokeDasharray="4 4" />}
                <path d={pathOf(s, errs.slice(0, k + 1).map((q, i) => [i, Math.log10(q)]))} fill="none" stroke="var(--ca)" strokeWidth={1.6} />
                {errs.slice(0, k + 1).map((q, i) => (
                  <circle key={i} cx={s.x(i)} cy={s.y(Math.log10(q))} r={2.2} fill="var(--ca)" />
                ))}
              </>
            )}
          </Plot>
          <div className="hint">
            {ratio < 1
              ? `Each step multiplies the error by about |λ₂/λ₁| = ${fmt(ratio, 2)} (the dashed line). The closer λ₂ is to λ₁, the slower the crawl.`
              : 'Both eigenvalues have size 2, so neither wins: the iterate flips between two directions forever and never settles.'}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (setPlaying(false), setK(0))} counter={`k = ${k}`} />
          <Seg value={st.kind} label="Matrix" options={(Object.keys(PMATS) as PK[]).map((q) => ({ v: q, l: PMATS[q].l }))} onChange={(kind) => (set((s) => ({ ...s, kind })), setK(0), setPlaying(false))} />
          <button className="btn ghost" onClick={() => (reset(), setK(0), setPlaying(false))}>
            <Icon name="reset" size={13} /> Start vector
          </button>
        </>
      }
    >
      <Plot dom={[-3.2, 3.2, -3.2, 3.2]} equal maxH={420} label="Power iteration iterates on the unit circle approaching the top eigenvector" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {longLine(s, V1, 'var(--ce)', 0.7, '6 5')}
            {longLine(s, [-V1[1], V1[0]], 'var(--ce)', 0.25, '2 5')}
            <text x={s.x(V1[0] * 2.95)} y={s.y(V1[1] * 2.95) - 8} textAnchor="end" style={lab('var(--ce)')}>
              v₁ (λ₁ = {P.l1})
            </text>
            <path d={ring(s, [[1, 0], [0, 1]])} fill="none" stroke="var(--ink-4)" strokeDasharray="2 4" />
            <path d={ring(s, A)} fill="none" stroke="var(--cb)" strokeOpacity={0.45} />
            {all.slice(0, k + 1).map((q, i) => (
              <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={3.2} fill="var(--ca)" fillOpacity={0.15 + (0.6 * (i + 1)) / (k + 1)} />
            ))}
            <line x1={s.x(x[0])} y1={s.y(x[1])} x2={s.x(Ax[0])} y2={s.y(Ax[1])} stroke="var(--ink-4)" strokeDasharray="2 3" />
            <Arrow s={s} from={[0, 0]} to={Ax} color="var(--cd)" width={1.8} />
            <Arrow s={s} from={[0, 0]} to={x} color="var(--ca)" width={2.4} />
            <text x={s.x(Ax[0]) + 8} y={s.y(Ax[1]) + 4} style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cd)' }}>
              Ax<tspan fontSize="10">k</tspan>
            </text>
            <Handle s={s} x={st.x0[0]} y={st.x0[1]} shape="diamond" color="var(--ink)" r={6} label="Starting vector x₀" onMove={(a, b) => (set((q) => ({ ...q, x0: [a, b].map((c) => +(c / (Math.hypot(a, b) || 1)).toFixed(3)) })), setK(0), setPlaying(false))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 3: quadratic forms ---------- */

const QPRE: Record<string, number[]> = { Bowl: [2, 0.6, 1], Valley: [1, 1, 1], Saddle: [1, 2, 1], Dome: [-1.5, 0.5, -1] }
const SHAPE: Record<string, string> = { 'positive definite': 'a bowl', 'positive semidefinite': 'a flat-bottomed valley', indefinite: 'a saddle', 'negative definite': 'a dome', 'negative semidefinite': 'a ridge', zero: 'a flat plane' }
const LEVELS = [-12, -6, -3, -1.5, -0.5, 0.5, 1.5, 3, 6, 12]

export function QuadFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('eigen-fig3', { q: [2, 0.6, 1], x: [1.2, 0.8] })
  const [a, b, d] = useGlide(st.q, 0.2, 700)
  const A = [[a, b], [b, d]]
  const E = eigSym2(A)
  const [l1, l2] = E.values
  const cls = definiteness(l1, l2, 1e-3)
  const f = (x: number, y: number) => quadForm(A, [x, y])
  const iso = contours(f, [-3, 3, -3, 3], LEVELS, 60)
  const zero = contours(f, [-3, 3, -3, 3], [0], 60)[0]
  const x = st.x
  const y = E.vectors.map((ev) => dot(ev, x))
  const setQ = (i: number, v: number) => set((s) => ({ ...s, q: s.q.map((w, j) => (j === i ? v : w)) }))
  const ok = cls === 'positive definite' || cls === 'positive semidefinite'
  return (
    <Figure
      no={no}
      title="The quadratic form xᵀAx: its shape is set by the eigenvalue signs"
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
              __html: tex(
                `\\begin{aligned} f(\\vx) &= ${fmt(a)}x_1^2 + 2(${fmt(b)})x_1x_2 + ${fmt(d)}x_2^2 \\\\ &= \\ce{${fmt(l1)}}(${fmt(y[0])})^2 + (\\ce{${fmt(l2)}})(${fmt(y[1])})^2 \\\\ &= ${fmt(f(x[0], x[1]))} \\end{aligned}`,
                true,
              ),
            }}
          />
          <div className="hint">
            <span className={'badge ' + (ok ? 'ok' : 'warn')}>{cls}</span> The surface is {SHAPE[cls]}.{' '}
            {ok ? 'No direction goes downhill from the origin.' : 'Along an eigenvector with a negative eigenvalue the surface falls away.'}
          </div>
          <Slider label="a\ \text{(top-left entry)}" value={st.q[0]} min={-2} max={3} step={0.05} color="var(--ca)" onChange={(v) => setQ(0, v)} />
          <Slider label="b\ \text{(both off-diagonal entries)}" value={st.q[1]} min={-2} max={2} step={0.05} color="var(--ca)" onChange={(v) => setQ(1, v)} />
          <Slider label="d\ \text{(bottom-right entry)}" value={st.q[2]} min={-2} max={3} step={0.05} color="var(--ca)" onChange={(v) => setQ(2, v)} />
          <Plot dom={[-2.5, 2.5, -6, 6]} aspect={1.7} maxH={160} label="Cross-sections along the two eigenvectors" xlabel="distance along the eigenvector">
            {(s) => (
              <>
                <path d={fnPath(s, (q) => l1 * q * q)} fill="none" stroke="var(--ce)" strokeWidth={1.8} />
                <path d={fnPath(s, (q) => l2 * q * q)} fill="none" stroke="var(--ce)" strokeWidth={1.8} strokeDasharray="5 4" />
                <text x={s.x(1.55)} y={s.y(Math.max(-5.2, Math.min(5.2, l1 * 2.4))) + (l1 >= 0 ? 4 : -4)} style={lab('var(--ce)', 11)}>
                  λ₁t²
                </text>
                <text x={s.x(-2.35)} y={s.y(Math.max(-5.2, Math.min(5.2, l2 * 2.4))) + (l2 >= 0 ? 4 : -4)} style={lab('var(--ce)', 11)}>
                  λ₂t²
                </text>
              </>
            )}
          </Plot>
          <div className="hint">Slices through the surface along v₁ (solid) and v₂ (dashed). Each slice is a parabola whose curvature is an eigenvalue.</div>
        </>
      }
      foot={<Seg value="" label="Presets" options={Object.keys(QPRE).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, q: QPRE[k] }))} />}
    >
      <Plot
        dom={[-3, 3, -3, 3]}
        equal
        maxH={440}
        label="Contours of the quadratic form with eigenvector axes"
        xlabel="x₁"
        ylabel="x₂"
        heat={{ key: `${a.toFixed(3)},${b.toFixed(3)},${d.toFixed(3)}`, f: (p, q) => 0.5 + 0.5 * Math.tanh(f(p, q) / 5), colors: ['--neg', '--pos', '--paper'], alpha: 0.3 }}
      >
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.4} strokeWidth={0.9} />
            ))}
            <path d={segPath(s, zero.segs)} fill="none" stroke="var(--ink)" strokeDasharray="4 4" strokeOpacity={0.55} />
            {E.vectors.map((ev, k) => (
              <g key={k}>
                {longLine(s, ev, 'var(--ce)', 0.85, k ? '5 4' : undefined, 1.5)}
                <text x={s.x(ev[0] * 2.55) + 6} y={s.y(ev[1] * 2.55) - 6} style={lab('var(--ce)', 12)}>
                  λ{k + 1} = {fmt(E.values[k])}
                </text>
              </g>
            ))}
            <Handle s={s} x={x[0]} y={x[1]} color="var(--ink)" shape="diamond" r={6} label="Point x" onMove={(p, q) => set((z) => ({ ...z, x: [+p.toFixed(2), +q.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <EigenFigure />
    <PowerFigure />
    <QuadFigure />
  </>
)

export default function Eigen() {
  return (
    <>
      <Question>A matrix twists and stretches every arrow it touches. Are there directions it leaves pointing the same way, and why does so much of machine learning hinge on them?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          The figure below is that machine at work. The red arrow <M>{'\\ca{\\vv}'}</M> is what you put in. The green arrow <M>{'\\cd{A\\vv}'}</M> is what comes out of the{' '}
          <Term t="matrix">matrix</Term> <M>A</M>. Turn the red one and watch the green one. Most of the time they point different ways.
        </p>
        <p>
          In a few special directions they line up. There the matrix does not turn the arrow, it only changes its length. Those directions are the <Term t="eigenvector">eigenvectors</Term>, and the
          number that says how much longer or shorter is the eigenvalue. This is why they matter: once you know them, a grid of numbers that seemed to twist everything is just a few plain stretches.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The figure starts with <M>{'A = \\begin{pmatrix} 2 & 1 \\\\ 1 & 2 \\end{pmatrix}'}</M>. Turn <span className="c-a">v</span> all the way around. How many different lines through the centre
            keep <span className="c-d">Av</span> on <span className="c-a">v</span>'s own line? Two arrows pointing opposite ways lie on the same line, so they count once.
          </>
        }
        answer={1}
        why="One line points at 45° and gets stretched 3 times. The other points at 135° and is left as it is. A full turn passes each line twice, once at each end, so you will see it happen at four angles: 45°, 135°, 225° and 315°. Four angles, but only two lines."
        options={['No line', 'Exactly two lines', 'Every line']}
        reveal="Press 'Sweep v around' and watch the green arrow land on the faint red line. Then try the Rotation preset, where it never happens."
      />
      <EigenFigure no="1" />
      <p>
        The strip under the plane splits <M>{'\\cd{A\\vv}'}</M> into two parts for every direction <M>\theta</M>: how much of it points along <M>{'\\ca{\\vv}'}</M> (green) and how hard it pushes
        sideways (gold). Eigenvectors are exactly where the sideways push is zero. Press <b>Apply A slowly</b> with the eigen-directions revealed: while the whole grid swings, arrows on the
        violet lines only slide in and out along them.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write the matrix as <M>{'A = \\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}'}</M>. A nonzero vector <M>{'\\ce{\\vv}'}</M> is an eigenvector of <M>A</M> with eigenvalue{' '}
          <M>{'\\ce{\\lambda}'}</M> (the Greek letter lambda, a plain number) when
        </p>
        <MB>{'A\\ce{\\vv} = \\ce{\\lambda}\\,\\ce{\\vv}'}</MB>
        <p>
          In words: multiplying <M>{'\\vv'}</M> by the whole matrix gives the same result as multiplying it by one number. If <M>{'\\lambda > 1'}</M> the arrow grows, if{' '}
          <M>{'0 < \\lambda < 1'}</M> it shrinks, if <M>{'\\lambda < 0'}</M> it flips backwards, and <M>{'\\lambda = 0'}</M> crushes it to the origin. Any nonzero multiple of an eigenvector is also
          an eigenvector, so what we really find is a line.
        </p>
        <p>To find the eigenvalues without hunting by angle, solve the characteristic equation (derived in §4):</p>
        <MB>{'\\ce{\\lambda}^2 - \\underbrace{(a + d)}_{\\operatorname{tr}A}\\,\\ce{\\lambda} + \\underbrace{(ad - bc)}_{\\det A} = 0'}</MB>
        <p>
          It is an ordinary quadratic in <M>{'\\lambda'}</M>. Its coefficients are the trace (the sum of the diagonal, <M>{'a + d'}</M>) and the determinant (<M>{'ad - bc'}</M>, the factor by
          which <M>A</M> scales areas). So the two eigenvalues always satisfy <M>{'\\lambda_1 + \\lambda_2 = \\operatorname{tr}A'}</M> and <M>{'\\lambda_1\\lambda_2 = \\det A'}</M>. If the
          quadratic has no real roots, every direction is turned. A rotation by anything other than a half-turn or a full turn is the simplest example.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take <M>{'A = \\begin{pmatrix} 2 & 1 \\\\ 1 & 2 \\end{pmatrix}'}</M>, the default of Figure 1.
          </p>
          <ol>
            <li>
              Trace <M>{'2 + 2 = 4'}</M>, determinant <M>{'2\\cdot2 - 1\\cdot1 = 3'}</M>. Equation: <M>{'\\lambda^2 - 4\\lambda + 3 = 0'}</M>, which factors as{' '}
              <M>{'(\\lambda - 3)(\\lambda - 1) = 0'}</M>. So <M>{'\\lambda_1 = 3'}</M>, <M>{'\\lambda_2 = 1'}</M>.
            </li>
            <li>
              Eigenvector for 3: solve <M>{'(A - 3I)\\vv = 0'}</M>, i.e. <M>{'-v_1 + v_2 = 0'}</M>. So <M>{'\\vv_1 \\propto (1, 1)'}</M>, the 45° line. Unit length:{' '}
              <M>{'(0.71, 0.71)'}</M>.
            </li>
            <li>
              Check: <M>{'A(0.71, 0.71) = (2.12, 2.12) = 3\\times(0.71, 0.71)'}</M>.
            </li>
            <li>
              Eigenvector for 1: <M>{'v_1 + v_2 = 0'}</M>, so <M>{'\\vv_2 \\propto (-1, 1)'}</M>, the 135° line. Note <M>{'\\vv_1\\cdot\\vv_2 = 0'}</M>: they are perpendicular.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Set θ to 45 in Figure 1: the readout shows Av = (2.12, 2.12) and along = 3.00. At 135 it shows along = 1.00.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the equation comes from, and why symmetry matters">
        <Steps
          rows={[
            ['A\\vv = \\lambda\\vv', 'The definition.'],
            ['A\\vv - \\lambda I\\vv = \\mathbf 0', 'Move everything left. I is the identity matrix (1s on the diagonal), and Iv = v, so λv = λIv.'],
            ['(A - \\lambda I)\\,\\vv = \\mathbf 0', 'Factor out v. The matrix A − λI sends a nonzero vector to zero.'],
            ['\\det(A - \\lambda I) = 0', 'A matrix that crushes a nonzero vector flattens the plane onto a line, so it scales area by 0.'],
            ['(a-\\lambda)(d-\\lambda) - bc = 0', 'The 2×2 determinant formula applied to A − λI. Expanding gives the quadratic in §2.'],
          ]}
        />
        <p>
          A matrix is symmetric when it equals its transpose, <M>{'A = A^{\\top}'}</M> (so <M>{'b = c'}</M>). Symmetric matrices have a guarantee: eigenvectors with different eigenvalues are
          perpendicular. The key fact is that for symmetric <M>A</M> you can move it across a dot product: <M>{'(A\\vu)\\cdot\\vw = \\vu\\cdot(A\\vw)'}</M>.
        </p>
        <Steps
          rows={[
            ['\\lambda_1(\\vv_1\\cdot\\vv_2) = (A\\vv_1)\\cdot\\vv_2', 'Replace λ₁v₁ by Av₁.'],
            ['= \\vv_1\\cdot(A\\vv_2) = \\lambda_2(\\vv_1\\cdot\\vv_2)', 'Move A across (allowed because A is symmetric), then use Av₂ = λ₂v₂.'],
            ['(\\lambda_1 - \\lambda_2)(\\vv_1\\cdot\\vv_2) = 0', 'Subtract the two ends.'],
            ['\\vv_1\\cdot\\vv_2 = 0', 'λ₁ ≠ λ₂, so the dot product must vanish: the eigenvectors are orthogonal.'],
          ]}
        />
        <p>
          Try the Lopsided preset (not symmetric): its eigen-directions are only about 56° apart. Tick "Keep A symmetric" and they snap to 90°.
        </p>
        <Deeper title="The spectral theorem: A = QΛQᵀ">
          <p>
            Put the unit eigenvectors of a symmetric matrix as the columns of <M>Q</M> and the eigenvalues on the diagonal of <M>{'\\Lambda'}</M>. Then{' '}
            <M>{'A = Q\\Lambda Q^{\\top}'}</M>. Read right to left: <M>{'Q^{\\top}'}</M> rotates the eigenvectors onto the axes, <M>{'\\Lambda'}</M> stretches each axis by its eigenvalue,{' '}
            <M>Q</M> rotates back. Every symmetric matrix is a pure stretch along perpendicular axes, seen from a tilted viewpoint. The SVD lesson extends this to every matrix.
          </p>
        </Deeper>
      </Section>

      <Section id="power" no="§5" title="Finding the top eigenvector by repetition">
        <p>
          For big matrices nobody solves the characteristic equation. Instead: start with a random vector (it almost surely has some component along the top eigenvector), multiply by <M>A</M>, rescale to length 1, and repeat. This is power iteration. Each
          multiplication boosts the eigen-direction with the largest <M>{'|\\lambda|'}</M> more than the others, so it gradually takes over.
        </p>
        <Steps
          rows={[
            ['\\vx_0 = \\alpha_1\\vv_1 + \\alpha_2\\vv_2', 'Write the start as a mix of the two eigenvectors (α₁, α₂ are just the mixing amounts).'],
            ['A^k\\vx_0 = \\alpha_1\\lambda_1^k\\vv_1 + \\alpha_2\\lambda_2^k\\vv_2', 'Each multiplication by A scales each eigen-piece by its own λ.'],
            ['= \\lambda_1^k\\Big(\\alpha_1\\vv_1 + \\alpha_2\\big(\\tfrac{\\lambda_2}{\\lambda_1}\\big)^k\\vv_2\\Big)', 'Factor out λ₁ᵏ. Rescaling to length 1 removes it.'],
            ['\\big|\\tfrac{\\lambda_2}{\\lambda_1}\\big|^k \\to 0', 'If |λ₂| < |λ₁| the v₂ piece fades geometrically, leaving the direction of v₁.'],
          ]}
        />
        <PowerFigure no="2" />
        <p>
          The ratio <M>{'|\\lambda_2/\\lambda_1|'}</M> is the speed limit. At 0.2 each step cuts the error fivefold; at 0.9 it takes about 22 steps just to cut it tenfold. The estimate{' '}
          <M>{'\\hat\\lambda = \\vx_k^{\\top}A\\vx_k'}</M> (the Rayleigh quotient) converges to <M>{'\\lambda_1'}</M> too. For a symmetric <M>A</M> it is faster still: each step shrinks its error by the square of that ratio.
        </p>
      </Section>

      <Section id="psd" no="§6" title="Quadratic forms and positive semidefinite matrices">
        <p>
          A symmetric matrix <M>{'A = \\begin{pmatrix} a & b \\\\ b & d \\end{pmatrix}'}</M> also defines a surface, the quadratic form:
        </p>
        <MB>{'f(\\vx) = \\vx^{\\top}A\\vx = a\\,x_1^2 + 2b\\,x_1x_2 + d\\,x_2^2'}</MB>
        <p>
          Read it as "the dot product of <M>{'\\vx'}</M> with <M>{'A\\vx'}</M>". In the eigenvector coordinates <M>{'y_i = \\vv_i\\cdot\\vx'}</M> the cross term disappears:
        </p>
        <Steps
          rows={[
            ['\\vx = y_1\\vv_1 + y_2\\vv_2', 'The eigenvectors of a symmetric A are perpendicular unit vectors, so they work as axes.'],
            ['A\\vx = \\lambda_1y_1\\vv_1 + \\lambda_2y_2\\vv_2', 'A scales each eigen-piece by its eigenvalue.'],
            ['\\vx^{\\top}A\\vx = \\lambda_1y_1^2 + \\lambda_2y_2^2', 'Dot the two lines. Cross terms contain v₁·v₂ = 0, and vᵢ·vᵢ = 1.'],
          ]}
        />
        <p>
          So the eigenvalue signs set the shape. Both positive: every direction goes uphill, a bowl. One zero and one positive: a flat-bottomed valley. Opposite signs: a saddle. <M>A</M> is called{' '}
          <b>positive semidefinite</b> (PSD) when <M>{'\\vx^{\\top}A\\vx \\ge 0'}</M> for every <M>{'\\vx'}</M>, which by the last line happens exactly when every eigenvalue is{' '}
          <M>{'\\ge 0'}</M> (positive definite when all are <M>{'> 0'}</M>).
        </p>
        <QuadFigure no="3" />
        <p>
          Click Bowl, then Valley, then Saddle and watch the surface morph: the moment <M>{'\\lambda_2'}</M> crosses zero, the closed rings open into a valley and then into a saddle, and the
          dashed slice in the side panel flips from a cup to a cap. The dashed black contour is where <M>{'f = 0'}</M>.
        </p>
        <Deeper title="Every covariance matrix is PSD">
          <Steps
            rows={[
              ['\\vu^{\\top}C\\vu = \\tfrac1n\\sum_i \\vu^{\\top}(\\vx_i-\\boldsymbol\\mu)(\\vx_i-\\boldsymbol\\mu)^{\\top}\\vu', 'Write the covariance C as an average of outer products of centred points.'],
              ['= \\tfrac1n\\sum_i \\big(\\vu\\cdot(\\vx_i-\\boldsymbol\\mu)\\big)^2 \\ge 0', 'Each term is a squared number: the variance of the data projected onto u.'],
            ]}
          />
          <p>
            Variance cannot be negative, so covariance matrices are always PSD. This is why PCA can treat their eigenvalues as amounts of variance.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>PCA.</strong> The principal components are the eigenvectors of the data's <Term t="covariance">covariance</Term> matrix, and each eigenvalue is the variance captured along
            its direction.
          </p>
          <p>
            <strong>Curvature of a loss.</strong> Near a minimum, a loss looks like the quadratic form of its Hessian (the matrix of second derivatives). All eigenvalues positive means a bowl; a mix of positive and negative eigenvalues
            means a <Term t="saddle">saddle</Term>. The largest eigenvalue caps the learning rate: gradient descent is stable only for <M>{'\\eta < 2/\\lambda_{\\max}'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Power iteration in practice.</strong> PageRank is power iteration on the web's link matrix. Spectral normalization in GANs runs one power-iteration step per training step
            to estimate a layer's largest stretch factor. Kernel and Gram matrices must be PSD for SVMs and Gaussian processes to make sense.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Expecting every matrix to have real eigenvectors.</strong> A rotation turns every direction (try the Rotation preset: the gold curve never touches zero). Its eigenvalues are
              complex.
            </>,
            <>
              <strong>"PSD means all entries are positive."</strong> <M>{'\\begin{pmatrix} 1 & 2 \\\\ 2 & 1 \\end{pmatrix}'}</M> has only positive entries but eigenvalue −1:{' '}
              <M>{'\\vx = (1, -1)'}</M> gives <M>{'1 - 4 + 1 = -2'}</M>. PSD is about eigenvalues, not entries.
            </>,
            <>
              <strong>Treating an eigenvector as unique.</strong> Any nonzero multiple works, so software may return <M>{'-\\vv'}</M> where you expected <M>{'\\vv'}</M>. Compare lines, not arrows.
            </>,
            <>
              <strong>Assuming eigenvectors are always perpendicular.</strong> That is guaranteed only for symmetric matrices. The Lopsided preset shows two eigen-directions at an acute angle.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="eig-av"
          prompt={
            <>
              For <M>{'A = \\begin{pmatrix} 3 & 1 \\\\ 2 & 2 \\end{pmatrix}'}</M> and <M>{'\\vv = (1, 1)'}</M>, compute <M>{'A\\vv'}</M>. It is a multiple of <M>{'\\vv'}</M>. What is the eigenvalue?
            </>
          }
          answer={4}
          tol={0}
          hint="Row times vector: the first entry is 3·1 + 1·1, the second is 2·1 + 2·1. Then compare with (1, 1)."
          solution={
            <>
              <M>{'A\\vv = (4, 4) = 4\\,(1, 1)'}</M>, so <M>{'\\lambda = 4'}</M>. The trace is 5, so the other eigenvalue is <M>{'5 - 4 = 1'}</M>.
            </>
          }
        />
        <NumQ
          id="eig-quad"
          prompt={
            <>
              Evaluate the quadratic form of <M>{'A = \\begin{pmatrix} 2 & 1 \\\\ 1 & 2 \\end{pmatrix}'}</M> at <M>{'\\vx = (1, -2)'}</M>.
            </>
          }
          answer={6}
          tol={0}
          hint="Use a x₁² + 2b x₁x₂ + d x₂² with a = 2, b = 1, d = 2."
          solution={<M>{'2(1)^2 + 2(1)(1)(-2) + 2(-2)^2 = 2 - 4 + 8 = 6'}</M>}
        />
        <MCQ
          id="eig-psd"
          prompt="Which of these symmetric matrices is positive semidefinite?"
          choices={[
            { t: <M>{'\\begin{pmatrix} 1 & 2 \\\\ 2 & 1 \\end{pmatrix}'}</M>, why: 'Its eigenvalues are 3 and −1. The point (1, −1) gives a negative value, −2.' },
            { t: <M>{'\\begin{pmatrix} 1 & 1 \\\\ 1 & 1 \\end{pmatrix}'}</M>, ok: true, why: 'Eigenvalues 2 and 0, both ≥ 0. Its surface is (x₁ + x₂)²: a valley that is flat along (1, −1). Try the Valley preset.' },
            { t: <M>{'\\begin{pmatrix} -1 & 0 \\\\ 0 & 2 \\end{pmatrix}'}</M>, why: 'The eigenvalue −1 along the x₁ axis makes the surface fall away in that direction: a saddle.' },
          ]}
        />
        <MCQ
          id="eig-hess"
          prompt="At a point where the gradient is zero, a loss has a Hessian with eigenvalues 4 and −0.5. What kind of point is it?"
          choices={[
            { t: 'A minimum', why: 'A minimum needs every direction to curve upward, i.e. all eigenvalues ≥ 0. The −0.5 direction curves down.' },
            { t: 'A saddle point', ok: true, why: 'Mixed signs make the quadratic form indefinite: uphill along one eigenvector, downhill along the other. Gradient descent can escape along the negative direction.' },
            { t: 'A maximum', why: 'A maximum needs all eigenvalues ≤ 0, but 4 curves upward.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Eigenvectors describe square matrices that map a space to itself, and the neat perpendicular picture needs symmetry. The singular value decomposition gives every matrix, even a
        rectangular one, the same treatment: rotate, stretch along perpendicular axes, rotate.
      </Callout>
    </>
  )
}
