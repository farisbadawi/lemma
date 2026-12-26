import { useEffect, useState, type CSSProperties, type SVGProps } from 'react'
import { det2, dist, matvec, type Mat, type Vec } from '../math/linalg'
import { blend, closestInSpan, coords, rank, spanKind } from '../math/span'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, type Scale } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'
import { GridTransform } from '../ui/viz'

/** Number for TeX: whole numbers without decimals, everything else to two places. */
const n = (v: number) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v) || 0) : fmt(v, 2))
const cv = (v: number[], c?: string) => `\\begin{bmatrix}${v.map((x) => (c ? `\\${c}{${n(x)}}` : n(x))).join(' \\\\ ')}\\end{bmatrix}`
const pt = (v: number[]) => `(${fmtPlain(v[0], 2)}, ${fmtPlain(v[1], 2)})`
const r1 = (a: number, b: number) => [+a.toFixed(1), +b.toFixed(1)]
const add = (a: Vec, b: Vec) => [a[0] + b[0], a[1] + b[1]]
const mul = (a: Vec, k: number) => [a[0] * k, a[1] * k]
const LBL: CSSProperties = { font: 'italic 600 13px var(--serif)', paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }
const FADE: CSSProperties = { transition: 'opacity 320ms ease-out' }

/** A label written on the diagram, so figures need no legend. */
const tag = (s: Scale, p: number[], t: string, c: string, dx = 8, dy = -8) => (
  <text x={s.x(p[0]) + dx} y={s.y(p[1]) + dy} style={{ ...LBL, fill: c }}>
    {t}
  </text>
)
/** A full-width line through `p` along `d`, clipped by the plot. */
const longLine = (s: Scale, p: Vec, d: Vec, props: SVGProps<SVGLineElement>) => {
  const a = add(p, mul(d, -40))
  const b = add(p, mul(d, 40))
  return <line x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} {...props} />
}
const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)

/** A 0 → 1 clock for morphs: play runs it forward once, dragging the slider stops it. */
function useMorph(initial: number, seconds = 1.3) {
  const [t, setT] = useState(initial)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setT((v) => Math.min(1, v + 1 / (60 * seconds))), playing, 60)
  useEffect(() => {
    if (playing && t >= 1) setPlaying(false)
  }, [playing, t])
  return { t, playing, setPlaying, drag: (v: number) => (setPlaying(false), setT(v)), play: () => (setT(0), setPlaying(true)), jump: (v: number) => (setPlaying(false), setT(v)) }
}

/* ---------- Figure 1: what two arrows can reach ---------- */
const SPANS: Record<string, { v1: Vec; v2: Vec }> = {
  Independent: { v1: [2, 1], v2: [-1, 2] },
  'Nearly parallel': { v1: [2, 1], v2: [1.6, 1.1] },
  Parallel: { v1: [2, 1], v2: [-1, -0.5] },
}

export function SpanFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('span-reach', { v1: [2, 1], v2: [-1, 2], c: [1, 0.5], target: [3, 4] })
  const { v1, v2, c, target } = st
  const kind = spanKind(v1, v2)
  const leg1 = mul(v1, c[0])
  const out = add(leg1, mul(v2, c[1]))
  const near = closestInSpan(v1, v2, target)
  const reachable = dist(near, target) < 1e-6
  const gap = dist(out, target)
  const hit = gap < 0.06
  const lineDir = Math.hypot(...v1) >= Math.hypot(...v2) ? v1 : v2
  const solve = () => {
    const exact = coords(v1, v2, target)
    if (exact) return set((s) => ({ ...s, c: exact.map((v) => +v.toFixed(3)) }))
    const d = Math.hypot(...v1) >= Math.hypot(...v2) ? 0 : 1
    const base = d === 0 ? v1 : v2
    const bb = base[0] ** 2 + base[1] ** 2
    const k = bb ? (near[0] * base[0] + near[1] * base[1]) / bb : 0
    set((s) => ({ ...s, c: d === 0 ? [+k.toFixed(3), 0] : [0, +k.toFixed(3)] }))
  }
  const preset = Object.keys(SPANS).find((k) => SPANS[k].v1.join() === v1.join() && SPANS[k].v2.join() === v2.join()) ?? ''
  const eq = `\\ca{c_1}\\ca{\\vv_1} + \\cb{c_2}\\cb{\\vv_2} = \\ca{${n(c[0])}}${cv(v1, 'ca')} + \\cb{${n(c[1])}}${cv(v2, 'cb')} = \\cd{${cv(out)}}`
  const status = hit ? (
    <span className="badge ok">
      <Icon name="check" size={12} /> Target reached
    </span>
  ) : reachable ? (
    <span className="badge">Reachable: keep adjusting, or press Solve</span>
  ) : (
    <span className="badge warn">Unreachable: the target is off the span</span>
  )
  return (
    <Figure
      no={no}
      title="Everything two arrows can reach: their span"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(eq, true) }} />
          <Slider label="c_1\ \text{(amount of } \vv_1)" value={c[0]} min={-9} max={9} step={0.05} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, c: [v, s.c[1]] }))} />
          <Slider label="c_2\ \text{(amount of } \vv_2)" value={c[1]} min={-9} max={9} step={0.05} color="var(--cb)" onChange={(v) => set((s) => ({ ...s, c: [s.c[0], v] }))} />
          <div>{status}</div>
          <Readout
            rows={[
              [<Key c="ce">{'\\text{target}'}</Key>, pt(target)],
              [<Key c="cd" name="Point reached">{'c_1\\vv_1 + c_2\\vv_2'}</Key>, pt(out)],
              ['Distance to target', fmtPlain(gap, 2)],
            ]}
          />
          <button className="btn" onClick={solve}>
            <Icon name="target" size={13} /> Solve for me
          </button>
          <div className="hint">
            {kind === 'plane'
              ? 'Any target can be hit. With nearly parallel arrows the coefficients needed become huge: the arrows barely disagree, so you need a lot of each to move sideways.'
              : kind === 'line'
                ? 'Both arrows lie on one line, so every combination does too. Solve finds the closest reachable point (dashed).'
                : 'Two zero arrows reach only the origin.'}
          </div>
        </>
      }
      foot={<Seg value={preset} label="Presets" options={Object.keys(SPANS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...SPANS[k] }))} />}
    >
      <Plot dom={[-6, 6, -6, 6]} equal maxH={480} label="Two vectors, their span, and a linear combination aiming at a target" xlabel="x₁" ylabel="x₂">
        {(s) => {
          const lattice: [Vec, Vec][] = []
          if (kind === 'plane') for (let k = -12; k <= 12; k++) lattice.push([mul(v1, k), v2], [mul(v2, k), v1])
          return (
            <>
              <rect x={s.pad.l} y={s.pad.t} width={s.w} height={s.h} fill="var(--cd)" opacity={kind === 'plane' ? 0.06 : 0} style={FADE} />
              <g opacity={0.22} style={FADE}>
                {lattice.map(([p, d], i) => (
                  <g key={i}>{longLine(s, p, d, { stroke: 'var(--cd)', strokeWidth: 1 })}</g>
                ))}
              </g>
              <g opacity={kind === 'line' ? 0.6 : 0} style={FADE}>
                {longLine(s, [0, 0], lineDir, { stroke: 'var(--cd)', strokeWidth: 5, strokeLinecap: 'round' })}
              </g>
              <text x={s.pad.l + 10} y={s.pad.t + 20} style={{ font: '500 12.5px var(--sans)', fill: 'var(--cd)' }}>
                {kind === 'plane' ? 'span = the whole plane' : kind === 'line' ? 'span = one line' : 'span = only the origin'}
              </text>
              {!reachable && (
                <line x1={s.x(target[0])} y1={s.y(target[1])} x2={s.x(near[0])} y2={s.y(near[1])} stroke="var(--ce)" strokeDasharray="4 4" strokeWidth={1.2} />
              )}
              <Arrow s={s} from={[0, 0]} to={leg1} color="var(--ca)" width={1.6} dash="5 3" />
              <Arrow s={s} from={leg1} to={out} color="var(--cb)" width={1.6} dash="5 3" />
              <Arrow s={s} from={[0, 0]} to={out} color="var(--cd)" width={2.2} />
              <Arrow s={s} from={[0, 0]} to={v1} color="var(--ca)" />
              <Arrow s={s} from={[0, 0]} to={v2} color="var(--cb)" />
              {tag(s, v1, 'v₁', 'var(--ca)', 10, 4)}
              {tag(s, v2, 'v₂', 'var(--cb)', 10, 4)}
              <circle cx={s.x(target[0])} cy={s.y(target[1])} r={hit ? 13 : 10} fill="none" stroke="var(--ce)" strokeWidth={1.4} style={{ transition: 'r 200ms' }} />
              <circle cx={s.x(out[0])} cy={s.y(out[1])} r={4} fill="var(--cd)" />
              <Handle s={s} x={target[0]} y={target[1]} shape="diamond" r={5} color="var(--ce)" label="Target point" onMove={(a, b) => set((q) => ({ ...q, target: r1(a, b) }))} />
              <Handle s={s} x={v1[0]} y={v1[1]} color="var(--ca)" label="Vector v1 tip" onMove={(a, b) => set((q) => ({ ...q, v1: r1(a, b) }))} />
              <Handle s={s} x={v2[0]} y={v2[1]} color="var(--cb)" label="Vector v2 tip" onMove={(a, b) => set((q) => ({ ...q, v2: r1(a, b) }))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: coordinates in a new basis ---------- */
const BASES: Record<string, { b1: Vec; b2: Vec }> = {
  'Turned 45°': { b1: [1, 1], b2: [-1, 1] },
  Skewed: { b1: [2, 0.5], b2: [0.5, 1.5] },
  Stretched: { b1: [2, 0], b2: [0, 0.5] },
  'Not a basis': { b1: [1, 1], b2: [2, 2] },
}

export function BasisFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('span-basis', { b1: [1, 1], b2: [-1, 1], p: [3, 1] })
  const m = useMorph(1)
  const { b1, b2, p } = st
  // The grid shown blends from the standard grid (t = 0) to the new basis (t = 1). The point p never moves.
  const g1 = add(mul([1, 0], 1 - m.t), mul(b1, m.t))
  const g2 = add(mul([0, 1], 1 - m.t), mul(b2, m.t))
  const cc = coords(g1, g2, p)
  const final = coords(b1, b2, p)
  const preset = Object.keys(BASES).find((k) => BASES[k].b1.join() === b1.join() && BASES[k].b2.join() === b2.join()) ?? ''
  const pick = (k: string) => (set((s) => ({ ...s, ...BASES[k] })), m.play())
  const eq = final
    ? `\\begin{aligned} \\ce{\\mathbf p} &= \\ca{c_1}\\ca{\\mathbf b_1} + \\cb{c_2}\\cb{\\mathbf b_2} \\\\ ${cv(p, 'ce')} &= \\ca{${n(final[0])}}${cv(b1, 'ca')} + \\cb{${n(final[1])}}${cv(b2, 'cb')} \\end{aligned}`
    : `\\ca{\\mathbf b_1}, \\cb{\\mathbf b_2} \\text{ lie on one line: no coordinates}`
  return (
    <Figure
      no={no}
      title="Same point, new ruler: coordinates in a different basis"
      actions={<ResetBtn onClick={() => (reset(), m.jump(1))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(eq, true) }} />
          <Readout
            rows={[
              ['In the standard grid', pt(p)],
              ['In the grid shown', cc ? pt(cc) : 'undefined'],
              ['In the new basis', final ? pt(final) : 'undefined'],
            ]}
          />
          <Slider label="\text{standard grid} \to \text{new basis}" value={m.t} min={0} max={1} step={0.01} color="var(--ink-2)" onChange={m.drag} />
          <div className="hint">
            {final
              ? 'The violet point never moves. Only the ruler changes, so the numbers that describe the point change. Coordinates are recipe amounts: how many of each basis arrow to use.'
              : 'Two arrows on one line are not a basis: they only reach that line, so most points cannot be written as a recipe of them at all.'}
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={m.play} disabled={m.playing}>
            <Icon name="play" size={13} /> Morph the grid
          </button>
          <Seg value={preset} label="Bases" options={Object.keys(BASES).map((k) => ({ v: k, l: k }))} onChange={pick} />
        </>
      }
    >
      <Plot dom={[-5, 5, -5, 5]} equal maxH={460} label="A point p and the grid of a basis b1, b2, with p's coordinates drawn tip to tail" xlabel="x₁" ylabel="x₂">
        {(s) => {
          const lattice: [Vec, Vec][] = []
          if (cc) for (let k = -14; k <= 14; k++) lattice.push([mul(g1, k), g2], [mul(g2, k), g1])
          const leg = cc ? mul(g1, cc[0]) : [0, 0]
          return (
            <>
              <g aria-hidden="true">
                {lattice.map(([q, d], i) => (
                  <g key={i}>{longLine(s, q, d, { stroke: i % 2 ? 'var(--ca)' : 'var(--cb)', strokeOpacity: 0.2, strokeWidth: 1 })}</g>
                ))}
              </g>
              {cc && (
                <>
                  <Arrow s={s} from={[0, 0]} to={leg} color="var(--ca)" width={1.6} dash="5 3" />
                  <Arrow s={s} from={leg} to={p} color="var(--cb)" width={1.6} dash="5 3" />
                  {tag(s, mul(leg, 0.5), `${fmtPlain(cc[0], 1)} b₁`, 'var(--ca)', 4, 16)}
                  {tag(s, add(leg, mul(add(p, mul(leg, -1)), 0.5)), `${fmtPlain(cc[1], 1)} b₂`, 'var(--cb)', 8, -4)}
                </>
              )}
              <Arrow s={s} from={[0, 0]} to={g1} color="var(--ca)" />
              <Arrow s={s} from={[0, 0]} to={g2} color="var(--cb)" />
              {tag(s, g1, 'b₁', 'var(--ca)', 8, 14)}
              {tag(s, g2, 'b₂', 'var(--cb)', -22, -6)}
              {tag(s, p, 'p', 'var(--ce)', 10, -10)}
              <Handle s={s} x={p[0]} y={p[1]} color="var(--ce)" label="Point p" onMove={(a, b) => set((q) => ({ ...q, p: r1(a, b) }))} />
              <Handle s={s} x={g1[0]} y={g1[1]} shape="square" r={6} color="var(--ca)" label="Basis vector b1" onMove={(a, b) => (m.jump(1), set((q) => ({ ...q, b1: r1(a, b) })))} />
              <Handle s={s} x={g2[0]} y={g2[1]} shape="square" r={6} color="var(--cb)" label="Basis vector b2" onMove={(a, b) => (m.jump(1), set((q) => ({ ...q, b2: r1(a, b) })))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 3: collapsing the plane, rank and null space ---------- */
const A0: Mat = [[2, -1], [1, 1]]
const TARGETS: Record<string, Mat> = { line: [[2, 1], [1, 0.5]], point: [[0, 0], [0, 0]] }
const ND: Vec = [-1 / Math.sqrt(5), 2 / Math.sqrt(5)] // null direction of the rank-1 target, (−1, 2) normalised
const DOTS = [-2, -1, 1, 2].map((k) => mul(ND, k))

export function NullFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('span-null', { target: 'line', x: [1, 0.5] })
  const m = useMorph(1, 1.8)
  const A = blend(A0, TARGETS[st.target] ?? TARGETS.line, m.t)
  const rk = rank(A)
  const d = det2(A)
  const x = st.x
  const Ax = matvec(A, x)
  const live =
    rk === 2
      ? `A = \\begin{bmatrix} \\ca{${n(A[0][0])}} & \\cb{${n(A[0][1])}} \\\\ \\ca{${n(A[1][0])}} & \\cb{${n(A[1][1])}} \\end{bmatrix}, \\quad \\det A = ${n(d)} \\neq 0`
      : rk === 1
        ? `A\\ce{\\mathbf n} = \\begin{bmatrix} \\ca{2} & \\cb{1} \\\\ \\ca{1} & \\cb{0.5} \\end{bmatrix}\\ce{\\begin{bmatrix} -1 \\\\ 2 \\end{bmatrix}} = \\begin{bmatrix} 0 \\\\ 0 \\end{bmatrix}`
        : `A = \\begin{bmatrix} 0 & 0 \\\\ 0 & 0 \\end{bmatrix}: \\ A\\vx = \\mathbf 0 \\text{ for every } \\vx`
  const hint =
    rk === 2
      ? 'Still invertible: different inputs land on different outputs. Watch the violet images shrink as you collapse further.'
      : rk === 1
        ? 'Flattened. Every output lies on one line (rank 1), and the whole violet line of inputs is erased to 0 (nullity 1). Drag x along its dashed line: Ax does not move.'
        : 'Everything lands on 0: rank 0, and the null space is the whole plane (nullity 2).'
  const nullOn = rk < 2 ? 1 : 0.22
  return (
    <Figure
      no={no}
      title="Collapsing the plane: rank and null space"
      actions={<ResetBtn onClick={() => (reset(), m.jump(1))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Slider label="\text{collapse } t" value={m.t} min={0} max={1} step={0.01} color="var(--ink-2)" onChange={m.drag} />
          <Readout
            rows={[
              [<>Determinant <M>{'\\det A'}</M></>, fmtPlain(d, 3)],
              [<Key c="cd">{'\\text{rank (output dimension)}'}</Key>, String(rk)],
              [<Key c="ce">{'\\text{nullity (erased dimension)}'}</Key>, String(2 - rk)],
              [<M>{'\\text{rank} + \\text{nullity}'}</M>, '2'],
            ]}
          />
          <div className="hint">{hint}</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={m.playing} onPlay={(v) => (v && m.t >= 1 ? m.play() : m.setPlaying(v))} onReset={() => m.jump(0)} counter={`t = ${m.t.toFixed(2)}`} />
          <Seg
            value={st.target}
            label="Collapse onto"
            options={[
              { v: 'line', l: 'Collapse to a line' },
              { v: 'point', l: 'Collapse to a point' },
            ]}
            onChange={(target) => (set((s) => ({ ...s, target })), m.play())}
          />
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 12 }}>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Input plane
          </div>
          <Plot dom={[-3, 3, -3, 3]} equal maxH={340} label="Input plane with the null-space line and a draggable input x" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                <rect x={s.pad.l} y={s.pad.t} width={s.w} height={s.h} fill="var(--ce)" opacity={rk === 0 ? 0.1 : 0} style={FADE} />
                <g opacity={nullOn} style={FADE}>
                  {longLine(s, [0, 0], ND, { stroke: 'var(--ce)', strokeWidth: rk < 2 ? 2 : 1.2, strokeDasharray: rk < 2 ? undefined : '4 4' })}
                  {longLine(s, x, ND, { stroke: 'var(--ce)', strokeWidth: 1, strokeDasharray: '3 4' })}
                </g>
                {DOTS.map((q, i) => (
                  <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={4} fill="var(--ce)" />
                ))}
                {rk === 1 && tag(s, mul(ND, 2.4), 'null space', 'var(--ce)', 10, 0)}
                <Arrow s={s} from={[0, 0]} to={x} color="var(--ink-2)" width={1.8} />
                {tag(s, x, 'x', 'var(--ink)', 10, -10)}
                <Handle s={s} x={x[0]} y={x[1]} color="var(--ink)" label="Input x" onMove={(a, b) => set((q) => ({ ...q, x: r1(a, b) }))} />
              </>
            )}
          </Plot>
        </div>
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Output plane, after A
          </div>
          <GridTransform
            A={A}
            extent={4}
            maxH={340}
            label="The plane after A; the violet inputs' images shrink to the origin as A collapses"
            vectors={[...DOTS.map((q) => ({ v: matvec(A, q), color: 'var(--ce)' })), { v: Ax, color: 'var(--cd)', label: 'Ax' }]}
          />
        </div>
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SpanFigure />
    <BasisFigure />
    <NullFigure />
  </>
)

export default function Span() {
  return (
    <>
      <Question>A layer squeezes 512 numbers down to 64. Which outputs can it still produce, and which differences between inputs does it throw away for good?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          In the matrices lesson, <M>{'A\\vx'}</M> was a recipe: some amount of one arrow plus some amount of another. Flip the question around. Given two arrows, which points can{' '}
          <em>any</em> recipe reach? That set of reachable points is called their <strong>span</strong>.
        </p>
        <p>
          If the two arrows do not lie on one line, you can reach every point of the plane: one arrow moves you along, the other moves you sideways. If they point along the same
          line, every recipe stays on that line, however much of each you use. The second arrow added nothing new.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Make <span className="c-b">v₂</span> point along the same line as <span className="c-a">v₁</span> (or pick the Parallel preset). Which points can{' '}
            <M>{'c_1\\vv_1 + c_2\\vv_2'}</M> reach now?
          </>
        }
        answer={1}
        why="Both arrows now point along one line. However much of each you take, you only ever move along that line."
        options={['Still every point in the plane', 'Only points on one line', 'Only the two arrow tips']}
        reveal="Try to hit the violet target with the sliders, then press Solve for me. With parallel arrows the green span shrinks to a line and the best you can do is the closest point on it."
      />
      <SpanFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          A <strong>linear combination</strong> of vectors <M>{'\\vv_1, \\dots, \\vv_k'}</M> is any sum <M>{'c_1\\vv_1 + c_2\\vv_2 + \\dots + c_k\\vv_k'}</M>, where the coefficients{' '}
          <M>{'c_i'}</M> are ordinary numbers. The <strong>span</strong> is the set of all of them:
        </p>
        <MB>{'\\operatorname{span}\\{\\ca{\\vv_1}, \\cb{\\vv_2}\\} = \\{\\, \\ca{c_1}\\ca{\\vv_1} + \\cb{c_2}\\cb{\\vv_2} \\;:\\; c_1, c_2 \\in \\R \\,\\}'}</MB>
        <p>
          Read it as: “every point you can write as <M>{'c_1'}</M> of the first arrow plus <M>{'c_2'}</M> of the second, for any real numbers <M>{'c_1, c_2'}</M>”. The colon means “such
          that”.
        </p>
        <p>
          Vectors are <strong>linearly independent</strong> when none of them is a combination of the others, so each one adds a new direction. Two vectors in the plane are
          independent exactly when they are not on one line. An independent set that spans the whole space is a <strong>basis</strong>, and the number of vectors in any basis is the
          space's <strong>dimension</strong>: 2 for the plane.
        </p>
        <p>
          Once you pick a basis <M>{'\\ca{\\mathbf b_1}, \\cb{\\mathbf b_2}'}</M>, every point <M>{'\\ce{\\mathbf p}'}</M> has exactly one recipe <M>{'\\ce{\\mathbf p} = \\ca{c_1}\\ca{\\mathbf b_1} + \\cb{c_2}\\cb{\\mathbf b_2}'}</M>. The pair{' '}
          <M>{'(c_1, c_2)'}</M> is the point's set of <strong>coordinates in that basis</strong>. The usual coordinates are just the recipe in the standard basis{' '}
          <M>{'\\mathbf e_1, \\mathbf e_2'}</M>. Morph the grid in Figure 2 and watch the numbers change while the point stays put.
        </p>
        <BasisFigure no="2" />
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Find the coordinates of <M>{'\\mathbf p = (3, 1)'}</M> in the basis <M>{'\\mathbf b_1 = (1, 1)'}</M>, <M>{'\\mathbf b_2 = (-1, 1)'}</M>, the default of Figure 2.
          </p>
          <Steps
            rows={[
              ['c_1(1, 1) + c_2(-1, 1) = (3, 1)', 'The recipe we are looking for.'],
              ['c_1 - c_2 = 3, \\quad c_1 + c_2 = 1', 'Match the first entries, then the second entries.'],
              ['2c_1 = 4 \\;\\Rightarrow\\; c_1 = 2', 'Add the two equations: c₂ cancels.'],
              ['c_2 = 1 - c_1 = -1', 'Put c₁ back into the second equation.'],
              ['2(1, 1) - 1(-1, 1) = (2 + 1,\\; 2 - 1) = (3, 1)\\;\\checkmark', 'Check by cooking the recipe.'],
            ]}
          />
          <p style={{ margin: 0 }}>Reset Figure 2: the readout says (2, −1), and the tip-to-tail path is 2 steps of b₁ then one step backwards along b₂.</p>
        </Worked>
      </Section>

      <Section id="rank" no="§4" title="Rank and null space">
        <p>
          Now apply this to a matrix. From the matrices lesson, <M>{'A\\vx = x_1\\ca{\\mathbf a_1} + x_2\\cb{\\mathbf a_2}'}</M>: every output is a combination of the columns. So the set of all
          outputs, the <strong>column space</strong>, is the span of the columns. Its dimension is the <strong>rank</strong> of <M>A</M>: how many genuinely different directions the
          outputs can go in.
        </p>
        <p>
          The flip side is the <strong>null space</strong>: every input that <M>A</M> sends to zero. It always contains <M>{'\\mathbf 0'}</M>. If it contains anything else, information
          is being destroyed. The two are tied together by the <strong>rank-nullity theorem</strong>, where <M>n</M> is the number of columns (the input dimension):
        </p>
        <MB>{'\\cd{\\operatorname{rank}(A)} + \\ce{\\operatorname{nullity}(A)} = n'}</MB>
        <p>
          In words: every input dimension either survives as an output direction or gets erased. Figure 3 slides the second column of a matrix until it lies on the first. Press Play and
          watch the violet inputs.
        </p>
        <NullFigure no="3" />
        <p>Here is why the collapsed matrix behaves this way, with the numbers from the figure:</p>
        <Steps
          rows={[
            ['A = \\begin{bmatrix} \\ca{2} & \\cb{1} \\\\ \\ca{1} & \\cb{0.5} \\end{bmatrix}, \\quad \\cb{\\mathbf a_2} = 0.5\\,\\ca{\\mathbf a_1}', 'The second column is half the first: they lie on one line.'],
            ['A\\vx = x_1\\ca{\\mathbf a_1} + x_2 (0.5\\,\\ca{\\mathbf a_1}) = (x_1 + 0.5x_2)\\,\\ca{\\mathbf a_1}', 'Column view, then factor out a₁.'],
            ['\\Rightarrow\\; \\text{every output is a multiple of } \\ca{\\mathbf a_1} \\text{: rank } 1', 'All outputs lie on the line through (2, 1).'],
            ['A\\vx = \\mathbf 0 \\iff x_1 + 0.5x_2 = 0 \\iff \\vx = s\\,\\ce{(-1, 2)}', 'The multiple is zero exactly on this line of inputs: nullity 1, and 1 + 1 = 2.'],
            ['A(\\vx + s\\,\\ce{\\mathbf n}) = A\\vx + s\\,A\\ce{\\mathbf n} = A\\vx', 'Linearity. Inputs that differ by a null vector give identical outputs.'],
          ]}
        />
        <p>
          The last row is the practical point. Once two different inputs produce the same output, no function can tell them apart afterwards. That is why a matrix with a nontrivial null
          space has no inverse, which the lesson on linear systems explains.
        </p>
        <Deeper title="Rank of bigger matrices, and low-rank factorisations">
          <p>
            An <M>{'m\\times n'}</M> matrix has <M>n</M> columns living in <M>{'\\R^m'}</M>, so its rank is at most <M>{'\\min(m, n)'}</M>. A 64×512 weight matrix has rank at most 64,
            so by rank-nullity its null space has dimension at least <M>{'512 - 64 = 448'}</M>: a 448-dimensional family of input changes it cannot see.
          </p>
          <p style={{ margin: 0 }}>
            Conversely, a product <M>{'W = UV'}</M> with <M>U</M> of shape <M>{'m\\times r'}</M> and <M>V</M> of shape <M>{'r\\times n'}</M> has rank at most <M>r</M>, because every
            output of <M>W</M> is an output of <M>U</M>, a combination of only <M>r</M> columns. It needs <M>{'r(m + n)'}</M> numbers instead of <M>{'mn'}</M>: for{' '}
            <M>{'m = n = 4096'}</M> and <M>{'r = 8'}</M>, that is about 65 thousand instead of 16.8 million.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Bottlenecks forget on purpose.</strong> A linear layer that maps 512 numbers to 64, such as one in the narrow middle of a network, has a null space of dimension at least 448. Training decides which
            input differences fall into it, ideally the ones that do not matter for the task.
          </p>
          <p>
            <strong>Duplicate features break regression.</strong> If one column of the data matrix is the sum of two others, the data matrix has a nonzero null vector. Adding it to any
            weight vector changes nothing, so infinitely many weight vectors fit equally well. Ridge (L2) regularization picks exactly one.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Low-rank fine-tuning.</strong> LoRA adapts a large model by learning an update <M>{'\\Delta W = UV'}</M> of small rank <M>r</M>, using the factorisation above to
            train a tiny fraction of the parameters.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>“Two vectors always span the plane.”</strong> Only if they are independent. Parallel vectors (or a zero vector) span a line or less, as Figure 1 shows.
            </>,
            <>
              <strong>“A basis is unique.”</strong> Any two non-parallel arrows form a basis of the plane. Coordinates depend on which basis you choose; the point does not.
            </>,
            <>
              <strong>“The null space is empty.”</strong> It always contains the zero vector. The real question is whether it contains anything else.
            </>,
            <>
              <strong>Counting nonzero entries as rank.</strong> <M>{'\\begin{bmatrix} 1 & 2 \\\\ 2 & 4 \\end{bmatrix}'}</M> has four nonzero entries but rank 1: its second column is
              twice its first.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="coord"
          prompt={
            <>
              In the basis <M>{'\\mathbf b_1 = (1, 1)'}</M>, <M>{'\\mathbf b_2 = (1, -1)'}</M>, the point <M>{'(5, 1)'}</M> has coordinates <M>{'(c_1, c_2)'}</M>. What is <M>{'c_2'}</M>?
            </>
          }
          answer={2}
          tol={0}
          hint="Write c₁(1, 1) + c₂(1, −1) = (5, 1). That gives c₁ + c₂ = 5 and c₁ − c₂ = 1. Subtract the equations."
          solution={
            <>
              Subtracting gives <M>{'2c_2 = 4'}</M>, so <M>{'c_2 = 2'}</M> and <M>{'c_1 = 3'}</M>. Check: <M>{'3(1, 1) + 2(1, -1) = (5, 1)'}</M>.
            </>
          }
        />
        <NumQ
          id="nullity"
          prompt="A 3×5 matrix has rank 3. What is the dimension of its null space?"
          answer={2}
          tol={0}
          hint="Rank-nullity uses n, the number of columns (the input dimension)."
          solution={<M>{'\\text{nullity} = n - \\text{rank} = 5 - 3 = 2'}</M>}
        />
        <MCQ
          id="basis"
          prompt="Which pair is a basis of the plane?"
          choices={[
            { t: '(1, 2) and (2, 4)', why: '(2, 4) is twice (1, 2): both lie on one line, so they only span that line.' },
            { t: '(1, 2) and (−2, 1)', ok: true, why: 'Neither is a multiple of the other (they are even perpendicular), so together they reach every point.' },
            { t: '(3, 3) and (−1, −1)', why: '(3, 3) = −3·(−1, −1). Same line again.' },
            { t: '(1, 0) and (0, 0)', why: 'The zero vector adds no direction; the span is just the horizontal axis.' },
          ]}
        />
        <MCQ
          id="many"
          prompt={
            <>
              <M>A</M> has a nonzero null vector <M>{'\\mathbf n'}</M>, and <M>{'A\\vx = \\mathbf b'}</M> has a solution <M>{'\\vx^*'}</M>. How many solutions are there?
            </>
          }
          choices={[
            { t: 'Exactly one', why: 'x* + n is a second one: A(x* + n) = Ax* + An = b + 0 = b.' },
            { t: 'Infinitely many: every x* + s·n', ok: true, why: 'A(x* + sn) = b for every number s, because An = 0. A nontrivial null space means solutions are never unique.' },
            { t: 'None, because A cannot be inverted', why: 'Not being invertible does not stop b being reachable; we were told x* exists.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Rank and null space decide whether <M>{'A\\vx = \\mathbf b'}</M> has no solution, one, or infinitely many. The lesson on linear systems solves them by elimination, introduces the inverse matrix, and
        shows the determinant as the area that tells the cases apart.
      </Callout>
    </>
  )
}
