import { useId, useMemo } from 'react'
import { CHAINS, PATHS, SURF, jacNum, layer, nearestT, nudge, pathRate } from '../math/chain'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { contours, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf, type Dom } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { MatrixView } from '../ui/viz'
import { useGlide } from '../ui/motion'

const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick} aria-label="Reset">
    <Icon name="reset" size={13} /> Reset
  </button>
)

/* ---------- Figure 1: three linked stages ---------- */
const plain = (t: string) => t.replace(/\\/g, '').replace('sigma', 'σ').replace('^2', '²')
type PanelProps = { title: string; f: (x: number) => number; xd: [number, number]; yd: [number, number]; x: number; dx: number; slope: number; xc: string; yc: string; xl: string; yl: string; dxl: string; dyl: string; ratio: string }

function Panel(p: PanelProps) {
  const clip = 'cp' + useId().replace(/:/g, '')
  const [W, H, L, R, T, B] = [280, 236, 30, 12, 32, 30]
  const sx = (v: number) => L + ((v - p.xd[0]) / (p.xd[1] - p.xd[0])) * (W - L - R)
  const sy = (v: number) => H - B - ((v - p.yd[0]) / (p.yd[1] - p.yd[0])) * (H - T - B)
  const curve = Array.from({ length: 161 }, (_, i) => {
    const x = p.xd[0] + ((p.xd[1] - p.xd[0]) * i) / 160
    return `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(p.f(x)).toFixed(1)}`
  }).join('')
  const y0 = p.f(p.x)
  const y1 = p.f(p.x + p.dx)
  const w = (p.xd[1] - p.xd[0]) * 0.2
  const lab = { font: 'italic 600 13px var(--serif)' }
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${p.title}. ${p.ratio}`} style={{ display: 'block', background: 'var(--sheet)', border: '1px solid var(--rule-2)', borderRadius: 8 }}>
      <defs>
        <clipPath id={clip}>
          <rect x={L} y={T} width={W - L - R} height={H - T - B} />
        </clipPath>
      </defs>
      <text x={L} y={20} style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
        {p.title}
      </text>
      <text x={W - R} y={20} textAnchor="end" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ink)' }}>
        {p.ratio}
      </text>
      <rect x={L} y={T} width={W - L - R} height={H - T - B} fill="none" stroke="var(--rule)" />
      <g clipPath={`url(#${clip})`}>
        {p.yd[0] < 0 && p.yd[1] > 0 && <line x1={L} x2={W - R} y1={sy(0)} y2={sy(0)} stroke="var(--rule)" />}
        {p.xd[0] < 0 && p.xd[1] > 0 && <line y1={T} y2={H - B} x1={sx(0)} x2={sx(0)} stroke="var(--rule)" />}
        <path d={curve} fill="none" stroke="var(--ink)" strokeWidth={2} />
        <line x1={sx(p.x - w)} y1={sy(y0 - p.slope * w)} x2={sx(p.x + w)} y2={sy(y0 + p.slope * w)} stroke="var(--cc)" strokeWidth={1.8} />
        {[
          [p.x, y0],
          [p.x + p.dx, y1],
        ].map(([a, b], i) => (
          <g key={i} stroke="var(--ink-4)" strokeDasharray="3 3">
            <line x1={sx(a)} y1={sy(b)} x2={sx(a)} y2={H - B} />
            <line x1={sx(a)} y1={sy(b)} x2={L} y2={sy(b)} />
          </g>
        ))}
        <circle cx={sx(p.x + p.dx)} cy={sy(y1)} r={4} fill="var(--sheet)" stroke="var(--ink)" strokeWidth={1.5} />
        <circle cx={sx(p.x)} cy={sy(y0)} r={4.5} fill="var(--ink)" />
      </g>
      <line x1={sx(p.x)} x2={sx(p.x + p.dx)} y1={H - B} y2={H - B} stroke={p.xc} strokeWidth={6} />
      <line x1={L} x2={L} y1={sy(y0)} y2={sy(y1)} stroke={p.yc} strokeWidth={6} />
      <text x={(sx(p.x) + sx(p.x + p.dx)) / 2} y={H - B + 17} textAnchor="middle" style={{ ...lab, fill: p.xc }}>
        {p.dxl}
      </text>
      <text x={L - 5} y={(sy(y0) + sy(y1)) / 2 + 4} textAnchor="end" style={{ ...lab, fill: p.yc }}>
        {p.dyl}
      </text>
      <text x={W - R - 4} y={H - B - 6} textAnchor="end" style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }}>
        {p.xl}
      </text>
      <text x={L + 6} y={T + 14} style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }}>
        {p.yl}
      </text>
    </svg>
  )
}

/** The three nudges drawn on one common scale, so the stage multipliers read as length ratios. */
function NudgeStrip({ dx, du, dy, rU, rY }: { dx: number; du: number; dy: number; rU: number; rY: number }) {
  const m = Math.max(Math.abs(dx), Math.abs(du), Math.abs(dy), 1e-12)
  const rows: [string, number, string, string][] = [
    ['Δx', dx, 'var(--ca)', 'you choose'],
    ['Δu', du, 'var(--cb)', `× ${isNaN(rU) ? '?' : fmt(rU, 2)}`],
    ['Δy', dy, 'var(--cd)', `× ${isNaN(rY) ? '?' : fmt(rY, 2)}`],
  ]
  const X0 = 118
  const BW = 400
  return (
    <svg viewBox="0 0 600 96" width="100%" role="img" aria-label={`Nudge sizes on one scale: Δx ${fmt(dx, 3)}, Δu ${fmt(du, 3)}, Δy ${fmt(dy, 3)}`} style={{ display: 'block', marginTop: 10 }}>
      {rows.map(([l, v, c, mult], i) => {
        const y = 8 + i * 30
        const w = Math.max(1.5, (Math.abs(v) / m) * BW)
        return (
          <g key={l}>
            <text x={0} y={y + 14} style={{ font: 'italic 600 14px var(--serif)', fill: c }}>
              {l}
            </text>
            <text x={X0 - 10} y={y + 14} textAnchor="end" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {mult}
            </text>
            <rect x={X0} y={y + 3} width={BW} height={14} rx={3} fill="var(--paper-2)" />
            <rect x={X0} y={y + 3} width={w} height={14} rx={3} fill={c} fillOpacity={0.85} style={{ transition: 'width 160ms ease-out' }} />
            <text x={X0 + Math.min(BW, w) + 8} y={y + 14} style={{ font: '500 11.5px var(--mono)', fill: 'var(--ink-2)' }}>
              {fmt(v, 4)}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export function ChainFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('chain1', { c: 'sinsq', x: 1.2, dx: 0.3 })
  const C = CHAINS.find((c) => c.id === st.c) ?? CHAINS[0]
  const [gx, gdx] = useGlide([st.x, st.dx], 0.25)
  const n = nudge(C, gx, gdx)
  const ratio = (v: number) => (isNaN(v) ? 'undefined' : fmt(v, 3))
  const hint =
    Math.abs(n.gp) < 0.08
      ? 'Stage 1 is flat here (g′ ≈ 0), so nudges die before they reach stage 2. The whole chain has slope about 0, whatever f does.'
      : Math.abs(n.fp) < 0.08
        ? 'Stage 2 is flat here (f′ ≈ 0): stage 1 passes the nudge on, but f swallows it. One flat stage is enough to kill the product.'
        : 'Shrink Δx. Each ratio settles onto the slope of its gold tangent, and their product settles onto the slope in panel 3.'
  return (
    <Figure
      no={no}
      title="A nudge travelling through two stages"
      actions={<ResetBtn onClick={reset} />}
      foot={
        <>
          <Seg value={st.c} label="Composition" options={CHAINS.map((c) => ({ v: c.id, l: c.label }))} onChange={(c) => set((s) => ({ ...s, c, x: CHAINS.find((k) => k.id === c)!.x0 }))} />
          <div style={{ width: 200 }}>
            <Slider label="x\ \text{(input)}" value={st.x} min={C.xdom[0] + 0.1} max={C.xdom[1] - 1} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, x }))} />
          </div>
          <div style={{ width: 200 }}>
            <Slider label="\Delta x\ \text{(size of the nudge)}" value={st.dx} min={0.01} max={1} log color="var(--ca)" onChange={(dx) => set((s) => ({ ...s, dx: +dx.toFixed(3) }))} />
          </div>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 10 }}>
        <Panel title={`1 · u = ${plain(C.g.tex)}`} f={C.g.f} xd={C.xdom} yd={C.udom} x={gx} dx={gdx} slope={n.gp} xc="var(--ca)" yc="var(--cb)" xl="x" yl="u" dxl="Δx" dyl="Δu" ratio={`Δu/Δx = ${ratio(n.rU)}`} />
        <Panel title={`2 · y = ${plain(C.f.tex)}`} f={C.f.f} xd={C.udom} yd={C.ydom} x={n.u} dx={n.du} slope={n.fp} xc="var(--cb)" yc="var(--cd)" xl="u" yl="y" dxl="Δu" dyl="Δy" ratio={`Δy/Δu = ${ratio(n.rY)}`} />
        <Panel title="3 · y = f(g(x))" f={(x) => C.f.f(C.g.f(x))} xd={C.xdom} yd={C.ydom} x={gx} dx={gdx} slope={n.exact} xc="var(--ca)" yc="var(--cd)" xl="x" yl="y" dxl="Δx" dyl="Δy" ratio={`Δy/Δx = ${ratio(n.rT)}`} />
      </div>
      <NudgeStrip dx={gdx} du={n.du} dy={n.dy} rU={n.rU} rY={n.rY} />
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 12, marginTop: 12, alignItems: 'start' }}>
        <div className="live">
          <div
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\frac{\\cd{\\Delta y}}{\\ca{\\Delta x}} = \\frac{\\cd{\\Delta y}}{\\cb{\\Delta u}}\\cdot\\frac{\\cb{\\Delta u}}{\\ca{\\Delta x}} = ${isNaN(n.rY) ? '\\text{undefined } (\\cb{\\Delta u}=0)' : `(${fmt(n.rY, 3)})(${fmt(n.rU, 3)}) = ${fmt(n.rT, 3)}`}`,
                true,
              ),
            }}
          />
          <div className="hint" style={{ margin: '6px 0' }}>
            As Δx shrinks, each ratio becomes a slope:
          </div>
          <div dangerouslySetInnerHTML={{ __html: tex(`\\cc{f'(u)}\\,\\cc{g'(x)} = (${fmt(n.fp, 3)})(${fmt(n.gp, 3)}) = ${fmt(n.exact, 3)}`, true) }} />
        </div>
        <div>
          <Readout
            rows={[
              [<Key c="ca" name="Input">x</Key>, fmt(st.x, 2)],
              [<Key c="cb" name="Middle value">{'u = g(x)'}</Key>, fmt(n.u, 3)],
              [<Key c="cd" name="Output">{'y = f(u)'}</Key>, fmt(n.y, 3)],
              ['Ratio minus true slope', fmt(n.rT - n.exact, 4)],
            ]}
          />
          <div className="hint" style={{ marginTop: 8 }}>
            {hint}
          </div>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: a walk across a contour map ---------- */
const DOM2: Dom = [-2.6, 2.6, -2, 2]
const LEVELS = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6.5, 8, 10, 12, 14]

export function PathFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('chain2', { path: 'line', t: 1 })
  const P = PATHS.find((p) => p.id === st.path) ?? PATHS[0]
  const r = pathRate(P, st.t)
  const iso = useMemo(() => contours((x, y) => SURF.f([x, y]), DOM2, LEVELS), [])
  const track = useMemo(() => Array.from({ length: 301 }, (_, i) => P.t[0] + ((P.t[1] - P.t[0]) * i) / 300).map((t) => ({ t, p: P.p(t) })), [P])
  const fmax = Math.max(...track.map((k) => SURF.f(k.p)))
  const gn = Math.hypot(r.g[0], r.g[1])
  const sc = Math.min(0.3, 1.4 / Math.max(gn, 1e-9))
  const along = Math.abs(r.rate) < 0.06 * Math.max(1e-9, gn * Math.hypot(r.v[0], r.v[1]))
  const w = (P.t[1] - P.t[0]) * 0.12
  return (
    <Figure
      no={no}
      title="The chain rule along a path"
      actions={
        <>
          <Seg value={st.path} label="Path" options={PATHS.map((p) => ({ v: p.id, l: p.label }))} onChange={(path) => set({ path, t: PATHS.find((p) => p.id === path)!.t0 })} />
          <ResetBtn onClick={reset} />
        </>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f = ${SURF.tex},\\quad x(t) = ${P.tex[0]},\\; y(t) = ${P.tex[1]}`, true) }} />
          <Slider label="t\ \text{(along the path)}" value={st.t} min={P.t[0]} max={P.t[1]} color="var(--ca)" onChange={(t) => set((s) => ({ ...s, t }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}\\frac{df}{dt} &= \\cc{\\nabla f}\\cdot\\ce{\\mathbf v} \\\\ &= (\\cc{${fmt(r.g[0])}})(\\ce{${fmt(r.v[0])}}) + (\\cc{${fmt(r.g[1])}})(\\ce{${fmt(r.v[1])}}) \\\\ &= \\mathbf{${fmt(r.rate)}}\\end{aligned}`, true),
            }}
          />
          <Readout
            rows={[
              [<Key c="ca" name="Position">{'(x, y)'}</Key>, `(${fmt(r.p[0])}, ${fmt(r.p[1])})`],
              [<Key c="cc" name="Gradient there">{'\\nabla f = (2x, 4y)'}</Key>, `(${fmt(r.g[0])}, ${fmt(r.g[1])})`],
              [<Key c="ce" name="Velocity">{`\\mathbf v = (${P.vtex[0]}, ${P.vtex[1]})`}</Key>, `(${fmt(r.v[0])}, ${fmt(r.v[1])})`],
              [<Key c="cd" name="Height on the path">{'f(t)'}</Key>, fmt(r.f, 3)],
            ]}
          />
          <div className="hint">
            {along
              ? 'The violet velocity is perpendicular to the gold gradient: the walk is running along a contour, so f is momentarily not changing. The green curve below is flat here.'
              : 'Drag the point along the path. Each product is one route from t to f: x moving times how much f cares about x, plus the same for y. Arrows are scaled to fit.'}
          </div>
        </>
      }
    >
      <Plot dom={DOM2} equal maxH={400} label="Contour map of f with a path, the gradient and the velocity" xlabel="x" ylabel="y" heat={{ key: 'chain-bowl', f: (x, y) => Math.sqrt(SURF.f([x, y]) / 14.8), colors: ['--paper', '--cc'], alpha: 0.45 }}>
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.45} strokeWidth={1} />
            ))}
            <path d={pathOf(s, track.map((k) => k.p))} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} strokeDasharray="5 4" />
            <Arrow s={s} from={r.p} to={[r.p[0] + r.g[0] * sc, r.p[1] + r.g[1] * sc]} color="var(--cc)" width={3} />
            <Arrow s={s} from={r.p} to={[r.p[0] + r.v[0] * 0.55, r.p[1] + r.v[1] * 0.55]} color="var(--ce)" width={2.4} />
            <Handle s={s} x={r.p[0]} y={r.p[1]} color="var(--ca)" label="Point on the path" onMove={(x, y) => set((q) => ({ ...q, t: +nearestT(P, x, y).toFixed(3) }))} />
          </>
        )}
      </Plot>
      <div style={{ marginTop: 8 }}>
        <Plot dom={[P.t[0], P.t[1], -0.6, fmax * 1.1 + 0.5]} aspect={3} maxH={180} label="f along the path as a function of t" xlabel="t (along the path)" ylabel="f(x(t), y(t))">
          {(s) => (
            <>
              <path d={pathOf(s, track.map((k) => [k.t, SURF.f(k.p)]))} fill="none" stroke="var(--cd)" strokeWidth={2} />
              <path d={pathOf(s, [[st.t - w, r.f - r.rate * w], [st.t + w, r.f + r.rate * w]])} stroke="var(--cc)" strokeWidth={1.8} />
              <circle cx={s.x(st.t)} cy={s.y(r.f)} r={5} fill="var(--ca)" />
            </>
          )}
        </Plot>
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: Jacobians multiply ---------- */
export function LayerFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('chain3', { x: [0.6, -0.4] })
  const L = layer(st.x)
  const N = jacNum((v) => layer(v).y, st.x)
  const err = Math.max(...L.J.flat().map((v, i) => Math.abs(v - N.flat()[i])))
  const vec = (v: number[]) => `\\begin{pmatrix}${v.map((a) => fmt(a)).join('\\\\')}\\end{pmatrix}`
  const op = { font: '500 20px var(--serif)', color: 'var(--ink-3)', alignSelf: 'center', paddingTop: 22 }
  return (
    <Figure
      no={no}
      title="Vector in, vector out: the layer y = tanh(Wx)"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <Slider label="x_1\ \text{(first input)}" value={st.x[0]} min={-2.5} max={2.5} color="var(--ca)" onChange={(a) => set({ x: [a, st.x[1]] })} />
          <Slider label="x_2\ \text{(second input)}" value={st.x[1]} min={-2.5} max={2.5} color="var(--ca)" onChange={(b) => set({ x: [st.x[0], b] })} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cb{\\mathbf u} = W\\ca{\\vx} = ${vec(L.u)},\\quad \\cd{\\mathbf y} = \\tanh(\\cb{\\mathbf u}) = ${vec(L.y)}`, true) }} />
          <Readout rows={[['Largest gap to numerical check', fmt(err, 6)]]} />
          <div className="hint">Push either input far from zero. Some entry of u gets large, tanh flattens out, its diagonal entry drops towards 0 and the whole product shrinks. That is a vanishing gradient in miniature.</div>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center', padding: '8px 0' }}>
        <MatrixView A={L.Jf} color="var(--cd)" cell={50} label={<M>{'\\partial\\mathbf y/\\partial\\mathbf u = \\operatorname{diag}(1-y_i^2)'}</M>} />
        <span style={op}>×</span>
        <MatrixView A={L.Jg} color="var(--cb)" cell={50} label={<M>{'\\partial\\mathbf u/\\partial\\vx = W'}</M>} />
        <span style={op}>=</span>
        <MatrixView A={L.J} color="var(--cc)" cell={50} label={<M>{'\\partial\\mathbf y/\\partial\\vx'}</M>} />
      </div>
      <div style={{ display: 'flex', justifyContent: 'center', paddingTop: 6 }}>
        <MatrixView A={N} color="var(--ink-3)" cell={50} label={<span className="hint">Numerical check: nudge each input, measure each output</span>} />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ChainFigure />
    <PathFigure />
  </>
)

export default function ChainRule() {
  return (
    <>
      <Question>A neural network is a long chain of functions. Nudge one weight deep inside it: how does that tiny nudge travel through every later stage to change the loss?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Think of gears. If the first gear turns the second 3 times as fast, and the second turns the third 2 times as fast, the third turns <em>6</em> times as fast as the first. Rates of
          change through a chain <strong>multiply</strong>. That is the whole <Term t="chain">chain rule</Term>.
        </p>
        <p>
          Below, an input <M>{'\\ca{x}'}</M> goes through two stages. Stage 1 turns it into <M>{'\\cb{u} = g(\\ca{x})'}</M>; stage 2 turns that into <M>{'\\cd{y} = f(\\cb{u})'}</M>. Nudge{' '}
          <M>{'\\ca{x}'}</M> by a small <M>{'\\ca{\\Delta x}'}</M> and follow the nudge: it becomes a change <M>{'\\cb{\\Delta u}'}</M>, which becomes a change <M>{'\\cd{\\Delta y}'}</M>. The bars under the panels put all three nudges on one ruler, so each stage's
          multiplier is a ratio of lengths you can see.
        </p>
      </Section>

      <Predict
        prompt="At the default point, stage 1 stretches small nudges by about 2.4 and stage 2 shrinks what it receives to about 0.13 of its size. After both stages, a small nudge to x is scaled by about…"
        answer={1}
        why="Effects along a chain multiply. Stage 1 makes the nudge 2.4 times bigger, then stage 2 keeps 0.13 of that."
        options={['2.4 + 0.13 ≈ 2.5', '2.4 × 0.13 ≈ 0.31', '0.13: the last stage decides']}
        reveal="Slide Δx down to 0.01 and read Δy/Δx at the top of panel 3."
      />
      <ChainFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The symbol <M>{'\\Delta'}</M> (capital delta) means “change in”. Whatever the nudge size, the overall ratio splits into the two stage ratios, because the <M>{'\\cb{\\Delta u}'}</M> on top
          cancels the one underneath:
        </p>
        <MB>{'\\frac{\\cd{\\Delta y}}{\\ca{\\Delta x}} = \\frac{\\cd{\\Delta y}}{\\cb{\\Delta u}}\\cdot\\frac{\\cb{\\Delta u}}{\\ca{\\Delta x}}'}</MB>
        <p>
          In words: the stretch of the whole chain is the stretch of stage 2 times the stretch of stage 1. Now shrink the nudge. Each ratio turns into a <Term t="derivative">derivative</Term>, the
          slope of a tangent line (gold in the figure), and we get the chain rule:
        </p>
        <MB>{"\\frac{d\\cd{y}}{d\\ca{x}} = \\cc{f'}\\big(g(\\ca{x})\\big)\\cdot \\cc{g'}(\\ca{x}) \\qquad\\text{or}\\qquad \\frac{d\\cd{y}}{d\\ca{x}} = \\frac{d\\cd{y}}{d\\cb{u}}\\,\\frac{d\\cb{u}}{d\\ca{x}}"}</MB>
        <p>
          Read it as: the slope of <M>{'f(g(x))'}</M> is the slope of <M>f</M>, measured at the point <M>{'u = g(x)'}</M> that stage 1 hands over, times the slope of <M>g</M> at <M>x</M>. The prime{' '}
          <M>{"f'"}</M> is shorthand for the derivative of <M>f</M>. The second form, with <M>{'du'}</M> seeming to cancel, is the same statement in Leibniz notation.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            A single <Term t="neuron">neuron</Term> computes <M>{'y = \\sigma(2x - 1)'}</M>, where <M>{'\\sigma'}</M> is the <Term t="sigmoid">sigmoid</Term>. Find its slope at <M>{'x = 0.5'}</M>.
          </p>
          <ol>
            <li>
              Stage 1: <M>{'u = 2x - 1 = 0'}</M>, and <M>{"g'(x) = 2"}</M> (a straight line with slope 2).
            </li>
            <li>
              Stage 2: <M>{"\\sigma'(u) = \\sigma(u)(1-\\sigma(u))"}</M>. At <M>{'u = 0'}</M>, <M>{'\\sigma(0) = 0.5'}</M>, so <M>{"f'(0) = 0.5 \\times 0.5 = 0.25"}</M>.
            </li>
            <li>
              Multiply: <M>{'dy/dx = 0.25 \\times 2 = 0.5'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Choose the Neuron preset in Figure 1, keep x at 0.5, and slide Δx to 0.01. Panel 3 reads Δy/Δx = 0.500.</p>
        </Worked>
        <p>Why does shrinking the nudge turn the ratios into derivatives? Each row follows from the one before:</p>
        <Steps
          rows={[
            ['\\frac{\\Delta y}{\\Delta x} = \\frac{\\Delta y}{\\Delta u}\\cdot\\frac{\\Delta u}{\\Delta x}', 'Multiply and divide by Δu. Pure algebra, valid whenever Δu ≠ 0.'],
            ['\\Delta x \\to 0 \\;\\Rightarrow\\; \\Delta u \\to 0', 'g is smooth, so a vanishing nudge to x makes a vanishing change in u.'],
            ["\\frac{\\Delta u}{\\Delta x} \\to g'(x)", 'This is the definition of the derivative of g at x.'],
            ["\\frac{\\Delta y}{\\Delta u} = \\frac{f(u+\\Delta u)-f(u)}{\\Delta u} \\to f'(u)", 'A secant slope of f at u whose step Δu shrinks to 0. It is f′ at u = g(x), not at x.'],
            ["\\frac{dy}{dx} = f'(g(x))\\,g'(x)", 'The limit of a product is the product of the limits.'],
          ]}
        />
        <Deeper title="What if Δu is exactly zero?">
          <p>
            With the (sin x)² preset, put x just left of π/2 ≈ 1.57 and pick Δx so the two points sit symmetrically around the peak of sin. Then Δu = 0, the middle ratio is undefined, and the
            figure says so. The careful proof replaces Δy/Δu by a helper that equals f′(u) whenever Δu = 0; the conclusion is unchanged. Here the two outputs are equal as well, so the overall ratio Δy/Δx is 0, which
            is what panel 3 shows.
          </p>
        </Deeper>
      </Section>

      <Section id="paths" no="§4" title="Many inputs: walking across a surface">
        <p>
          Now let the output depend on two inputs, <M>{'f(x, y)'}</M>, and let both inputs move as a time <M>t</M> passes: a walk <M>{'(x(t), y(t))'}</M> across a contour map. Change now reaches{' '}
          <M>f</M> along two routes, one through <M>x</M> and one through <M>y</M>. Along each route rates multiply, exactly as before. Across routes, the contributions <strong>add</strong>.
        </p>
        <MB>{'\\frac{df}{dt} = \\cc{\\frac{\\partial f}{\\partial x}}\\,\\ce{\\frac{dx}{dt}} + \\cc{\\frac{\\partial f}{\\partial y}}\\,\\ce{\\frac{dy}{dt}} = \\cc{\\nabla f}\\cdot\\ce{\\mathbf v}'}</MB>
        <p>
          In words: how fast <M>f</M> changes equals how much <M>f</M> cares about <M>x</M> (the <Term t="partial">partial derivative</Term>) times how fast <M>x</M> moves, plus the same for{' '}
          <M>y</M>. Collect the partials into the <Term t="gradient">gradient</Term> <M>{'\\cc{\\nabla f}'}</M> and the speeds into the velocity <M>{'\\ce{\\mathbf v} = (dx/dt,\\, dy/dt)'}</M>, and the
          sum is their <Term t="dot">dot product</Term>.
        </p>
        <PathFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>
            Default Line path, <M>{'t = 1'}</M>: the point is <M>{'(x, y) = (1, 0.5 + 0.5) = (1, 1)'}</M>. The gradient of <M>{'x^2 + 2y^2'}</M> is <M>{'(2x, 4y) = (2, 4)'}</M>, and the velocity is{' '}
            <M>{'(1, 0.5)'}</M>. So <M>{'df/dt = 2\\cdot 1 + 4\\cdot 0.5 = 4'}</M>. Check by substituting first: <M>{'f(t) = t^2 + 2(0.5+0.5t)^2 = t^2 + 0.5(1+t)^2'}</M>, whose derivative{' '}
            <M>{'2t + (1+t)'}</M> is 4 at <M>{'t = 1'}</M>. The green curve under the map has exactly that slope.
          </p>
        </Worked>
        <Steps
          rows={[
            ['\\Delta f \\approx \\frac{\\partial f}{\\partial x}\\Delta x + \\frac{\\partial f}{\\partial y}\\Delta y', 'Zoomed in, the surface is a tilted plane, so a small move splits into an x-part and a y-part whose effects add.'],
            ['\\frac{\\Delta f}{\\Delta t} \\approx \\frac{\\partial f}{\\partial x}\\frac{\\Delta x}{\\Delta t} + \\frac{\\partial f}{\\partial y}\\frac{\\Delta y}{\\Delta t}', 'Divide both sides by the time step Δt.'],
            ['\\frac{df}{dt} = \\frac{\\partial f}{\\partial x}\\frac{dx}{dt} + \\frac{\\partial f}{\\partial y}\\frac{dy}{dt}', 'Let Δt → 0; the plane approximation becomes exact in the limit.'],
          ]}
        />
      </Section>

      <Section id="jacobians" no="§5" title="Vector in, vector out: Jacobians multiply">
        <p>
          A network layer takes a vector in and gives a vector out. Its derivative is a table with one row per output and one column per input; entry <M>{'(i, j)'}</M> is{' '}
          <M>{'\\partial y_i/\\partial x_j'}</M>. That table is the <em>Jacobian</em>, the subject of the Jacobian lesson. The chain rule keeps its shape: the Jacobian of a composition is the product of
          the stage Jacobians.
        </p>
        <MB>{'\\frac{\\partial \\mathbf y}{\\partial \\vx} = \\frac{\\partial \\mathbf y}{\\partial \\mathbf u}\\,\\frac{\\partial \\mathbf u}{\\partial \\vx}, \\qquad \\frac{\\partial y_i}{\\partial x_j} = \\sum_k \\frac{\\partial y_i}{\\partial u_k}\\,\\frac{\\partial u_k}{\\partial x_j}'}</MB>
        <p>
          In words: the matrix product does the route bookkeeping for you. Each route from <M>{'x_j'}</M> through some <M>{'u_k'}</M> to <M>{'y_i'}</M> contributes a product of two slopes, and the sum
          over <M>k</M> adds the routes.
        </p>
        <LayerFigure no="3" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Backpropagation is the chain rule, run backwards.</strong> A loss is <M>{'L(f_n(\\dots f_2(f_1(\\vw))))'}</M>. <Term t="backprop">Backprop</Term> multiplies the stage
            Jacobians starting from the loss end, so each step is a vector times a matrix instead of a matrix times a matrix.
          </p>
          <p>
            <strong>Vanishing gradients are a long product.</strong> With weights of size 1, each sigmoid stage contributes a factor of at most 0.25. Twenty of them multiply to under <M>{'10^{-12}'}</M>, so early layers barely
            learn. ReLU, careful initialization and residual connections exist to keep that product near 1.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Exploding gradients are the same product with factors above 1.</strong> Recurrent networks multiply one Jacobian per time step, each built from the same weight matrix, which is why gradient clipping exists.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Evaluating the outer derivative at the wrong point.</strong> It is <M>{"f'(g(x))"}</M>, not <M>{"f'(x)"}</M>. For <M>{'\\sin(x^2)'}</M> the outer factor is{' '}
              <M>{'\\cos(x^2)'}</M>, not <M>{'\\cos x'}</M>.
            </>,
            <>
              <strong>Adding along a chain or multiplying across routes.</strong> Along one route, rates multiply. Separate routes into the same output add.
            </>,
            <>
              <strong>Multiplying Jacobians in the wrong order.</strong> The outer stage goes on the left: <M>{'J_f\\,J_g'}</M>. The shapes check you: a <M>{'(m\\times k)'}</M> times a{' '}
              <M>{'(k\\times n)'}</M> matrix gives <M>{'m\\times n'}</M>, outputs by inputs.
            </>,
            <>
              <strong>Treating “du cancels” as the proof.</strong> It is a good memory aid, but the argument is the limit in §3, which needs both functions to be differentiable.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="lin-sq"
          prompt={
            <>
              Differentiate <M>{'y = (3x + 1)^2'}</M> and evaluate at <M>{'x = 1'}</M>.
            </>
          }
          answer={24}
          tol={0}
          hint="Inner u = 3x + 1 has slope 3. Outer u² has slope 2u, evaluated at u = 4."
          solution={<M>{'2u \\cdot 3 = 2(4)(3) = 24'}</M>}
        />
        <NumQ
          id="path-xy"
          prompt={
            <>
              Let <M>{'f(x, y) = xy'}</M> and walk along <M>{'x = t,\\ y = t^2'}</M>. What is <M>{'df/dt'}</M> at <M>{'t = 2'}</M>?
            </>
          }
          answer={12}
          tol={0}
          hint="At t = 2 the point is (2, 4). The gradient of xy is (y, x); the velocity is (1, 2t)."
          solution={
            <>
              <M>{'\\nabla f = (4, 2)'}</M>, <M>{'\\mathbf v = (1, 4)'}</M>, so <M>{'4 + 8 = 12'}</M>. Check: <M>{'f = t^3'}</M> has derivative <M>{'3t^2 = 12'}</M>.
            </>
          }
        />
        <MCQ
          id="vanish"
          prompt="A network stacks 10 sigmoid stages, each with derivative at most 0.25 (weights of size 1). What can you say about the derivative of the output with respect to the first input?"
          choices={[
            { t: 'At most 10 × 0.25 = 2.5', why: 'That adds the stage slopes. Along a chain the slopes multiply.' },
            { t: <>At most <M>{'0.25^{10} \\approx 10^{-6}'}</M></>, ok: true, why: 'Ten factors each at most 0.25 multiply to about one millionth. That is the vanishing gradient problem.' },
            { t: 'Exactly 0.25, because only the last stage matters', why: 'Every stage contributes a factor; the last one is not special.' },
          ]}
        />
        <MCQ
          id="shape"
          prompt={
            <>
              <M>{'g: \\R^3\\to\\R^2'}</M> and <M>{'f: \\R^2\\to\\R^4'}</M>. What is the shape of the Jacobian of <M>{'f(g(\\vx))'}</M>, and how is it built?
            </>
          }
          choices={[
            { t: <>4 × 3, equal to <M>{'J_f\\,J_g'}</M> with shapes (4 × 2)(2 × 3)</>, ok: true, why: 'Four outputs, three inputs. The inner sizes (2) match, so the product is defined.' },
            { t: <>3 × 4, equal to <M>{'J_g\\,J_f'}</M></>, why: 'J_g J_f is (2 × 3)(4 × 2): the inner sizes 3 and 4 do not match, so it is not even defined.' },
            { t: '2 × 2, because the middle space is 2-dimensional', why: 'The middle size disappears in the product. The result is outputs (4) by inputs (3).' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The Jacobian was the matrix that made the chain rule work for vectors. The Jacobian lesson looks at it directly, as the best linear approximation of a warp of space, and adds its second-order sibling, the
        Hessian, which measures curvature.
      </Callout>
    </>
  )
}
