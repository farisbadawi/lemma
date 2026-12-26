import { useMemo, useState } from 'react'
import { PRESETS, constrainedOpt, lagrangeAt, quad, slopeAlong, solveL1, solveL2 } from '../math/lagrange'
import { eigSym2, type Vec } from '../math/linalg'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const lab = { font: '500 12px var(--sans)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 } as const
const K = 0.25 // drawing scale for gradient arrows (data units per gradient unit)
const clampLen = (v: Vec, max: number) => {
  const n = Math.hypot(v[0], v[1])
  return n > max ? [(v[0] * max) / n, (v[1] * max) / n] : v
}
const tipLabel = (s: Scale, from: Vec, v: Vec, text: string, color: string) => {
  const n = Math.hypot(v[0], v[1]) || 1
  return (
    <text x={s.x(from[0] + v[0] + (0.22 * v[0]) / n)} y={s.y(from[1] + v[1] + (0.22 * v[1]) / n) + 4} textAnchor="middle" style={{ ...lab, fill: color }}>
      {text}
    </text>
  )
}

/* ---------- Figure 1: a point on the fence ---------- */
export function FenceFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lagrange-fence', { preset: 'circle', s: 2.4, c: 1 })
  const P = PRESETS.find((q) => q.id === st.preset)!
  const { obj, con } = P
  const [playing, setPlaying] = useState(false)
  const p = con.at(st.s, st.c)
  const L = lagrangeAt(obj, con, p)
  const fp = obj.f(p[0], p[1])
  const [lo, hi] = con.range(st.c)
  const best = useMemo(() => ({ min: constrainedOpt(obj, con, st.c), max: con.periodic ? constrainedOpt(obj, con, st.c, 'max') : null }), [st.preset, st.c]) // eslint-disable-line react-hooks/exhaustive-deps
  const h = 0.05
  const sens = (constrainedOpt(obj, con, st.c + h).f - constrainedOpt(obj, con, st.c - h).f) / (2 * h)
  const iso = useMemo(() => {
    const [a, b, c, d] = P.dom
    const vals: number[] = []
    for (let i = 0; i <= 30; i++) for (let j = 0; j <= 30; j++) vals.push(obj.f(a + ((b - a) * i) / 30, c + ((d - c) * j) / 30))
    const mn = Math.min(...vals)
    const mx = Math.max(...vals)
    const levels = obj.id === 'bowl' ? geoLevels(mn, mx, 13) : Array.from({ length: 13 }, (_, i) => mn + ((mx - mn) * (i + 0.5)) / 13)
    return contours(obj.f, P.dom, levels, 70)
  }, [P]) // eslint-disable-line react-hooks/exhaustive-deps
  const through = contours(obj.f, P.dom, [fp], 90)[0]
  const curve = Array.from({ length: 241 }, (_, i) => con.at(lo + ((hi - lo) * i) / 240, st.c))
  const profile = curve.map((q, i) => [lo + ((hi - lo) * i) / 240, obj.f(q[0], q[1])])
  const pmin = Math.min(...profile.map((q) => q[1]))
  const pmax = Math.max(...profile.map((q) => q[1]))
  const dfds = slopeAlong(obj, con, st.s, st.c) // slope of the profile chart (depends on how the curve is parameterized)
  const flat = Math.abs(L.along) < 0.01
  const where = flat && best.min && Math.abs(fp - best.min.f) < 1e-3 ? 'minimum' : flat && best.max && Math.abs(fp - best.max.f) < 1e-3 ? 'maximum' : flat ? 'stationary point' : null
  const slide = () =>
    set((q) => {
      const g = slopeAlong(obj, con, q.s, q.c)
      if (Math.abs(g) < 1e-4) {
        setPlaying(false)
        return q
      }
      let s = q.s - Math.max(-0.08, Math.min(0.08, 0.05 * g))
      if (con.periodic) s = Math.atan2(Math.sin(s), Math.cos(s))
      return { ...q, s: +s.toFixed(6) }
    })
  useLoop(slide, playing, 30)
  const vf = clampLen([K * L.gf[0], K * L.gf[1]], 1.6)
  const vg = clampLen([K * L.gg[0], K * L.gg[1]], 1.6)
  const vs = [-K * L.along * L.t[0], -K * L.along * L.t[1]]
  return (
    <Figure
      no={no}
      title="Walking the constraint: when do the two gradients line up?"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cc{\\nabla f} = (${fmt(L.gf[0])},\\ ${fmt(L.gf[1])}),\\quad \\ce{\\nabla g} = (${fmt(L.gg[0])},\\ ${fmt(L.gg[1])})`, true) }} />
          <Readout
            rows={[
              ['Angle between them', `${fmt(L.angle, 1)}°`],
              [<span className="c-a">Slope of f along the curve</span>, fmt(L.along, 3)],
              [<>Multiplier <M>{'\\lambda = \\frac{\\nabla f\\cdot\\nabla g}{\\|\\nabla g\\|^2}'}</M></>, fmt(L.lambda, 3)],
            ]}
          />
          <div>{where ? <span className="badge ok">∇f ∥ ∇g: constrained {where}</span> : <span className="badge">Not parallel: f still changes along the curve</span>}</div>
          <div>
            <div className="eyebrow" style={{ marginBottom: 4 }}>f along the curve</div>
            <Plot dom={[lo, hi, pmin - 0.08 * (pmax - pmin), pmax + 0.08 * (pmax - pmin)]} aspect={1.9} maxH={140} label="Value of f as the point moves along the constraint" xlabel="position on curve" ylabel="value of f">
              {(s) => (
                <>
                  <path d={pathOf(s, profile)} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
                  {[best.min, best.max].map((b, i) => b && <circle key={i} cx={s.x(b.s)} cy={s.y(b.f)} r={3} fill={i ? 'var(--ink-3)' : 'var(--cd)'} />)}
                  <line x1={s.x(st.s - 0.5)} y1={s.y(fp - 0.5 * dfds)} x2={s.x(st.s + 0.5)} y2={s.y(fp + 0.5 * dfds)} stroke="var(--ca)" strokeWidth={1.4} />
                  <circle cx={s.x(st.s)} cy={s.y(fp)} r={4} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.5} />
                </>
              )}
            </Plot>
          </div>
          <Slider label={`\\text{constraint level } c`} value={st.c} min={P.cRange[0]} max={P.cRange[1]} digits={2} color="var(--ce)" onChange={(c) => set((q) => ({ ...q, c }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Best value allowed">{'f^\\star(c)'}</Key>, fmt(best.min.f, 3)],
              [<M>{'\\lambda\\text{ at the minimum}'}</M>, fmt(best.min.lambda, 3)],
              [<M>{'\\Delta f^\\star/\\Delta c\\text{ (measured)}'}</M>, fmt(sens, 3)],
            ]}
          />
        </>
      }
      foot={
        <>
          <Seg value={st.preset} label="Problem" options={PRESETS.map((q) => ({ v: q.id, l: q.label }))} onChange={(preset) => { const Q = PRESETS.find((q) => q.id === preset)!; setPlaying(false); set({ preset, s: Q.s, c: Q.c }) }} />
          <PlayBar playing={playing} onPlay={setPlaying} onStep={slide} stepLabel="Slide" onReset={() => (setPlaying(false), reset())} counter={playing ? 'sliding downhill along the curve' : undefined} />
          <button className="btn ghost" onClick={() => (setPlaying(false), set((q) => ({ ...q, s: best.min.s })))}>
            <Icon name="target" size={13} /> Jump to the minimum
          </button>
        </>
      }
    >
      <Plot dom={P.dom} equal maxH={450} label="Contours of f, the constraint curve, and gradients at a point on it" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.35} strokeWidth={0.9} />
            ))}
            <path d={segPath(s, through.segs)} fill="none" stroke="var(--cc)" strokeOpacity={0.75} strokeWidth={1.3} strokeDasharray="5 3" />
            <path d={pathOf(s, curve)} fill="none" stroke="var(--ce)" strokeWidth={2.4} />
            <circle cx={s.x(best.min.p[0])} cy={s.y(best.min.p[1])} r={3.5} fill="var(--cd)" />
            <Arrow s={s} from={p} to={[p[0] + vg[0], p[1] + vg[1]]} color="var(--ce)" width={2} head={9} />
            <Arrow s={s} from={p} to={[p[0] + vf[0], p[1] + vf[1]]} color="var(--cc)" width={2.4} head={10} />
            {!flat && <Arrow s={s} from={p} to={[p[0] + vs[0], p[1] + vs[1]]} color="var(--ca)" width={1.6} head={8} />}
            {tipLabel(s, p, vf, '∇f', 'var(--cc)')}
            {tipLabel(s, p, vg, '∇g', 'var(--ce)')}
            {!flat && tipLabel(s, p, vs, 'downhill', 'var(--ca)')}
            <Handle s={s} x={p[0]} y={p[1]} label="Point on the constraint" onMove={(x, y) => { const t = con.param(x, y, st.c); set((q) => ({ ...q, s: Math.max(lo, Math.min(hi, t)) })) }} />
          </>
        )}
      </Plot>
      <div className="hint" style={{ marginTop: 6 }}>
        Violet: the constraint curve <M>{`g(x,y) = ${con.tex(+st.c.toFixed(2)).split('=')[1].trim()}`}</M>, where <M>{`g = ${con.tex(0).split('=')[0].trim()}`}</M>. Gold dashes: the contour of <M>{`f = ${obj.tex}`}</M> through the point. Red: the way to slide along the curve to lower f.
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: regularization as a constraint ---------- */
const A = [
  [1, 0.45],
  [0.45, 0.7],
]
const WHAT: Vec = [2.2, 0.9]
const EIG = eigSym2(A)
const ellipse = (L: number) =>
  Array.from({ length: 181 }, (_, i) => {
    const t = (i / 180) * 2 * Math.PI
    const r1 = Math.sqrt(L / EIG.values[0])
    const r2 = Math.sqrt(L / EIG.values[1])
    return [WHAT[0] + r1 * Math.cos(t) * EIG.vectors[0][0] + r2 * Math.sin(t) * EIG.vectors[1][0], WHAT[1] + r1 * Math.cos(t) * EIG.vectors[0][1] + r2 * Math.sin(t) * EIG.vectors[1][1]]
  })

export function BallFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lagrange-ball', { norm: 'l1' as 'l1' | 'l2', r: 1.2 })
  const solveIt = st.norm === 'l2' ? solveL2 : solveL1
  const sol = solveIt(A, WHAT, st.r)
  const w = sol.w
  const Lw = quad(A, WHAT, w)
  const g = [2 * (A[0][0] * (w[0] - WHAT[0]) + A[0][1] * (w[1] - WHAT[1])), 2 * (A[1][0] * (w[0] - WHAT[0]) + A[1][1] * (w[1] - WHAT[1]))]
  const corner = sol.zero.some(Boolean)
  const normal: Vec | null = !sol.active ? null : st.norm === 'l2' ? [2 * w[0], 2 * w[1]] : corner ? null : [Math.sign(w[0]), Math.sign(w[1])]
  const trail = useMemo(() => Array.from({ length: 121 }, (_, i) => solveIt(A, WHAT, (i / 120) * 3.2).w), [st.norm]) // eslint-disable-line react-hooks/exhaustive-deps
  const region = st.norm === 'l2' ? Array.from({ length: 121 }, (_, i) => [st.r * Math.cos((i / 120) * 2 * Math.PI), st.r * Math.sin((i / 120) * 2 * Math.PI)]) : [[st.r, 0], [0, st.r], [-st.r, 0], [0, -st.r], [st.r, 0]]
  const vf = clampLen([-K * g[0], -K * g[1]], 1.2)
  const vn = normal ? clampLen([(K * 2 * normal[0]) / Math.hypot(...normal), (K * 2 * normal[1]) / Math.hypot(...normal)], 0.6) : null
  return (
    <Figure
      no={no}
      title="Regularization as a fence: the L2 disc and the L1 diamond"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\min_{\\mathbf w} L(\\mathbf w)\\ \\text{ s.t. }\\ ${st.norm === 'l2' ? '\\|\\mathbf w\\|_2' : '|w_1| + |w_2|'} \\le \\ce{${fmt(st.r)}}`, true) }} />
          <Seg value={st.norm} label="Constraint shape" options={[{ v: 'l2', l: 'L2 disc (ridge)' }, { v: 'l1', l: 'L1 diamond (lasso)' }]} onChange={(norm) => set((q) => ({ ...q, norm }))} />
          <Slider label="\text{budget } r" value={st.r} min={0.1} max={3.2} digits={2} color="var(--ce)" onChange={(r) => set((q) => ({ ...q, r }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Best weights">{'\\mathbf w^\\star'}</Key>, `(${fmt(w[0], 3)}, ${fmt(w[1], 3)})`],
              ['Extra loss paid', fmt(Lw, 3)],
              [<M>{'\\mu\\ \\text{(the multiplier)}'}</M>, fmt(sol.mu, 3)],
            ]}
          />
          <div>
            {!sol.active ? <span className="badge">Fence inactive: μ = 0</span> : corner ? <span className="badge ok">On a corner: w₂ is exactly 0</span> : <span className="badge">On the fence: both weights non-zero</span>}
          </div>
          <div className="hint">
            {!sol.active
              ? 'The unconstrained best already fits inside the budget, so the fence changes nothing and its multiplier is zero.'
              : `The same w* minimizes L(w) + ${fmt(sol.mu, 2)}·${st.norm === 'l2' ? '‖w‖²' : '(|w₁| + |w₂|)'} with no fence at all. A tighter budget means a larger μ.`}
          </div>
        </>
      }
    >
      <Plot dom={[-1.5, 3.3, -1.5, 2.5]} equal maxH={430} label="Loss ellipses, the constraint region and the constrained solution" xlabel="w₁" ylabel="w₂">
        {(s) => (
          <>
            {[0.06, 0.25, 0.6, 1.1, 1.8, 2.7, 3.8].map((L, i) => (
              <path key={i} d={pathOf(s, ellipse(L)) + 'Z'} fill="none" stroke="var(--ink-3)" strokeOpacity={0.35} strokeWidth={0.9} />
            ))}
            <path d={pathOf(s, trail)} fill="none" stroke="var(--cd)" strokeOpacity={0.45} strokeWidth={1.2} strokeDasharray="3 3" />
            <path d={pathOf(s, region) + 'Z'} fill="color-mix(in oklab, var(--ce) 11%, transparent)" stroke="var(--ce)" strokeWidth={1.8} strokeLinejoin="round" />
            {sol.active && <path d={pathOf(s, ellipse(Lw)) + 'Z'} fill="none" stroke="var(--cc)" strokeWidth={1.3} strokeDasharray="5 3" />}
            <path d={`M${s.x(WHAT[0]) - 5} ${s.y(WHAT[1])}h10M${s.x(WHAT[0])} ${s.y(WHAT[1]) - 5}v10`} stroke="var(--ink)" strokeWidth={1.6} />
            <text x={s.x(WHAT[0]) + 8} y={s.y(WHAT[1]) - 8} style={{ ...lab, fill: 'var(--ink-2)' }}>
              best without a fence
            </text>
            {sol.active && <Arrow s={s} from={w} to={[w[0] + vf[0], w[1] + vf[1]]} color="var(--cc)" width={2} head={9} />}
            {vn && <Arrow s={s} from={w} to={[w[0] + vn[0], w[1] + vn[1]]} color="var(--ce)" width={1.8} head={8} />}
            <circle cx={s.x(w[0])} cy={s.y(w[1])} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} style={{ transition: 'cx 120ms, cy 120ms' }} />
            <text x={s.x(w[0]) - 8} y={s.y(w[1]) + 18} textAnchor="end" style={{ ...lab, fill: 'var(--cd)' }}>
              w*
            </text>
          </>
        )}
      </Plot>
      <div className="hint" style={{ marginTop: 6 }}>
        Grey ellipses: equal-loss contours. Gold arrow: <M>{'-\\nabla L'}</M>, the way the loss wants to go. Violet arrow: the fence's outward normal. Green dashes: where w* travels as the
        budget grows.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <FenceFigure />
    <BallFigure />
  </>
)

export default function Lagrange() {
  return (
    <>
      <Question>How do you find the lowest point of a landscape when you are only allowed to walk along a fence?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Picture a contour map of a valley with a fence winding across it. You must stay on the fence. As long as the fence crosses contour lines, walking along it takes you up or down, so
          you are not yet at the lowest point you can reach.
        </p>
        <p>
          At the best spot the fence stops crossing contours: it just touches one. Two curves that touch share a direction, so the arrows perpendicular to them line up. Those arrows are the{' '}
          <Term t="gradient">gradients</Term>: <M>{'\\cc{\\nabla f}'}</M> is perpendicular to the contours of the landscape, <M>{'\\ce{\\nabla g}'}</M> is perpendicular to the fence.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Drag the point along the violet circle to where <M>f</M> is smallest (or press Play). At that point, how are the gold arrow <M>{'\\nabla f'}</M> and the violet arrow{' '}
            <M>{'\\nabla g'}</M> arranged?
          </>
        }
        answer={1}
        why="If ∇f leaned even slightly along the circle, you could slide that way and get lower. At the lowest point there is no lean left, so ∇f points straight across the circle, on the same line as ∇g."
        options={['Perpendicular', 'Parallel (same or opposite direction)', 'No particular relation']}
        reveal="Watch the red 'downhill' arrow shrink to nothing as the angle readout approaches 0° or 180°."
      />
      <FenceFigure no="1" />

      <Section id="math" no="§2" title="The Lagrange conditions">
        <p>
          The problem: minimize <M>{'f(x, y)'}</M> while staying on the curve <M>{'g(x, y) = c'}</M>. Here <M>f</M> is what we care about (a loss), <M>g</M> describes the constraint and{' '}
          <M>c</M> is a fixed number. At the best point, provided <M>{'\\nabla g'}</M> is not zero there:
        </p>
        <MB>{'\\cc{\\nabla f(x, y)} = \\lambda\\,\\ce{\\nabla g(x, y)} \\qquad\\text{and}\\qquad g(x, y) = c'}</MB>
        <p>
          In words: the gradient of the objective is some multiple <M>\lambda</M> (lambda) of the gradient of the constraint, and the point is on the constraint. That number{' '}
          <M>\lambda</M> is the <strong>Lagrange multiplier</strong>. It is a third unknown, matched by a third equation, so <M>x</M>, <M>y</M> and <M>\lambda</M> can be solved for together.
        </p>
        <h3>Why the gradients must be parallel</h3>
        <Steps
          rows={[
            ['\\mathbf p(t)\\ \\text{on the curve},\\ \\ \\mathbf p(0) = \\mathbf p^\\star', 'Walk along the constraint through the best point p*; t is time along the walk.'],
            ['g(\\mathbf p(t)) = c \\;\\Rightarrow\\; \\ce{\\nabla g}\\cdot\\mathbf p\'(0) = 0', 'g stays constant along the walk, so its rate of change is zero (chain rule). The walking direction is perpendicular to ∇g.'],
            ['\\tfrac{d}{dt} f(\\mathbf p(t))\\big|_{t=0} = \\cc{\\nabla f}\\cdot\\mathbf p\'(0) = 0', 'At the lowest point of the walk, f has zero slope along it (1-D calculus). So ∇f is also perpendicular to the walking direction.'],
            ['\\cc{\\nabla f} = \\lambda\\,\\ce{\\nabla g}', 'In the plane, all vectors perpendicular to one direction lie on a single line. Both gradients are on it and ∇g is not zero, so ∇f is a multiple of ∇g.'],
          ]}
        />
        <p>
          Bundling the conditions into one function is a useful bookkeeping trick. The <strong>Lagrangian</strong>{' '}
          <M>{'\\mathcal L(x, y, \\lambda) = f(x, y) - \\lambda\\,\\big(g(x, y) - c\\big)'}</M> has all its partial derivatives zero exactly when <M>{'\\nabla f = \\lambda \\nabla g'}</M> (the{' '}
          <M>x</M> and <M>y</M> derivatives) and <M>{'g = c'}</M> (the <M>\lambda</M> derivative).
        </p>
        <Worked>
          <p style={{ margin: 0 }}>
            Minimize <M>{'f = (x-2)^2 + (y-1.5)^2'}</M> on the unit circle <M>{'x^2 + y^2 = 1'}</M>: the point of the circle closest to <M>{'(2, 1.5)'}</M>.
          </p>
          <ol>
            <li>
              Gradients: <M>{'\\nabla f = \\big(2(x-2),\\ 2(y-1.5)\\big)'}</M> and <M>{'\\nabla g = (2x,\\ 2y)'}</M>.
            </li>
            <li>
              <M>{'\\nabla f = \\lambda\\nabla g'}</M> gives <M>{'x - 2 = \\lambda x'}</M> and <M>{'y - 1.5 = \\lambda y'}</M>, so <M>{'x = \\frac{2}{1-\\lambda}'}</M>, <M>{'y = \\frac{1.5}{1-\\lambda}'}</M>.
            </li>
            <li>
              Put them into the constraint: <M>{'\\frac{4 + 2.25}{(1-\\lambda)^2} = 1'}</M>, so <M>{'1 - \\lambda = \\pm 2.5'}</M>.
            </li>
            <li>
              <M>{'1 - \\lambda = 2.5'}</M>: <M>{'\\lambda = -1.5'}</M>, point <M>{'(0.8,\\ 0.6)'}</M>, <M>{'f = 2.25'}</M>. The minimum.
            </li>
            <li>
              <M>{'1 - \\lambda = -2.5'}</M>: <M>{'\\lambda = 3.5'}</M>, point <M>{'(-0.8,\\ -0.6)'}</M>, <M>{'f = 12.25'}</M>. The maximum: the conditions find both, so compare values.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and press Jump to the minimum: the readouts show (0.80, 0.60) and λ = −1.50.</p>
        </Worked>
      </Section>

      <Section id="price" no="§3" title="What λ means: the price of the constraint">
        <p>
          <M>\lambda</M> is not just a helper. It says how fast the best value <M>{'f^\\star'}</M> changes, per unit of <M>c</M>, when you move the constraint level <M>c</M> only a little. Move the slider in
          Figure 1 and compare the last two readouts: the measured slope <M>{'\\Delta f^\\star/\\Delta c'}</M> matches <M>\lambda</M>.
        </p>
        <Steps
          rows={[
            ['f^\\star(c) = f\\big(\\mathbf p^\\star(c)\\big)', 'The best value depends on c through the best point.'],
            ['\\frac{df^\\star}{dc} = \\nabla f\\cdot\\frac{d\\mathbf p^\\star}{dc}', 'Chain rule.'],
            ['= \\lambda\\,\\nabla g\\cdot\\frac{d\\mathbf p^\\star}{dc}', 'Replace ∇f with λ∇g (the Lagrange condition).'],
            ['= \\lambda\\,\\frac{d}{dc}\\,g\\big(\\mathbf p^\\star(c)\\big) = \\lambda\\,\\frac{dc}{dc} = \\lambda', 'Chain rule backwards; and the best point always satisfies g = c.'],
          ]}
        />
        <p>
          In the worked example, <M>{'\\lambda = -1.5'}</M>: enlarging the circle a little lowers the best distance-squared by 1.5 per unit of <M>c</M>, because a bigger circle reaches closer to{' '}
          <M>{'(2, 1.5)'}</M>. Economists call <M>\lambda</M> a shadow price for the same reason.
        </p>
      </Section>

      <Section id="regularization" no="§4" title="Inequality fences and regularization">
        <p>
          Often the constraint is a budget, <M>{'h(\\mathbf w) \\le r'}</M>, rather than an equation. There are two cases. If the unconstrained best already fits inside, the fence does nothing
          and its multiplier is 0 (the fence is <em>inactive</em>). Otherwise the best point sits on the fence, and there the two gradients point in opposite directions: <M>{'-\\nabla L = \\mu\\,\\nabla h'}</M>, where <M>L</M> is the loss and the multiplier <M>\mu</M> (mu) is
          positive. (It is minus the <M>\lambda</M> used above.) Both cases are summed up as <M>{'\\mu\\,(h(\\mathbf w) - r) = 0'}</M>: either the multiplier or the slack is zero.
        </p>
        <p>
          Regularization is exactly this. Ridge regression keeps the weights inside a disc <M>{'\\|\\mathbf w\\|_2 \\le r'}</M>; the lasso keeps them inside a diamond{' '}
          <M>{'|w_1| + |w_2| \\le r'}</M>. The multiplier <M>\mu</M> becomes the familiar penalty strength.
        </p>
        <BallFigure no="2" />
        <p>
          With the diamond and any budget below about 1.79, the solution sits on a corner and <M>{'w_2'}</M> is exactly zero: the loss ellipses first touch the diamond at its point. The disc has
          no points, so ridge shrinks the weights overall but almost never zeroes one. This is why the lasso selects features and ridge does not.
        </p>
        <Deeper title="From the fence to the penalty">
          <p>
            For the disc, write the fence as <M>{'h(\\mathbf w) = \\|\\mathbf w\\|^2 \\le r^2'}</M>. On the fence the condition is <M>{'-\\nabla L = \\mu\\,\\nabla h = 2\\mu\\,\\mathbf w'}</M>, that
            is <M>{'\\nabla L + 2\\mu\\mathbf w = \\mathbf 0'}</M>. For a convex loss such as squared error, that is precisely the condition for the minimum of <M>{'L(\\mathbf w) + \\mu\\|\\mathbf w\\|^2'}</M> with no fence. So every
            budget <M>r</M> corresponds to a penalty weight <M>\mu</M>, and a tighter budget means a larger <M>\mu</M>. Figure 2 reports this <M>\mu</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Support vector machines.</strong> A hard-margin SVM (for two classes that can be separated perfectly) maximizes the margin subject to one constraint per training point: <M>{'y_i(\\mathbf w\\cdot\\mathbf x_i + b) \\ge 1'}</M>. Each
            gets a multiplier <M>{'\\alpha_i'}</M>. Points safely beyond the margin have inactive constraints and <M>{'\\alpha_i = 0'}</M>; only the points on the margin, the support vectors,
            have <M>{'\\alpha_i > 0'}</M> and shape the solution.
          </p>
          <p>
            <strong>PCA.</strong> The first principal direction maximizes the variance <M>{'\\mathbf u^\\top\\Sigma\\mathbf u'}</M> subject to <M>{'\\mathbf u^\\top\\mathbf u = 1'}</M>. The Lagrange
            condition <M>{'2\\Sigma\\mathbf u = \\lambda\\cdot 2\\mathbf u'}</M> says <M>{'\\mathbf u'}</M> is an eigenvector, and the multiplier is the variance it captures.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Regularization and probabilities.</strong> Ridge and lasso penalties are multipliers of norm budgets, as in Figure 2. Maximum-entropy derivations of softmax use a multiplier
            for the constraint that probabilities sum to 1.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Dropping the constraint equation.</strong> <M>{'\\nabla f = \\lambda\\nabla g'}</M> alone has a whole curve of solutions. You need <M>{'g = c'}</M> too.
            </>,
            <>
              <strong>Assuming every solution is a minimum.</strong> The conditions also find maxima and other flat points along the curve, as the worked example's <M>{'(-0.8, -0.6)'}</M> shows.
              Compare the values of <M>f</M>.
            </>,
            <>
              <strong>Mixing sign conventions.</strong> Some books write <M>{'f + \\lambda g'}</M>, others <M>{'f - \\lambda g'}</M>, which flips the sign of <M>\lambda</M>. Fix one and stay with it.
            </>,
            <>
              <strong>Forgetting the inactive case.</strong> With a budget <M>{'\\|\\mathbf w\\| \\le r'}</M>, the answer may be strictly inside. Then <M>{'\\mu = 0'}</M> and the constraint is
              irrelevant.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="minsum"
          prompt={
            <>
              What is the smallest value of <M>{'x + y'}</M> on the circle <M>{'x^2 + y^2 = 2'}</M>?
            </>
          }
          answer={-2}
          tol={0}
          hint="∇f = (1, 1) and ∇g = (2x, 2y). Parallel means x = y. Put that into the constraint."
          solution={
            <>
              <M>{'x = y'}</M> and <M>{'2x^2 = 2'}</M> give <M>{'(1,1)'}</M> or <M>{'(-1,-1)'}</M>. The smaller value is <M>{'-1 + (-1) = -2'}</M>.
            </>
          }
        />
        <NumQ
          id="lam"
          prompt={
            <>
              At that minimum, <M>{'\\nabla f = \\lambda\\nabla g'}</M>. What is <M>\lambda</M>?
            </>
          }
          answer={-0.5}
          tol={0}
          hint="At (−1, −1), ∇g = (−2, −2). Which multiple of it is (1, 1)?"
          solution={
            <>
              <M>{'(1, 1) = \\lambda(-2, -2)'}</M> gives <M>{'\\lambda = -\\tfrac12'}</M>. Growing the circle lowers the minimum by about 0.5 per unit of <M>c</M>.
            </>
          }
        />
        <MCQ
          id="svm"
          prompt="In a trained hard-margin SVM (perfectly separable classes, no violations allowed), which training points can have a non-zero Lagrange multiplier?"
          choices={[
            { t: 'All of them', why: 'Points far beyond the margin have inactive constraints, and inactive constraints get multiplier 0.' },
            { t: 'Only the points exactly on the margin', ok: true, why: 'Their constraints are active, the only case where a multiplier can be positive. Delete any other point and the solution does not change.' },
            { t: 'Only the misclassified points', why: 'In the basic (hard-margin) SVM nothing is misclassified; the multipliers sit on the margin points.' },
          ]}
        />
        <MCQ
          id="l1"
          prompt="Why does an L1 budget tend to give weights that are exactly zero, while an L2 budget does not?"
          choices={[
            { t: 'The L1 penalty is larger', why: 'Size is not the point; both can be tuned to any strength. Shape is.' },
            { t: 'The diamond has corners on the axes', ok: true, why: 'At a corner one coordinate is exactly 0. The disc is smooth, so the touching point is almost never on an axis.' },
            { t: 'L1 makes the loss convex', why: 'Both penalties keep a convex loss convex; that does not explain the zeros.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Figure 2 turned budgets into penalties. The regularization lesson looks at penalties in their own right: how penalties and early stopping trade training fit for better generalization.
      </Callout>
    </>
  )
}
