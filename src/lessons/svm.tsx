import { useMemo } from 'react'
import { lift, linearSVM, quadRoots } from '../math/svm'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, type Scale } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

type V = number[]
const PRESETS: Record<string, { pos: V[]; neg: V[] }> = {
  sep: {
    pos: [[1.2, 1.6], [2.2, 0.8], [1.6, 2.4], [2.8, 1.9], [0.9, 0.4], [2.6, -0.3]],
    neg: [[-1.4, -0.6], [-2.2, -1.6], [-0.6, -1.8], [-2.6, -0.2], [-1.5, -2.5], [-0.2, -0.6]],
  },
  two: { pos: [[1, 1]], neg: [[-1, -1]] },
}
const BAD: V = [-0.6, 0.2]
const sign = (v: number) => (v < 0 ? '-' : '+')

/** The decision line w·x + b = 0 and its margin band |w·x + b| ≤ 1, drawn in data space. */
function Street({ s, w, b, band = true }: { s: Scale; w: V; b: number; band?: boolean }) {
  const wn2 = w[0] * w[0] + w[1] * w[1]
  if (wn2 < 1e-12) return null
  const wn = Math.sqrt(wn2)
  const d = [(-w[1] / wn) * 40, (w[0] / wn) * 40]
  const at = (k: number) => [((k - b) * w[0]) / wn2, ((k - b) * w[1]) / wn2]
  const P = (p: V, sgn: number) => `${s.x(p[0] + sgn * d[0])} ${s.y(p[1] + sgn * d[1])}`
  const [lo, mid, hi] = [at(-1), at(0), at(1)]
  return (
    <g>
      {band && <path d={`M${P(lo, -1)}L${P(lo, 1)}L${P(hi, 1)}L${P(hi, -1)}Z`} fill="var(--ce)" fillOpacity={0.1} />}
      {band &&
        [lo, hi].map((p, k) => (
          <line key={k} x1={s.x(p[0] - d[0])} y1={s.y(p[1] - d[1])} x2={s.x(p[0] + d[0])} y2={s.y(p[1] + d[1])} stroke="var(--ce)" strokeDasharray="5 4" strokeWidth={1.2} />
        ))}
      <line x1={s.x(mid[0] - d[0])} y1={s.y(mid[1] - d[1])} x2={s.x(mid[0] + d[0])} y2={s.y(mid[1] + d[1])} stroke="var(--ink)" strokeWidth={2} />
    </g>
  )
}

/* ---------- Main figure: the widest street, its support vectors and the C trade-off ---------- */
export function MarginFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('svm-main', { preset: 'sep', pos: PRESETS.sep.pos, neg: PRESETS.sep.neg, bad: BAD, useBad: false, C: 100 })
  const X = [...st.pos, ...st.neg, ...(st.useBad ? [st.bad] : [])]
  const y = [...st.pos.map(() => 1), ...st.neg.map(() => -1), ...(st.useBad ? [1] : [])]
  const fit = useMemo(() => linearSVM(X, y, st.C), [JSON.stringify(X), st.C]) // eslint-disable-line react-hooks/exhaustive-deps
  const [w1, w2, b] = useGlide([fit.w[0], fit.w[1], fit.b], 0.2, 480)
  const w = [w1, w2]
  const wn2 = w1 * w1 + w2 * w2
  const slack0 = fit.xi.reduce((p, q) => p + q, 0)
  const slack = slack0 < 1e-6 ? 0 : slack0
  const c = [X.reduce((p, q) => p + q[0], 0) / X.length, X.reduce((p, q) => p + q[1], 0) / X.length]
  const k0 = (w1 * c[0] + w2 * c[1] + b) / Math.max(1e-12, wn2)
  const anchor = [c[0] - k0 * w1, c[1] - k0 * w2]
  const e1 = [anchor[0] + w1 / wn2, anchor[1] + w2 / wn2]
  const e0 = [anchor[0] - w1 / wn2, anchor[1] - w2 / wn2]
  const move = (kind: 'pos' | 'neg' | 'bad', i: number) => (px: number, py: number) =>
    set((o) => {
      const p = [+px.toFixed(2), +py.toFixed(2)]
      if (kind === 'bad') return { ...o, bad: p }
      return { ...o, [kind]: o[kind].map((q: V, j: number) => (j === i ? p : q)) }
    })
  return (
    <Figure
      no={no}
      title="The maximum-margin line, its street and its support vectors"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f(\\vx) = \\cd{${fmt(fit.w[0])}}\\,x_1 ${sign(fit.w[1])} \\cd{${fmt(Math.abs(fit.w[1]))}}\\,x_2 ${sign(fit.b)} \\cd{${fmt(Math.abs(fit.b))}}`, true) }} />
          <Slider label="C\ \text{(cost of a violation)}" value={st.C} min={0.01} max={100} log digits={2} color="var(--ca)" onChange={(C) => set((s) => ({ ...s, C }))} />
          <Readout
            rows={[
              [<Key c="ce">{'2/\\|\\vw\\|\\text{ (margin)}'}</Key>, fmt(fit.margin, 3)],
              ['Support vectors (ringed)', String(fit.sv.length)],
              [<M>{'\\sum_i \\cc{\\xi_i}\\text{ (total slack)}'}</M>, fmt(slack, 3)],
              ['Training errors', String(fit.errors)],
              [<>Total cost <M>{'\\tfrac12\\|\\vw\\|^2 + C\\sum_i\\xi_i'}</M></>, fmt(fit.objective, 3)],
            ]}
          />
          <div className="hint">
            Drag any point. Ringed points are the support vectors: move an unringed one (on its own side, without entering the band) and the line does not budge. Gold dashes show slack{' '}
            <M>{'\\cc{\\xi_i}'}</M>, how far a point sits on the wrong side of its edge of the street.
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.preset} label="Data" options={[{ v: 'sep', l: 'Twelve points' }, { v: 'two', l: 'Two points' }]} onChange={(p) => set((s) => ({ ...s, preset: p, pos: PRESETS[p].pos, neg: PRESETS[p].neg }))} />
          <Toggle checked={st.useBad} onChange={(useBad) => set((s) => ({ ...s, useBad }))}>
            Add a misplaced red point
          </Toggle>
        </>
      }
    >
      <Plot
        dom={[-4, 4, -3, 3]}
        equal
        maxH={460}
        label="Two classes of points with the maximum-margin line and margin band"
        xlabel="x₁"
        ylabel="x₂"
        heat={{ key: `${w1.toFixed(3)},${w2.toFixed(3)},${b.toFixed(3)}`, f: (px, py) => 0.5 + 0.5 * Math.tanh(1.4 * (w1 * px + w2 * py + b)), colors: ['--cb', '--ca', '--paper'], alpha: 0.2 }}
      >
        {(s) => (
          <>
            <Street s={s} w={w} b={b} />
            {wn2 > 1e-9 && (
              <g>
                <Arrow s={s} from={anchor} to={e1} color="var(--ce)" width={1.3} head={7} />
                <Arrow s={s} from={anchor} to={e0} color="var(--ce)" width={1.3} head={7} />
                <text x={s.x(e1[0]) + 8} y={s.y(e1[1]) - 6} style={{ font: '600 12px var(--sans)', fill: 'var(--ce)' }}>
                  2/‖w‖ = {fmt(fit.margin, 2)}
                </text>
              </g>
            )}
            {fit.xi.map((xi, i) =>
              xi > 1e-6 && wn2 > 1e-9 ? (
                <g key={'x' + i}>
                  <line x1={s.x(X[i][0])} y1={s.y(X[i][1])} x2={s.x(X[i][0] + (y[i] * xi * fit.w[0]) / (fit.w[0] ** 2 + fit.w[1] ** 2))} y2={s.y(X[i][1] + (y[i] * xi * fit.w[1]) / (fit.w[0] ** 2 + fit.w[1] ** 2))} stroke="var(--cc)" strokeWidth={1.6} strokeDasharray="3 3" />
                  <text x={s.x(X[i][0]) + 10} y={s.y(X[i][1]) + 16} style={{ font: '11px var(--mono)', fill: 'var(--cc)' }}>
                    ξ={fmt(xi, 2)}
                  </text>
                </g>
              ) : null,
            )}
            {fit.sv.map((i) => (
              <circle key={'sv' + i} cx={s.x(X[i][0])} cy={s.y(X[i][1])} r={12} fill="none" stroke="var(--ink)" strokeWidth={1.4} />
            ))}
            {st.pos.map((p: V, i: number) => (
              <Handle key={'p' + i} s={s} x={p[0]} y={p[1]} r={6} color="var(--ca)" label={`Red point ${i + 1}`} onMove={move('pos', i)} />
            ))}
            {st.neg.map((p: V, i: number) => (
              <Handle key={'n' + i} s={s} x={p[0]} y={p[1]} r={6} color="var(--cb)" shape="square" label={`Blue point ${i + 1}`} onMove={move('neg', i)} />
            ))}
            {st.useBad && <Handle s={s} x={st.bad[0]} y={st.bad[1]} r={6} color="var(--ca)" label="Misplaced red point" onMove={move('bad', 0)} />}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Kernel figure: lift 1D points onto a parabola, separate with a line, map back ---------- */
const XS1 = [
  { x: -2.7, c: 1 },
  { x: -2.2, c: 1 },
  { x: -1.7, c: 1 },
  { x: -1.0, c: -1 },
  { x: -0.5, c: -1 },
  { x: 0, c: -1 },
  { x: 0.5, c: -1 },
  { x: 1.0, c: -1 },
  { x: 1.5, c: -1 },
  { x: 2.2, c: 1 },
  { x: 2.6, c: 1 },
  { x: 3.0, c: 1 },
]
const KC = 5

export function KernelFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('svm-kernel', { pts: XS1, t: 0 })
  const [t] = useGlide([st.t], 0.04, 1200)
  const pts: { x: number; c: number }[] = st.pts
  const y = pts.map((p) => p.c)
  const fit = useMemo(() => linearSVM(pts.map((p) => lift(p.x, t)), y, KC), [pts, t]) // eslint-disable-line react-hooks/exhaustive-deps
  const [w1, w2] = fit.w
  const g = (x: number) => w1 * x + w2 * t * x * x + fit.b
  const roots = quadRoots(w2 * t, w1, fit.b).filter((r) => r > -3.3 && r < 3.3)
  const edges = [-3.3, ...roots, 3.3]
  const STRIP = -0.75
  const rule = roots.length === 2 ? `x < ${fmt(roots[0])}\\text{ or } x > ${fmt(roots[1])}` : roots.length === 1 ? `x ${g(roots[0] - 1) > 0 ? '<' : '>'} ${fmt(roots[0])}` : '\\text{everywhere or nowhere}'
  return (
    <Figure
      no={no}
      title="The kernel idea: lift, separate with a line, map back"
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
              __html: tex(`\\begin{aligned}g(x) &= \\cd{${fmt(w1)}}\\,x ${sign(w2)} \\cd{${fmt(Math.abs(w2))}}\\,(\\ca{${fmt(t)}}\\,x^2) ${sign(fit.b)} \\cd{${fmt(Math.abs(fit.b))}}\\\\ \\text{red if }& ${rule}\\end{aligned}`, true),
            }}
          />
          <Slider label="t\text{ (lift)}" value={st.t} min={0} max={1} step={0.01} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, t: v }))} />
          <div style={{ display: 'flex', gap: 8, margin: '4px 0 10px' }}>
            <button className="btn primary" onClick={() => set((s) => ({ ...s, t: 1 }))}>
              <Icon name="arrow" size={13} /> Lift
            </button>
            <button className="btn" onClick={() => set((s) => ({ ...s, t: 0 }))}>
              Flatten
            </button>
          </div>
          <Readout
            rows={[
              ['Training errors', `${fit.errors} of ${pts.length}`],
              [<Key c="ce">{'\\text{margin in lifted space}'}</Key>, fmt(fit.margin, 3)],
              ['Support vectors', String(fit.sv.length)],
            ]}
          />
          <div className="hint">
            At <M>t = 0</M> every point lies on one line and no single threshold splits red from blue. Lift them onto the parabola <M>{'(x, t x^2)'}</M> and a straight line separates them. The
            strip along the bottom is that line mapped back to the original 1D input: two cut points. Drag points sideways to test it. Soft margin with <M>C = 5</M>.
          </div>
        </>
      }
    >
      <Plot dom={[-3.3, 3.3, -1.3, 9.8]} aspect={1.5} maxH={440} label="One-dimensional points lifted onto a parabola and separated by a line" xlabel="x" ylabel="lifted height t·x²">
        {(s) => (
          <>
            {t > 0.01 && <path d={fnPath(s, (x) => t * x * x)} stroke="var(--ink-4)" strokeWidth={1} fill="none" />}
            <Street s={s} w={fit.w} b={fit.b} />
            {edges.slice(0, -1).map((a, k) => {
              const z = edges[k + 1]
              return <line key={'s' + k} x1={s.x(a)} x2={s.x(z)} y1={s.y(STRIP)} y2={s.y(STRIP)} stroke={g((a + z) / 2) > 0 ? 'var(--ca)' : 'var(--cb)'} strokeWidth={7} strokeOpacity={0.55} />
            })}
            {roots.map((r) => (
              <g key={'r' + r}>
                <line x1={s.x(r)} x2={s.x(r)} y1={s.y(STRIP)} y2={s.y(t * r * r)} stroke="var(--cd)" strokeDasharray="3 3" strokeWidth={1.3} />
                <text x={s.x(r)} y={s.y(STRIP) + 20} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: 'var(--cd)' }}>
                  {fmt(r, 2)}
                </text>
              </g>
            ))}
            {pts.map((p, i) => (
              <g key={'g' + i}>
                {t > 0.02 && <line x1={s.x(p.x)} x2={s.x(p.x)} y1={s.y(0)} y2={s.y(t * p.x * p.x)} stroke="var(--ink-4)" strokeDasharray="2 3" />}
                {t > 0.02 && <circle cx={s.x(p.x)} cy={s.y(0)} r={3} fill="none" stroke={p.c > 0 ? 'var(--ca)' : 'var(--cb)'} />}
              </g>
            ))}
            {fit.sv.map((i) => (
              <circle key={'sv' + i} cx={s.x(pts[i].x)} cy={s.y(t * pts[i].x ** 2)} r={11} fill="none" stroke="var(--ink)" strokeWidth={1.3} />
            ))}
            {pts.map((p, i) => (
              <Handle
                key={i}
                s={s}
                x={p.x}
                y={t * p.x * p.x}
                r={5.5}
                color={p.c > 0 ? 'var(--ca)' : 'var(--cb)'}
                shape={p.c > 0 ? 'circle' : 'square'}
                label={`${p.c > 0 ? 'Red' : 'Blue'} point at x = ${p.x}`}
                onMove={(x) => set((o) => ({ ...o, pts: o.pts.map((q: { x: number; c: number }, j: number) => (j === i ? { ...q, x: +Math.max(-3.1, Math.min(3.1, x)).toFixed(2) } : q)) }))}
              />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MarginFigure />
    <KernelFigure />
  </>
)

export default function Svm() {
  return (
    <>
      <Question>Infinitely many lines separate two clean classes. Which one should a classifier pick, and how can a method that only draws straight lines handle data no straight line can split?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Picture the <Term t="boundary">decision boundary</Term> as the centre line of a street, with red points on one side and blue on the other. A line that grazes a point leaves no room
          for error: a new point a hair away lands on the wrong side. So pick the line whose street is as <em>wide</em> as possible. The width of that street is the <em>margin</em>.
        </p>
        <p>
          The widest street is pinned by the few points touching its edges. These are the <strong>support vectors</strong>. Every other point could move anywhere outside the street on its own side, or
          vanish, and the line would stay put. That makes the method depend on a handful of hard cases near the border, not on the bulk of easy points.
        </p>
      </Section>

      <Predict
        prompt="In Figure 1, drag an unringed point around (keep it on its own side and out of the violet band). What happens to the line?"
        answer={1}
        options={['It shifts a little toward the point', 'Nothing at all', 'It rotates to stay equally far from every point']}
        reveal="Only the ringed support vectors touch the street, so only they enter the solution. Now drag a ringed point: the street pivots and narrows or widens immediately."
      />
      <MarginFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Labels are <M>{'y_i \\in \\{+1, -1\\}'}</M> (red, blue). A line in the plane is <M>{'\\vw\\cdot\\vx + b = 0'}</M>, where <M>{'\\vw'}</M> is perpendicular to it and <M>b</M>{' '}
          shifts it. The score <M>{'f(\\vx) = \\vw\\cdot\\vx + b'}</M> is positive on the red side, so a point is classified correctly exactly when <M>{'y_i f(\\vx_i) > 0'}</M>.
        </p>
        <Steps
          rows={[
            ['\\text{dist}(\\vx, \\text{line}) = \\frac{|\\vw\\cdot\\vx + b|}{\\|\\vw\\|}', 'Project x onto the unit normal w/‖w‖ (the vectors lesson). The line sits at offset −b/‖w‖ along it.'],
            ['(\\vw, b) \\text{ and } (c\\vw, cb) \\text{ give the same line for } c > 0', 'Multiplying the equation w·x + b = 0 by c changes nothing, so we are free to fix the scale.'],
            ['\\min_i\\, y_i(\\vw\\cdot\\vx_i + b) = 1', 'Choose the scale so the closest points have |f| = 1. Every point then satisfies y_i f(x_i) ≥ 1.'],
            ['\\ce{\\text{margin}} = \\frac{1}{\\|\\vw\\|} + \\frac{1}{\\|\\vw\\|} = \\ce{\\frac{2}{\\|\\vw\\|}}', 'By the first row, the closest point on each side is 1/‖w‖ from the line.'],
            ['\\max\\ \\frac{2}{\\|\\vw\\|} \\iff \\min\\ \\tfrac12\\|\\vw\\|^2 \\ \\text{ subject to }\\ y_i(\\vw\\cdot\\vx_i + b) \\ge 1', 'A wider street means a shorter w. Squaring and halving gives a smooth bowl with the same minimum.'],
          ]}
        />
        <p>
          Read the last row aloud: find the shortest <M>{'\\vw'}</M> that still keeps every point on its own side, at least one unit of score away from the line. The violet arrows in
          Figure 1 are the resulting width <M>{'2/\\|\\vw\\|'}</M>.
        </p>
        <h3>Soft margin: when no clean street exists</h3>
        <p>
          Real data overlaps. Give each point a <em>slack</em> <M>{'\\cc{\\xi_i} \\ge 0'}</M>, the amount by which it may break its constraint, and charge for it:
        </p>
        <MB>{'\\min_{\\vw, b}\\ \\tfrac12\\|\\vw\\|^2 + \\ca{C}\\sum_{i=1}^n \\cc{\\xi_i}, \\qquad \\cc{\\xi_i} = \\max\\big(0,\\ 1 - y_i f(\\vx_i)\\big)'}</MB>
        <p>
          In words: keep the street wide, but pay <M>{'\\ca{C}'}</M> for every unit a point intrudes. The penalty <M>{'\\max(0, 1 - y f)'}</M> is the <strong>hinge loss</strong>: zero for points
          safely outside the street, rising linearly as they creep in or cross. So an SVM is hinge <Term t="loss">loss</Term> plus a penalty on <M>{'\\|\\vw\\|^2'}</M>, where logistic regression
          uses log loss.
        </p>
        <p>
          Switch on the misplaced red point in Figure 1. With <M>{'C = 100'}</M> the SVM bends over backwards to keep it on the red side and the street shrinks to about half its width. Slide{' '}
          <M>C</M> down toward 0.3: the street reopens and the SVM accepts one misclassified point, plus a few that intrude into the street.
        </p>
        <Deeper title="Why only support vectors matter: the dual">
          <p>
            Solving the constrained problem with Lagrange multipliers <M>{'\\alpha_i \\ge 0'}</M> (one per constraint) shows that the optimal weights are a weighted sum of training points:
          </p>
          <MB>{'\\vw = \\sum_{i=1}^n \\alpha_i\\, y_i\\, \\vx_i, \\qquad 0 \\le \\alpha_i \\le C, \\qquad \\sum_i \\alpha_i y_i = 0'}</MB>
          <p>
            <M>{'\\alpha_i = 0'}</M> for every point strictly outside the street, so those points drop out of <M>{'\\vw'}</M> entirely. Points with <M>{'0 < \\alpha_i < C'}</M> sit exactly on the edge; points
            inside or across have <M>{'\\alpha_i = C'}</M>. The multipliers maximize <M>{'\\sum_i \\alpha_i - \\tfrac12\\sum_{i,j}\\alpha_i\\alpha_j y_i y_j\\,(\\vx_i\\cdot\\vx_j)'}</M>. Lemma's solver
            (SMO, sequential minimal optimization) repeatedly picks the two multipliers that most violate the optimality conditions and solves for that pair exactly. Its tests check that the two
            objectives agree at the end.
          </p>
        </Deeper>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            One red point at <M>{'(1, 1)'}</M>, one blue at <M>{'(-1, -1)'}</M>.
          </p>
          <ol>
            <li>By symmetry the best line is perpendicular to the segment joining them and passes through the midpoint, the origin. So <M>{'\\vw = k(1, 1)'}</M> and <M>{'b = 0'}</M>.</li>
            <li>
              Both points are support vectors, so <M>{'f(1,1) = 1'}</M>: <M>{'k + k = 1'}</M>, giving <M>{'\\vw = (0.5, 0.5)'}</M>.
            </li>
            <li>
              <M>{'\\|\\vw\\| = \\sqrt{0.25 + 0.25} \\approx 0.707'}</M>, so the margin is <M>{'2/0.707 \\approx 2.83'}</M>, exactly the distance <M>{'\\sqrt{8}'}</M> between the points.
            </li>
            <li>
              Dual check: <M>{'\\vw = \\alpha_1(1,1) - \\alpha_2(-1,-1)'}</M> with <M>{'\\alpha_1 = \\alpha_2 = 0.25'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Choose “Two points” in Figure 1 and compare the live equation and the margin readout.</p>
        </Worked>
      </Section>

      <Section id="kernels" no="§4" title="The kernel trick">
        <p>
          Some data has no separating line at all. In Figure 2 the blue points sit in the middle of the number line and the red ones on both sides: any single threshold gets several wrong.
          The trick is to add a feature. Map each <M>x</M> to <M>{'\\phi(x) = (x, x^2)'}</M>, a point on a parabola. Now the outer points are high and the inner points low, and a straight line
          can pass between them.
        </p>
        <KernelFigure no="2" />
        <p>
          A line in the lifted plane, <M>{'w_1 x + w_2 x^2 + b = 0'}</M>, is a quadratic equation in the original <M>x</M>. It has two roots, so back on the number line the boundary is two cut
          points: a straight boundary in the lifted space is a curved one in the original space.
        </p>
        <p>
          The dual above only ever uses training points through dot products <M>{'\\vx_i\\cdot\\vx_j'}</M>, and predictions do too. So we can replace every dot product by a{' '}
          <strong>kernel</strong>, a function that equals a dot product in some lifted space:
        </p>
        <MB>{'K(x, z) = \\phi(x)\\cdot\\phi(z) = xz + x^2 z^2'}</MB>
        <p>
          In words: compute the similarity of two raw inputs directly, without ever building <M>{'\\phi'}</M>. This matters when <M>{'\\phi'}</M> is huge. The popular RBF kernel{' '}
          <M>{'K(\\vx, \\mathbf z) = e^{-\\gamma\\|\\vx - \\mathbf z\\|^2}'}</M> corresponds to infinitely many features, yet each evaluation costs one distance. Lemma's tests confirm that the SVM
          trained with <M>{'K(x, z) = xz + x^2z^2'}</M> on raw <M>x</M> makes the same decisions as the linear SVM on lifted points.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>SVMs</strong>, linear for text and with kernels elsewhere, were among the leading classifiers for text, images and bioinformatics before deep learning. In scikit-learn, <code>SVC(kernel='rbf', C=…, gamma=…)</code> exposes
            exactly the knobs of this lesson.
          </p>
          <p>
            <strong>Hinge loss lives on</strong> in linear classifiers trained by gradient descent (<code>SGDClassifier(loss='hinge')</code>) and in margin-based losses for ranking and embeddings.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Kernels are similarity functions.</strong> The same idea powers Gaussian processes, where a kernel says how strongly two inputs’ outputs are correlated.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading the margin as 1/‖w‖.</strong> That is the distance from the line to one edge. The full street is <M>{'2/\\|\\vw\\|'}</M> wide.
            </>,
            <>
              <strong>Getting C backwards.</strong> Large <M>C</M> punishes violations hard (narrow street, tries to fit every point); small <M>C</M> tolerates them (wide street, smoother). It is the inverse
              of a regularization strength.
            </>,
            <>
              <strong>Forgetting to scale features.</strong> Distances drive the margin. A feature measured in thousands dominates one measured in fractions; standardize first.
            </>,
            <>
              <strong>Treating <M>{'f(\\vx)'}</M> as a probability.</strong> The SVM score is a signed distance-like number, not calibrated. Probabilities need an extra calibration step.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="margin"
          prompt={<>An SVM ends with <M>{'\\vw = (3, 4)'}</M>. How wide is its street?</>}
          answer={0.4}
          tol={0.001}
          hint="Margin = 2/‖w‖. First find ‖w‖ with Pythagoras."
          solution={<M>{'\\|\\vw\\| = \\sqrt{9 + 16} = 5,\\quad 2/5 = 0.4'}</M>}
        />
        <NumQ
          id="hinge"
          prompt={<>A red point (<M>{'y = +1'}</M>) has score <M>{'f(\\vx) = 0.3'}</M>. What is its hinge loss?</>}
          answer={0.7}
          tol={0.001}
          hint="max(0, 1 − y·f)."
          solution={<><M>{'\\max(0, 1 - 0.3) = 0.7'}</M>. It is on the correct side but inside the street, so it still pays.</>}
        />
        <MCQ
          id="nonsv"
          prompt="You delete a training point that is not a support vector and retrain. What happens?"
          choices={[
            { t: 'The line moves slightly', why: 'Its multiplier α was 0, so it contributed nothing to w or b.' },
            { t: 'Nothing changes', ok: true, why: 'Only points with α > 0 (on or inside the street) appear in w = Σ αᵢ yᵢ xᵢ. Removing any other point leaves the optimum unchanged.' },
            { t: 'The margin necessarily widens', why: 'The street was pinned by the support vectors, which are all still there.' },
          ]}
        />
        <MCQ
          id="bigc"
          prompt="One red point sits deep among the blue ones. What does raising C from 0.1 to 100 do?"
          choices={[
            { t: 'Widens the street and ignores the point', why: 'That is what small C does. Large C makes each violation expensive.' },
            { t: 'Narrows the street to reduce that violation', ok: true, why: 'With violations costly, the solver trades margin width for fewer and smaller slacks, which is what Figure 1 shows with the misplaced point.' },
            { t: 'No effect: C only matters for kernels', why: 'C sets the slack penalty in every soft-margin SVM, linear or kernel.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        SVMs cut the space with one carefully placed line, or a curve via a kernel. Decision trees take the opposite approach: many simple axis-aligned cuts, each chosen to make the groups purer.
      </Callout>
    </>
  )
}
