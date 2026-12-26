import { useMemo, useState } from 'react'
import { eigSym2, type Vec } from '../math/linalg'
import { NSURFS, TFNS, gdStep, model2, newtonStep, taylor, terms } from '../math/taylor'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { contours, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const tag = (c: string) => ({ font: 'italic 600 13px var(--serif)', fill: c, paintOrder: 'stroke' as const, stroke: 'var(--sheet)', strokeWidth: 3 })
const sub = (n: number) => String(n).replace(/\d/g, (d) => '₀₁₂₃₄₅₆₇₈₉'[+d])

/* ---------- Waterfall: each term's contribution at the probe point ---------- */
function Waterfall({ t, n, frac, fx }: { t: number[]; n: number; frac: number; fx: number }) {
  const sums = t.reduce<number[]>((acc, v) => [...acc, (acc[acc.length - 1] ?? 0) + v], [])
  const shown = sums.slice(0, Math.min(t.length, n + 2))
  let lo = Math.min(0, fx, ...shown)
  let hi = Math.max(0, fx, ...shown)
  const span = Math.max(hi - lo, 0.2)
  lo -= span * 0.08
  hi += span * 0.08
  const [W, X0, X1, RH, T] = [248, 34, 196, 19, 18]
  const sx = (v: number) => X0 + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (X1 - X0)
  const H = T + t.length * RH + 4
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Term contributions; running total ${fmt(sums[n], 3)} against f(x) = ${fmt(fx, 3)}`} style={{ display: 'block' }}>
      <line x1={sx(0)} x2={sx(0)} y1={T - 4} y2={H} stroke="var(--rule)" />
      <line x1={sx(fx)} x2={sx(fx)} y1={T - 4} y2={H} stroke="var(--ink)" strokeWidth={1.2} />
      <text x={sx(fx)} y={10} textAnchor="middle" style={{ font: '500 10.5px var(--sans)', fill: 'var(--ink-2)' }}>
        true f(x)
      </text>
      {t.map((v, k) => {
        const a = k ? sums[k - 1] : 0
        const b = sums[k]
        const y = T + k * RH
        const on = k <= n ? 1 : k === n + 1 ? frac : 0
        const x1 = Math.min(sx(a), sx(b))
        const w = Math.max(1.5, Math.abs(sx(b) - sx(a)))
        return (
          <g key={k}>
            <text x={0} y={y + 13} style={{ font: '500 10.5px var(--mono)', fill: on > 0.5 ? 'var(--ink-2)' : 'var(--ink-4)' }}>
              k={k}
            </text>
            <rect x={x1} y={y + 3} width={w} height={RH - 7} rx={2} fill="none" stroke="var(--ink-4)" strokeDasharray="2 2" strokeOpacity={1 - on} />
            <rect x={x1} y={y + 3} width={w} height={RH - 7} rx={2} fill="var(--cd)" fillOpacity={0.85 * on} />
            {k < t.length - 1 && <line x1={sx(b)} x2={sx(b)} y1={y + RH - 4} y2={y + RH + 3} stroke="var(--ink-4)" />}
            <text x={W} y={y + 13} textAnchor="end" style={{ font: '500 10.5px var(--mono)', fill: on > 0.5 ? 'var(--ink)' : 'var(--ink-4)' }}>
              {(v >= 0 ? '+' : '−') + fmt(Math.abs(v), 3)}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

/* ---------- Figure 1: a Taylor polynomial hugging a function ---------- */
export function TaylorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('taylor1', { fn: 'sin', a: 0, n: 3, x: 2 })
  const [playing, setPlaying] = useState(false)
  const F = TFNS.find((f) => f.id === st.fn) ?? TFNS[0]
  const [ga, gn] = useGlide([st.a, st.n], 0.5, 520)
  const P = taylor(F, ga, gn)
  const N = Math.floor(gn + 1e-9)
  const [x0, x1, y0, y1] = F.dom
  const lo = Math.max(x0, -0.995)
  const band = useMemo(() => {
    const xs = Array.from({ length: 241 }, (_, i) => lo + ((x1 - lo) * i) / 240)
    const m = (y1 - y0) * 0.6
    const cl = (v: number) => Math.max(y0 - m, Math.min(y1 + m, v))
    return [...xs.map((x) => [x, cl(F.f(x))]), ...xs.reverse().map((x) => [x, cl(P(x))])]
  }, [F, ga, gn, lo, x1, y0, y1]) // eslint-disable-line react-hooks/exhaustive-deps
  const all = terms(F, st.a, 6, st.x)
  const fx = F.f(st.x)
  const px = taylor(F, st.a, st.n)(st.x)
  useLoop(() => set((q) => (q.n >= 6 ? (setPlaying(false), q) : { ...q, n: q.n + 1 })), playing, 1.1)
  return (
    <Figure
      no={no}
      title="A polynomial that copies a function near one point"
      actions={<Seg value={st.fn} label="Function" options={TFNS.map((f) => ({ v: f.id, l: f.label }))} onChange={(fn) => (setPlaying(false), set((q) => ({ ...q, fn, a: TFNS.find((f) => f.id === fn)!.a0, x: TFNS.find((f) => f.id === fn)!.x0 })))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`P_{${st.n}}(\\cb{x}) = \\sum_{k=0}^{${st.n}} \\frac{f^{(k)}(\\ca{a})}{k!}(\\cb{x}-\\ca{a})^k`, true) }} />
          <Waterfall t={all} n={N} frac={gn - N} fx={fx} />
          <Readout
            rows={[
              [<Key c="cd" name="Polynomial value">{`P_{${st.n}}(x)`}</Key>, fmt(px, 4)],
              [<>True value <M>{'f(x)'}</M></>, fmt(fx, 4)],
              [<Key c="ce">{'\\text{error}'}</Key>, fmt(fx - px, 4)],
            ]}
          />
          <Slider label="\text{order } n" value={st.n} min={0} max={6} step={1} digits={0} color="var(--cd)" onChange={(n) => set((q) => ({ ...q, n: Math.round(n) }))} />
          <Slider label="a\ \text{(point we copy at)}" value={st.a} min={F.aRange[0]} max={F.aRange[1]} color="var(--ca)" onChange={(a) => set((q) => ({ ...q, a }))} />
          <Slider label="x\ \text{(where we test it)}" value={st.x} min={Math.max(x0, -0.95)} max={x1} color="var(--cb)" onChange={(x) => set((q) => ({ ...q, x }))} />
          <div className="hint">{F.note}</div>
        </>
      }
      foot={
        <PlayBar
          playing={playing}
          onPlay={(v) => (v && st.n >= 6 && set((q) => ({ ...q, n: 0 })), setPlaying(v))}
          onStep={() => set((q) => ({ ...q, n: Math.min(6, q.n + 1) }))}
          stepLabel="Add a term"
          onReset={() => (setPlaying(false), reset())}
          counter={`order n = ${st.n}`}
        />
      }
    >
      <Plot dom={F.dom} aspect={1.45} maxH={440} label="Function, Taylor polynomial and the error between them" xlabel="x" ylabel="y">
        {(s) => (
          <>
            <path d={pathOf(s, band) + 'Z'} fill="color-mix(in oklab, var(--ce) 14%, transparent)" stroke="none" />
            <line x1={s.x(ga)} x2={s.x(ga)} y1={s.y(y0)} y2={s.y(y1)} stroke="var(--ca)" strokeOpacity={0.35} strokeDasharray="3 4" />
            <path d={fnPath(s, (x) => (x > lo - 1e-9 ? F.f(x) : NaN), 360)} fill="none" stroke="var(--ink)" strokeWidth={2.2} />
            <path d={fnPath(s, P, 360)} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
            <line x1={s.x(st.x)} x2={s.x(st.x)} y1={s.y(fx)} y2={s.y(Math.max(y0, Math.min(y1, P(st.x))))} stroke="var(--ce)" strokeWidth={3} strokeLinecap="round" />
            <text x={s.x(st.x) + 9} y={s.y(Math.max(y0, Math.min(y1, P(st.x)))) + 4} style={tag('var(--cd)')}>
              P{sub(st.n)}
            </text>
            <text x={s.x(st.x) - 9} y={s.y(fx) + 4} textAnchor="end" style={tag('var(--ink)')}>
              f
            </text>
            <Handle s={s} x={st.x} y={fx} color="var(--cb)" shape="diamond" r={6} label="Probe point x" onMove={(x) => set((q) => ({ ...q, x: +Math.max(lo, Math.min(x1, x)).toFixed(2) }))} />
            <Handle s={s} x={ga} y={F.f(ga)} color="var(--ca)" label="Expansion point a" onMove={(x) => set((q) => ({ ...q, a: +Math.max(F.aRange[0], Math.min(F.aRange[1], x)).toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: Newton's step versus a gradient step ---------- */
export function NewtonFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('taylor2', { surf: 'quad', p: [-2.5, 1.2], lr: 0.1 })
  const S = NSURFS.find((x) => x.id === st.surf) ?? NSURFS[0]
  const [paths, setPaths] = useState<{ gd: Vec[]; nt: Vec[] }>({ gd: [st.p], nt: [st.p] })
  const [playing, setPlaying] = useState(false)
  const restart = (p: Vec) => (setPlaying(false), setPaths({ gd: [p], nt: [p] }))
  const gdP = paths.gd[paths.gd.length - 1]
  const ntP = paths.nt[paths.nt.length - 1]
  const k = paths.gd.length - 1
  const step = () =>
    setPaths((ps) => {
      if (ps.gd.length > 30) return setPlaying(false), ps
      const a = ps.gd[ps.gd.length - 1]
      const b = ps.nt[ps.nt.length - 1]
      const na = gdStep(S, a, st.lr)
      const nb = newtonStep(S, b) ?? b
      return { gd: [...ps.gd, na.every((v) => isFinite(v) && Math.abs(v) < 1e6) ? na : a], nt: [...ps.nt, nb] }
    })
  useLoop(step, playing, 2.5)
  const iso = useMemo(() => contours((x, y) => S.f([x, y]), S.dom, S.levels, 90), [S])
  const q = model2(S, ntP)
  const isoQ = contours((x, y) => q([x, y]), S.dom, S.levels, 60)
  const ntNext = newtonStep(S, ntP)
  const gdNext = gdStep(S, gdP, st.lr)
  const gN = S.grad(ntP)
  const gG = S.grad(gdP)
  const eig = eigSym2(S.hess(ntP)).values
  const eigG = eigSym2(S.hess(gdP)).values
  const vec = (v: number[]) => `(${fmt(v[0])},\\ ${fmt(v[1])})`
  const lmax = Math.max(...eigG)
  return (
    <Figure
      no={no}
      title="Newton's step jumps to the bottom of the model bowl"
      actions={
        <>
          <Seg value={st.surf} label="Surface" options={NSURFS.map((x) => ({ v: x.id, l: x.label }))} onChange={(surf) => (set((o) => ({ ...o, surf, p: NSURFS.find((x) => x.id === surf)!.start })), restart(NSURFS.find((x) => x.id === surf)!.start))} />
          <button className="btn ghost" onClick={() => (reset(), restart(NSURFS[0].start))} aria-label="Reset">
            <Icon name="reset" size={13} /> Reset
          </button>
        </>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f = ${S.tex}`, true) }} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned} \\ce{\\text{Newton}}:&\\ -H^{-1}\\nabla f = ${ntNext ? vec([ntNext[0] - ntP[0], ntNext[1] - ntP[1]]) : '\\text{undefined}'} \\\\ \\cc{\\text{Gradient}}:&\\ -\\eta\\,\\nabla f = ${vec([-st.lr * gG[0], -st.lr * gG[1]])} \\end{aligned}`,
                true,
              ),
            }}
          />
          <Slider label="\eta\ \text{(gradient step size)}" value={st.lr} min={0.01} max={0.3} log digits={3} color="var(--cc)" onChange={(lr) => (set((o) => ({ ...o, lr })), restart(st.p))} />
          <Readout
            rows={[
              [<Key c="ce">{'f\\text{ (Newton)}'}</Key>, fmt(S.f(ntP), 4)],
              [<Key c="cc">{'f\\text{ (gradient)}'}</Key>, fmt(S.f(gdP), 4)],
              [<M>{'\\|\\nabla f\\|\\text{ (Newton)}'}</M>, fmt(Math.hypot(gN[0], gN[1]), 4)],
              [<M>{'\\lambda(H)\\text{ at Newton point}'}</M>, `${fmt(eig[0])}, ${fmt(eig[1])}`],
            ]}
          />
          <div className="hint">
            {st.lr > 2 / lmax
              ? `η is above 2/λmax = ${fmt(2 / lmax, 3)} for the steep direction, so gradient steps overshoot across the valley and bounce.`
              : eig[1] < 0
                ? 'The model at the Newton point is a saddle (one negative eigenvalue). Newton heads for the model saddle, not for a minimum.'
                : S.note}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => restart(st.p)} counter={`step ${k}`} />}
    >
      <Plot dom={S.dom} equal maxH={440} label="Contours, the quadratic model, and the two methods' paths" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.5} strokeWidth={1} />
            ))}
            {isoQ.map((c, i) => (
              <path key={'q' + i} d={segPath(s, c.segs)} fill="none" stroke="var(--ce)" strokeOpacity={0.75} strokeWidth={1.2} strokeDasharray="4 3" />
            ))}
            <path d={pathOf(s, paths.gd)} fill="none" stroke="var(--cc)" strokeWidth={1.8} />
            {paths.gd.slice(1).map((p, i) => (
              <circle key={'g' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={3} fill="var(--cc)" />
            ))}
            <path d={pathOf(s, paths.nt)} fill="none" stroke="var(--ce)" strokeWidth={1.8} />
            {paths.nt.slice(1).map((p, i) => (
              <circle key={'n' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={3.4} fill="var(--ce)" />
            ))}
            {!playing && <Arrow s={s} from={gdP} to={gdNext} color="var(--cc)" width={2} dash="4 3" />}
            {!playing && ntNext && <Arrow s={s} from={ntP} to={ntNext} color="var(--ce)" width={2} dash="4 3" />}
            {ntNext && (
              <g stroke="var(--ce)" strokeWidth={2}>
                <line x1={s.x(ntNext[0]) - 5} y1={s.y(ntNext[1]) - 5} x2={s.x(ntNext[0]) + 5} y2={s.y(ntNext[1]) + 5} />
                <line x1={s.x(ntNext[0]) - 5} y1={s.y(ntNext[1]) + 5} x2={s.x(ntNext[0]) + 5} y2={s.y(ntNext[1]) - 5} />
              </g>
            )}
            {k === 0 && (
              <>
                <text x={s.x(gdNext[0]) + 8} y={s.y(gdNext[1]) + 14} style={tag('var(--cc)')}>
                  gradient step
                </text>
                {ntNext && (
                  <text x={s.x(ntNext[0]) + 8} y={s.y(ntNext[1]) - 8} style={tag('var(--ce)')}>
                    {eig[1] < 0 ? "model's saddle" : "model's bottom"}
                  </text>
                )}
              </>
            )}
            <Handle s={s} x={st.p[0]} y={st.p[1]} color="var(--ca)" label="Starting point" onMove={(x, y) => (set((o) => ({ ...o, p: [+x.toFixed(2), +y.toFixed(2)] })), restart([+x.toFixed(2), +y.toFixed(2)]))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <TaylorFigure />
    <NewtonFigure />
  </>
)

export default function Taylor() {
  return (
    <>
      <Question>You can see a loss function only through a keyhole: its value, slope and curvature at one point. How well does that predict it nearby, and how big a step should you take?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Zoom in on a smooth curve and it looks like a straight line: that is the first <Term t="derivative">derivative</Term>, matching the curve's height and slope. Zoom out a little and the
          line peels away, because the curve bends. Add a parabola term that matches the bend too, and the copy hugs the curve for longer.
        </p>
        <p>
          Keep going. Each new term matches one more derivative at the point <M>{'\\ca{a}'}</M>, and the copy, a polynomial, stays faithful over a wider window. That polynomial is the Taylor
          polynomial. Press Play below to add terms one at a time, and watch the violet error band retreat.
        </p>
      </Section>

      <Predict
        prompt="With sin x centred at a = 0, the order goes from 1 to 3 to 5. Where does the green polynomial improve?"
        answer={1}
        why="The copy is built to match at a. Each extra term matches more of the bend there, so the good region grows outward from a. Far away, the polynomial still runs off."
        options={['Everywhere at once', 'In a window around a that widens', 'Only exactly at a']}
        reveal="Watch where the violet error band is thin, and where the green curve still flies off."
      />
      <TaylorFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <MB>{'\\cd{P_n(x)} = \\sum_{k=0}^{n} \\frac{f^{(k)}(\\ca{a})}{k!}\\,(\\cb{x} - \\ca{a})^k = f(\\ca a) + f\'(\\ca a)(\\cb x-\\ca a) + \\frac{f\'\'(\\ca a)}{2}(\\cb x-\\ca a)^2 + \\dots'}</MB>
        <p>
          Read it as: start from the height at <M>{'\\ca{a}'}</M>, add slope times distance, add half the curvature times distance squared, and so on. Here <M>{'f^{(k)}(a)'}</M> is the{' '}
          <M>k</M>-th derivative at <M>a</M> (with <M>{'f^{(0)} = f'}</M>), and <M>{'k! = 1\\cdot 2\\cdots k'}</M> is “k factorial”, with <M>{'0! = 1'}</M>. The green bars in the figure are these
          terms evaluated at <M>{'\\cb{x}'}</M>, stacked into a running total.
        </p>
        <p>
          How big is the error? For a smooth <M>f</M> it behaves like the first nonzero term you left out, which is usually the one with <M>{'(x-a)^{n+1}'}</M>. So halving the distance to <M>a</M> divides the error of{' '}
          <M>{'P_n'}</M> by about <M>{'2^{n+1}'}</M>. Close to <M>a</M>, higher order wins fast; far away, the powers grow and the polynomial can fly off.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Approximate <M>{'e^{0.5}'}</M> with <M>{'a = 0'}</M> and <M>{'n = 2'}</M>. Every derivative of <M>{'e^x'}</M> is <M>{'e^x'}</M>, which is 1 at 0.
          </p>
          <ol>
            <li>
              Terms: <M>{'\\frac{1}{0!}(0.5)^0 = 1'}</M>, <M>{'\\frac{1}{1!}(0.5)^1 = 0.5'}</M>, <M>{'\\frac{1}{2!}(0.5)^2 = 0.125'}</M>.
            </li>
            <li>
              Sum: <M>{'P_2(0.5) = 1.625'}</M>. True value: <M>{'e^{0.5} \\approx 1.6487'}</M>. Error: <M>{'0.0237'}</M>.
            </li>
            <li>
              The next term would be <M>{'\\frac{(0.5)^3}{3!} \\approx 0.0208'}</M>, close to the actual error, as promised.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Choose eˣ, set n = 2 and x = 0.5. The first three bars read +1.000, +0.500, +0.125.</p>
        </Worked>
        <p>Why those coefficients? Demand that the polynomial copies every derivative of f at a, one at a time:</p>
        <Steps
          rows={[
            ['P(x) = c_0 + c_1(x-a) + c_2(x-a)^2 + c_3(x-a)^3 + \\dots', 'Any polynomial can be written in powers of (x − a).'],
            ['P(a) = c_0 \\;\\Rightarrow\\; c_0 = f(a)', 'At x = a every term with a factor (x − a) vanishes.'],
            ["P'(x) = c_1 + 2c_2(x-a) + 3c_3(x-a)^2 + \\dots \\;\\Rightarrow\\; c_1 = f'(a)", 'Differentiate with the power rule, then set x = a.'],
            ["P''(a) = 2c_2 \\;\\Rightarrow\\; c_2 = \\tfrac{f''(a)}{2}", 'Differentiate again: the (x − a)² term leaves 2·c₂.'],
            ['P^{(k)}(a) = k!\\,c_k \\;\\Rightarrow\\; c_k = \\tfrac{f^{(k)}(a)}{k!}', 'Differentiating (x − a)^k k times leaves k·(k − 1)···1 = k!. That is where the factorial comes from.'],
          ]}
        />
        <Deeper title="When more terms make things worse">
          <p>
            Choose ln(1 + x) with a = 0 and move x past 1. Raising n far enough now <em>widens</em> the error: the series only converges within distance 1 + a of a, because the function blows up at x = −1. The
            sigmoid has a similar hidden limit at distance π from 0 (it comes from complex numbers where its denominator is zero). Taylor polynomials are local tools.
          </p>
        </Deeper>
      </Section>

      <Section id="newton" no="§4" title="Curvature decides the step">
        <p>
          In many dimensions the second-order Taylor model of a loss <M>f</M> near a point <M>{'\\mathbf p'}</M> uses the <Term t="gradient">gradient</Term> and the Hessian <M>H</M> (the matrix of
          second derivatives):
        </p>
        <MB>{'f(\\mathbf p + \\mathbf d) \\approx f(\\mathbf p) + \\cc{\\nabla f}\\cdot\\mathbf d + \\tfrac12\\,\\mathbf d^\\top H\\,\\mathbf d'}</MB>
        <p>
          In words: height, plus slope times step, plus half the curvature times step squared. If <M>H</M> curves up in every direction, this model is a bowl, and we can jump straight to its bottom.
          That jump is Newton's method:
        </p>
        <Steps
          rows={[
            ['\\nabla_{\\mathbf d}\\Big[f + \\nabla f\\cdot\\mathbf d + \\tfrac12\\mathbf d^\\top H\\mathbf d\\Big] = \\nabla f + H\\mathbf d', 'Gradient of the model with respect to the step d (H is symmetric).'],
            ['\\nabla f + H\\mathbf d = \\mathbf 0', 'At the bottom of the bowl the model is flat.'],
            ['\\ce{\\mathbf d = -H^{-1}\\nabla f}', 'Solve for d. Compare the gradient step, d = −η∇f.'],
            ["\\text{1D: } d = -\\frac{f'(x)}{f''(x)}", 'With one variable, Newton is a gradient step with learning rate 1/f″: steep curvature, small step.'],
          ]}
        />
        <NewtonFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>
            Default Quadratic, start <M>{'(-2.5, 1.2)'}</M>. Gradient: <M>{'(x + 0.6y,\\ 0.6x + 8y) = (-1.78,\\ 8.1)'}</M>. A gradient step with <M>{'\\eta = 0.1'}</M> moves by{' '}
            <M>{'(0.178, -0.81)'}</M> to <M>{'(-2.322, 0.39)'}</M>: mostly across the narrow valley, because the steep direction dominates the gradient. Newton divides by the curvature in each direction
            and lands on the minimum <M>{'(0, 0)'}</M> in one step, because this <M>f</M> is exactly its own quadratic model.
          </p>
        </Worked>
        <p>
          Newton is not magic. It seeks a point where the model is flat, which could be a model saddle or peak. Try the Saddle trap: started near <M>{'y = 0'}</M>, the Hessian has a negative
          eigenvalue and Newton walks into the <Term t="saddle">saddle</Term> at the origin, while gradient descent slides away to a real minimum.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>The learning rate is an inverse curvature.</strong> Gradient descent is stable only while <M>{'\\eta < 2/\\lambda_{\\max}'}</M>, where <M>{'\\lambda_{\\max}'}</M> is the largest
            Hessian eigenvalue. Learning-rate warm-up and schedules are ways of living with curvature you cannot compute.
          </p>
          <p>
            <strong>Large models need cheap substitutes for the Hessian.</strong> A full Hessian for a million weights has <M>{'10^{12}'}</M> entries. RMSProp and Adam divide each coordinate's step by a running
            size of its gradient, a cheap way to rescale each coordinate without measuring <M>H</M>; L-BFGS builds a low-rank approximation.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Local polynomial approximations are everywhere.</strong> <M>{'\\ln(1+x) \\approx x'}</M> for small <M>x</M>, <M>{'\\sigma(x) \\approx \\tfrac12 + \\tfrac x4'}</M> near 0, and
            <M>{'e^x \\approx 1 + x'}</M> for small <M>x</M> are all first-order Taylor polynomials.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting the factorial.</strong> The coefficient is <M>{'f^{(k)}(a)/k!'}</M>, not <M>{'f^{(k)}(a)'}</M>. Without it, high-order terms are wildly too big.
            </>,
            <>
              <strong>Trusting the polynomial far from a.</strong> Accuracy is local. The error grows like <M>{'(x-a)^{n+1}'}</M>, and for some functions extra terms make distant points worse.
            </>,
            <>
              <strong>Mixing up a and x.</strong> <M>a</M> is fixed (where derivatives are measured); <M>x</M> is where you evaluate. Derivatives are never taken at <M>x</M>.
            </>,
            <>
              <strong>Assuming Newton always goes downhill.</strong> It goes to where the quadratic model is flat. With a non-positive-definite Hessian that can be a saddle or a maximum.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="cos2"
          prompt={
            <>
              The order-2 Taylor polynomial of <M>{'\\cos x'}</M> at <M>{'a = 0'}</M> is <M>{'1 - x^2/2'}</M>. What does it give at <M>{'x = 0.5'}</M>?
            </>
          }
          answer={0.875}
          tol={0.001}
          hint="Square 0.5, halve it, subtract from 1."
          solution={
            <>
              <M>{'1 - 0.25/2 = 0.875'}</M>. The true <M>{'\\cos 0.5 \\approx 0.8776'}</M>.
            </>
          }
        />
        <NumQ
          id="newton1d"
          prompt={
            <>
              Take one Newton step on <M>{'f(x) = x^2 - 4x'}</M> starting from <M>{'x = 0'}</M>. Where do you land?
            </>
          }
          answer={2}
          tol={0}
          hint="f′(0) = −4 and f″ = 2. The step is −f′/f″."
          solution={
            <>
              <M>{'x_1 = 0 - (-4)/2 = 2'}</M>, which is the exact minimum, since <M>f</M> is a parabola.
            </>
          }
        />
        <MCQ
          id="halve"
          prompt="An order-2 Taylor polynomial has error about 0.008 at distance 0.4 from a. Roughly what is the error at distance 0.2?"
          choices={[
            { t: 'About 0.004', why: 'That assumes the error is proportional to the distance. For order 2 it scales like distance cubed.' },
            { t: 'About 0.001', ok: true, why: 'The error behaves like (x − a)³. Halving the distance divides it by 2³ = 8.' },
            { t: 'About 0.002', why: 'That is a factor of 4, the order-1 rule (distance squared). Order 2 leaves a cubic error.' },
          ]}
        />
        <MCQ
          id="newton-saddle"
          prompt="At the current point the Hessian has eigenvalues 3 and −1. What does a pure Newton step do?"
          choices={[
            { t: 'Moves to the minimum of the quadratic model', why: 'With one negative eigenvalue the model has no minimum: it is a saddle.' },
            { t: 'Moves to the stationary point of the model, which is a saddle', ok: true, why: 'Newton solves ∇f + Hd = 0 whatever the signs, so it heads for the model saddle. Practical methods add damping or fix negative curvature.' },
            { t: 'Stays put, because H cannot be inverted', why: 'Eigenvalues 3 and −1 are both nonzero, so H is invertible.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every method here needed derivatives: gradients, Hessians, Taylor coefficients. The autodiff lesson shows how frameworks compute exact derivatives of huge expressions mechanically, by running the chain rule
        over a computational graph.
      </Callout>
    </>
  )
}
