import { useState } from 'react'
import { BASES, lineThrough, mapPoint, staged, transform, type BaseKey, type Pt, type TP } from '../math/graphs'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, tex } from '../ui/Tex'

const n2 = (v: number) => String(+v.toFixed(2)).replace(/^-0$/, '0')
const pm = (v: number) => (v < 0 ? `- ${n2(-v)}` : `+ ${n2(v)}`)
const LAB = (c: string, size = 12.5) => ({ font: `600 ${size}px var(--mono)`, fill: c })
const coef = (m: number) => (m === 1 ? '' : m === -1 ? '-' : n2(m))
const lineTex = (m: number, c: number) => (m === 0 ? `y = ${n2(c)}` : `y = \\cc{${coef(m)}}x${c === 0 ? '' : ` \\cd{${pm(c)}}`}`)

/* ---------- Figure 1: slope from two points ---------- */
const PRE: Record<string, { p: Pt; q: Pt }> = {
  Rising: { p: [1, 1], q: [3, 5] },
  Gentle: { p: [-3, 0], q: [4, 2] },
  Falling: { p: [-2, 5], q: [2, -1] },
  Flat: { p: [-3, 2], q: [3, 2] },
  Vertical: { p: [2, -1], q: [2, 4] },
}
const snap = (v: number) => Math.round(v * 2) / 2

export function SlopeFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('graphs-fig1', { p: [1, 1] as Pt, q: [3, 5] as Pt, unit: false })
  const [px, py, qx, qy] = useGlide([...st.p, ...st.q], 0.6)
  const L = lineThrough(st.p, st.q)
  const gL = lineThrough([px, py], [qx, qy])
  const run = st.q[0] - st.p[0]
  const rise = st.q[1] - st.p[1]
  const mid = (a: number, b: number) => (a + b) / 2
  const hint = !L
    ? `The run is 0, and dividing by 0 is undefined. A vertical line has no slope; its equation is x = ${n2(st.p[0])}.`
    : L.m === 0
      ? 'Rise is 0, so the slope is 0: a flat line. Moving right never changes y.'
      : L.m > 0
        ? `Positive slope: the line climbs from left to right. Every step of 1 to the right climbs ${n2(L.m)}.`
        : `Negative slope: the line falls from left to right. Every step of 1 to the right drops ${n2(-L.m)}.`
  return (
    <Figure
      no={no}
      title="Slope is rise over run"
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
                `\\begin{aligned} m &= \\frac{\\ce{\\text{rise}}}{\\cb{\\text{run}}} = \\frac{\\ce{${n2(st.q[1])} ${pm(-st.p[1])}}}{\\cb{${n2(st.q[0])} ${pm(-st.p[0])}}} \\\\ &= \\frac{\\ce{${n2(rise)}}}{\\cb{${n2(run)}}} = ${L ? `\\cc{${n2(L.m)}}` : '\\text{undefined}'} \\\\ ${L ? lineTex(L.m, L.c) : `x &= ${n2(st.p[0])}`} \\end{aligned}`.replace('\\\\ y =', '\\\\ y &='),
                true,
              ),
            }}
          />
          <Readout
            rows={[
              ['Point P', `(${n2(st.p[0])}, ${n2(st.p[1])})`],
              ['Point Q', `(${n2(st.q[0])}, ${n2(st.q[1])})`],
              ['Intercept c (value at x = 0)', L ? n2(L.c) : 'none'],
            ]}
          />
          <div className="hint">{hint}</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRE).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRE[k] }))} />
          <Toggle checked={st.unit} onChange={(b) => set((s) => ({ ...s, unit: b }))}>
            One step right
          </Toggle>
        </>
      }
    >
      <Plot dom={[-5, 5, -3, 7]} equal maxH={430} label={`Line through P and Q with slope ${L ? n2(L.m) : 'undefined'}`} xlabel="x" ylabel="y">
        {(s) => (
          <>
            {gL ? (
              <line x1={s.x(-6)} y1={s.y(gL.m * -6 + gL.c)} x2={s.x(6)} y2={s.y(gL.m * 6 + gL.c)} stroke="var(--ink-2)" strokeWidth={1.5} />
            ) : (
              <line x1={s.x(px)} y1={s.y(-4)} x2={s.x(px)} y2={s.y(8)} stroke="var(--ink-2)" strokeWidth={1.5} />
            )}
            <line x1={s.x(px)} y1={s.y(py)} x2={s.x(qx)} y2={s.y(py)} stroke="var(--cb)" strokeWidth={2.5} />
            <line x1={s.x(qx)} y1={s.y(py)} x2={s.x(qx)} y2={s.y(qy)} stroke="var(--ce)" strokeWidth={2.5} />
            {Math.abs(run) > 0.4 && (
              <text x={s.x(mid(px, qx))} y={s.y(py) + (rise >= 0 ? 18 : -9)} textAnchor="middle" style={LAB('var(--cb)')}>
                run = {n2(run).replace('-', '−')}
              </text>
            )}
            {Math.abs(rise) > 0.4 && (
              <text x={s.x(qx) + (run >= 0 ? 8 : -8)} y={s.y(mid(py, qy)) + 4} textAnchor={run >= 0 ? 'start' : 'end'} style={LAB('var(--ce)')}>
                rise = {n2(rise).replace('-', '−')}
              </text>
            )}
            {st.unit && gL && (
              <g>
                <line x1={s.x(px)} y1={s.y(py)} x2={s.x(px + 1)} y2={s.y(py)} stroke="var(--cb)" strokeWidth={1.5} strokeDasharray="3 3" />
                <line x1={s.x(px + 1)} y1={s.y(py)} x2={s.x(px + 1)} y2={s.y(py + gL.m)} stroke="var(--cc)" strokeWidth={2.5} />
                <text x={s.x(px + 1) + 6} y={s.y(py + gL.m / 2) + 4} style={LAB('var(--cc)', 12)}>
                  m
                </text>
                <text x={s.x(px + 0.5)} y={s.y(py) - 6} textAnchor="middle" style={LAB('var(--cb)', 11)}>
                  1
                </text>
              </g>
            )}
            {gL && gL.c > -3 && gL.c < 7 && (
              <g>
                <circle cx={s.x(0)} cy={s.y(gL.c)} r={5} fill="var(--sheet)" stroke="var(--cd)" strokeWidth={2} />
                <text x={s.x(0) - 8} y={s.y(gL.c) - 8} textAnchor="end" style={LAB('var(--cd)', 12)}>
                  c
                </text>
              </g>
            )}
            <Handle s={s} x={px} y={py} label="Point P" onMove={(x, y) => set((v) => ({ ...v, p: [snap(x), snap(y)] }))} />
            <Handle s={s} x={qx} y={qy} label="Point Q" onMove={(x, y) => set((v) => ({ ...v, q: [snap(x), snap(y)] }))} />
            <text x={s.x(px) - 10} y={s.y(py) - 10} textAnchor="end" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ca)' }}>
              P
            </text>
            <text x={s.x(qx) + 10} y={s.y(qy) - 10} style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ca)' }}>
              Q
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: building a·f(b(x − h)) + k one move at a time ---------- */
const BKEYS: BaseKey[] = ['sq', 'abs', 'sqrt', 'sin', 'exp']
const BT: Record<BaseKey, { label: string; F: (i: string) => string; name: string }> = {
  sq: { label: 'x^2', F: (i) => (i === 'x' ? 'x^2' : `(${i})^2`), name: 'vertex' },
  abs: { label: '|x|', F: (i) => `|${i}|`, name: 'corner' },
  sqrt: { label: '\\sqrt{x}', F: (i) => `\\sqrt{${i}}`, name: 'start' },
  sin: { label: '\\sin x', F: (i) => (i === 'x' ? '\\sin x' : `\\sin(${i})`), name: 'peak' },
  exp: { label: 'e^x', F: (i) => `e^{${i}}`, name: 'point (0, 1)' },
}
function formula(base: BaseKey, { a, b, h, k }: TP) {
  const shift = h === 0 ? 'x' : `x ${pm(-h)}`
  const inner = b === 1 ? shift : h === 0 ? `${coef(b)}x` : `${coef(b)}(${shift})`
  const outer = `${coef(a)}${a === 1 || a === -1 ? '' : '\\,'}${BT[base].F(inner)}`
  return `y = ${outer}${k === 0 ? '' : ` ${pm(k)}`}`
}
function effects({ a, b, h, k }: TP): [string, string][] {
  const ab = Math.abs(b)
  const aa = Math.abs(a)
  return [
    ['b', b === 0 ? 'b = 0 feeds every input as 0: a flat line.' : (ab === 1 ? 'No sideways stretch' : ab > 1 ? `Squeezes sideways by ${n2(ab)}` : `Stretches sideways by ${n2(1 / ab)}`) + (b < 0 ? ', and mirrors left to right.' : '.')],
    ['h', h === 0 ? 'No sideways shift.' : `Shifts ${h > 0 ? 'right' : 'left'} by ${n2(Math.abs(h))}. Inside the brackets, x − h means each value arrives h later.`],
    ['a', a === 0 ? 'a = 0 flattens every output to 0.' : (aa === 1 ? 'No vertical stretch' : aa > 1 ? `Stretches vertically by ${n2(aa)}` : `Squashes vertically to ${n2(aa)} of the height`) + (a < 0 ? ', and flips upside down.' : '.')],
    ['k', k === 0 ? 'No vertical shift.' : `Moves ${k > 0 ? 'up' : 'down'} by ${n2(Math.abs(k))}.`],
  ]
}
const TPRE: Record<string, TP> = {
  Shift: { a: 1, b: 1, h: 2, k: 1 },
  Flip: { a: -1, b: 1, h: 0, k: 2 },
  Stretch: { a: 2, b: 1, h: 0, k: 0 },
  Squeeze: { a: 1, b: 2, h: 0, k: 0 },
  'All four': { a: -0.5, b: 2, h: 1, k: 3 },
}

export function TransformFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('graphs-fig2', { base: 'sq' as BaseKey, a: 1, b: 1, h: 2, k: 1 })
  const [sv, setS] = useState(4)
  const [goal, setGoal] = useState(4)
  const running = sv < goal
  useLoop(() => setS((v) => Math.min(goal, v + 0.02)), running, 60)
  const [ga, gb, gh, gk] = useGlide([st.a, st.b, st.h, st.k], 0.9, 520)
  const eff = staged(sv, { a: ga, b: gb, h: gh, k: gk })
  const B = BASES[st.base]
  const g = transform(B.f, eff)
  const A0 = B.anchor
  const A1 = mapPoint(A0, eff)
  const full = mapPoint(A0, st)
  const ok1 = A1.every(Number.isFinite)
  const active = running ? Math.min(3, Math.floor(sv)) : -1
  const upd = (p: Partial<typeof st>) => (set((s) => ({ ...s, ...p })), setS(4), setGoal(4))
  return (
    <Figure
      no={no}
      title="Four dials that move any curve: a·f(b(x − h)) + k"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setS(4), setGoal(4))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} &\\cb{f(x) = ${BT[st.base].label}} \\\\ &\\ca{${formula(st.base, st)}} \\end{aligned}`, true) }} />
          <Slider label={'\\ca{b}\\text{ (inside, times)}'} value={st.b} min={-3} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(v) => upd({ b: v })} />
          <Slider label={'\\ca{h}\\text{ (inside, minus)}'} value={st.h} min={-4} max={4} step={0.5} digits={1} color="var(--ca)" onChange={(v) => upd({ h: v })} />
          <Slider label={'\\ca{a}\\text{ (outside, times)}'} value={st.a} min={-3} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(v) => upd({ a: v })} />
          <Slider label={'\\ca{k}\\text{ (outside, plus)}'} value={st.k} min={-4} max={4} step={0.5} digits={1} color="var(--ca)" onChange={(v) => upd({ k: v })} />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            {effects(st).map(([p, t], i) => (
              <div
                key={p}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '18px 1fr',
                  gap: 6,
                  padding: '4px 6px',
                  fontSize: 12.5,
                  lineHeight: 1.4,
                  color: active < 0 || active === i ? 'var(--ink-2)' : 'var(--ink-4)',
                  borderLeft: `2px solid ${active === i ? 'var(--ca)' : 'transparent'}`,
                  background: active === i ? 'color-mix(in oklab, var(--ca) 8%, transparent)' : undefined,
                  transition: 'background 200ms, color 200ms',
                }}
              >
                <M>{`\\ca{${p}}`}</M>
                <span>
                  {i + 1}. {t}
                </span>
              </div>
            ))}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={running}
            onPlay={(v) => (v ? (sv >= 4 && setS(0), setGoal(4)) : setGoal(sv))}
            onStep={() => (sv >= 4 ? (setS(0), setGoal(1)) : setGoal(Math.min(4, Math.floor(sv + 1e-6) + 1)))}
            onReset={() => (setS(0), setGoal(0))}
            stepLabel="Next move"
            counter={`move ${Math.floor(sv + 1e-6)}/4`}
          />
          <Seg value={st.base} label="Base function" options={BKEYS.map((k) => ({ v: k, l: <M>{BT[k].label}</M> }))} onChange={(v) => upd({ base: v })} />
          <Seg value="" label="Presets" options={Object.keys(TPRE).map((k) => ({ v: k, l: k }))} onChange={(k) => upd(TPRE[k])} />
        </>
      }
    >
      <Plot dom={[-6, 6, -4, 6]} aspect={1.35} maxH={460} label={`Transformed curve ${formula(st.base, st)} over the original`} xlabel="x" ylabel="y">
        {(s) => (
          <>
            <path d={fnPath(s, B.f, 360)} fill="none" stroke="var(--cb)" strokeOpacity={0.55} strokeWidth={1.6} strokeDasharray="5 5" />
            <path d={fnPath(s, g, 480)} fill="none" stroke="var(--ca)" strokeWidth={2.6} />
            {ok1 && Math.hypot(A1[0] - A0[0], A1[1] - A0[1]) > 0.15 && <Arrow s={s} from={A0} to={A1} color="var(--ce)" width={1.6} dash="4 3" />}
            <circle cx={s.x(A0[0])} cy={s.y(A0[1])} r={4.5} fill="var(--cb)" />
            <text x={s.x(A0[0]) - 8} y={s.y(A0[1]) + 18} textAnchor="end" style={{ font: 'italic 500 13px var(--serif)', fill: 'var(--cb)' }}>
              f(x)
            </text>
            {ok1 && (
              <g>
                <circle cx={s.x(A1[0])} cy={s.y(A1[1])} r={5.5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={2} />
                <text x={s.x(A1[0]) + 9} y={s.y(A1[1]) - 9} style={LAB('var(--ca)', 12)}>
                  ({n2(A1[0]).replace('-', '−')}, {n2(A1[1]).replace('-', '−')})
                </text>
              </g>
            )}
          </>
        )}
      </Plot>
      <div className="hint" style={{ textAlign: 'center', marginTop: 6 }}>
        The {BT[st.base].name} of the dashed blue original moves from ({n2(A0[0])}, {n2(A0[1])}) to {full.every(Number.isFinite) ? `(${n2(full[0])}, ${n2(full[1])})` : 'nowhere (b = 0)'}. Press Play to watch the four moves in order.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <TransformFigure />
    <SlopeFigure />
  </>
)

export default function Graphs() {
  return (
    <>
      <Question>How can you tell, at a glance, what a formula like <M>{'y = -2(x - 3)^2 + 5'}</M> looks like, and how steep a line is, without plotting a single point?</Question>

      <Section id="intuition" no="§1" title="Intuition: a function, drawn">
        <p>
          A graph draws a function as a picture. Every input <M>x</M> and its output <M>y</M> make a point <M>{'(x, y)'}</M>: go <M>x</M> across, then <M>y</M> up. Plot every such point
          and they join into a curve. The rule <M>{'y = 2x - 1'}</M> becomes a straight line.
        </p>
        <p>
          The most useful thing to read off a line is its <strong>slope</strong>, how steep it is. Walk between two points on it: the sideways distance is the{' '}
          <span className="c-b">run</span>, the climb is the <span className="c-e">rise</span>, and the slope is <span className="c-c">rise divided by run</span>, the climb per step to the
          right.
        </p>
      </Section>

      <Predict
        prompt={<>Q starts above and to the right of P. Keep Q at the same height but drag it further to the right. What happens to the slope?</>}
        answer={1}
        options={['It gets bigger', 'It gets smaller', 'It stays the same']}
        reveal="The rise stays the same while the run grows, so rise ÷ run shrinks and the line flattens. Try it with Q in Figure 1."
      />
      <SlopeFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of a line">
        <p>
          For two points <M>{'P = (x_1, y_1)'}</M> and <M>{'Q = (x_2, y_2)'}</M>, the slope is
        </p>
        <MB>{'\\cc{m} = \\frac{\\ce{\\text{rise}}}{\\cb{\\text{run}}} = \\frac{\\ce{y_2 - y_1}}{\\cb{x_2 - x_1}}'}</MB>
        <p>
          Read it as: “the change in <M>y</M> divided by the change in <M>x</M>”. Swapping P and Q flips the sign of both differences, so the slope is the same either way. A line with
          slope <M>{'\\cc{m}'}</M> that crosses the vertical axis at height <M>{'\\cd{c}'}</M> (the <strong>intercept</strong>) has the equation
        </p>
        <MB>{'y = \\cc{m}\\,x + \\cd{c}'}</MB>
        <p>
          In words: start at height <M>{'\\cd{c}'}</M> when <M>{'x = 0'}</M>, then climb <M>{'\\cc{m}'}</M> for every step of 1 to the right. Turn on “One step right” in Figure 1 to see{' '}
          <M>{'\\cc{m}'}</M> as the rise over a run of exactly 1. A vertical line has run 0, so its slope is undefined.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Find the line through <M>{'P = (1, 1)'}</M> and <M>{'Q = (3, 5)'}</M>, the default points of Figure 1.
          </p>
          <ol>
            <li>
              Run: <M>{'3 - 1 = 2'}</M>. Rise: <M>{'5 - 1 = 4'}</M>.
            </li>
            <li>
              Slope: <M>{'m = 4 / 2 = 2'}</M>. Each step right climbs 2.
            </li>
            <li>
              Intercept: P is on the line, so <M>{'1 = 2(1) + c'}</M>, which gives <M>{'c = -1'}</M>.
            </li>
            <li>
              Line: <M>{'y = 2x - 1'}</M>. Check Q: <M>{'2(3) - 1 = 5'}</M>. Correct.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and compare each number with the readout; the green ring sits at the intercept (0, −1).</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why every non-vertical line is y = mx + c">
        <p>A straight line has the same slope between any two of its points. Use that to find the condition for a general point <M>{'(x, y)'}</M> to be on the line through P:</p>
        <Steps
          rows={[
            ['\\frac{y - y_1}{x - x_1} = m', 'The slope from P to any other point (x, y) on the line must equal m.'],
            ['y - y_1 = m\\,(x - x_1)', 'Multiply both sides by (x − x₁). This is the point-slope form.'],
            ['y = m\\,x + (y_1 - m\\,x_1)', 'Expand the bracket and add y₁ to both sides.'],
            ['y = m\\,x + c, \\quad c = y_1 - m\\,x_1', 'The bracket is a fixed number: the height at x = 0. For P = (1, 1), m = 2: c = 1 − 2 = −1.'],
          ]}
        />
        <Deeper title="Slope of a curve">
          <p>
            A curve like <M>{'y = x^2'}</M> has no single slope: it is steeper in some places than others. Pick two points close together on it and the line through them is nearly the
            curve’s own direction there. Shrinking that gap to zero is exactly how the <Term t="derivative">derivative</Term> is defined, in the derivatives lesson.
          </p>
        </Deeper>
      </Section>

      <Section id="transform" no="§5" title="Moving and stretching any curve">
        <p>
          Once you know the shape of a few basic curves, you can read almost any formula built from them. Four numbers move a curve <M>{'y = f(x)'}</M> around:
        </p>
        <MB>{'y = \\ca{a}\\,f\\big(\\ca{b}(x - \\ca{h})\\big) + \\ca{k}'}</MB>
        <p>
          The numbers <em>outside</em> the brackets, <M>{'\\ca{a}'}</M> and <M>{'\\ca{k}'}</M>, act on outputs, so they move the curve vertically and do what they look like:{' '}
          <M>{'\\ca{a}'}</M> stretches (and flips if negative), <M>{'\\ca{k}'}</M> lifts. The numbers <em>inside</em>, <M>{'\\ca{b}'}</M> and <M>{'\\ca{h}'}</M>, act on inputs, so they
          move it sideways and do the <em>opposite</em> of what they look like: <M>{'x - 3'}</M> shifts right, and <M>{'b = 2'}</M> squeezes.
        </p>
      </Section>
      <TransformFigure no="2" />

      <Section id="why-backwards" no="§6" title="Why inside changes run backwards">
        <p>
          Take the vertex of <M>{'x^2'}</M>, the point where the input to the square is 0. Where is the new vertex of <M>{'(x - 3)^2'}</M>? Ask which <M>x</M> feeds the square a 0:
        </p>
        <Steps
          rows={[
            ['b(x - h) = x_0', 'The new curve at x shows what the old curve showed at input x₀ = b(x − h).'],
            ['x - h = x_0 / b', 'Divide both sides by b (b ≠ 0).'],
            ['x = x_0 / b + h', 'Add h. The old point at x₀ now sits at x₀/b + h: divided by b, then moved right by h.'],
            ['x_0 = 0,\\ b = 1,\\ h = 3 \\Rightarrow x = 3', 'For (x − 3)², the vertex moves from 0 to 3: right, even though the formula shows a minus sign.'],
          ]}
        />
        <p>
          Outputs need no undoing: the old height <M>{'y_0'}</M> simply becomes <M>{'a\\,y_0 + k'}</M>. So the opening example <M>{'y = -2(x - 3)^2 + 5'}</M> is <M>{'x^2'}</M> shifted right
          3, stretched by 2 and flipped, then lifted 5: an upside-down parabola peaking at <M>{'(3, 5)'}</M>.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Slope is a weight, intercept is a bias.</strong> A one-feature linear model <M>{'\\hat y = wx + b'}</M> is a line: the weight <M>w</M> is its slope and the bias{' '}
            <M>b</M> its intercept. Training slides and tilts that line to fit the data.
          </p>
          <p>
            <strong>Standardizing data is a shift and a squeeze.</strong> Rescaling a feature to <M>{'(x - \\mu)/\\sigma'}</M> subtracts the mean (a shift by <M>{'\\mu'}</M>) and divides by
            the spread (a squeeze if the spread is above 1, a stretch if it is below 1), so every feature is centred at 0 with similar width.
          </p>
          <p style={{ margin: 0 }}>
            <strong>A neuron moves its activation curve.</strong> A unit computes <M>{'\\sigma(wx + b) = \\sigma\\big(w(x + b/w)\\big)'}</M>: a weight larger than 1 in size squeezes the S-shaped{' '}
            <Term t="sigmoid">sigmoid</Term> (sharper switch) and the bias shifts where it switches.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Run over rise.</strong> Slope is the vertical change divided by the horizontal change. Upside down, a steep line looks gentle.
            </>,
            <>
              <strong>Mixing the order of the points.</strong> <M>{'(y_2 - y_1)/(x_1 - x_2)'}</M> flips the sign. Subtract in the same order on top and bottom.
            </>,
            <>
              <strong>Moving the wrong way for h.</strong> <M>{'(x - 2)^2'}</M> is shifted <em>right</em> by 2, and <M>{'(x + 2)^2'}</M> left.
            </>,
            <>
              <strong>Reading b = 2 as a stretch.</strong> <M>{'f(2x)'}</M> reaches each value at half the input, so the curve is squeezed to half its width.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ id="slope" prompt={<>What is the slope of the line through <M>{'(-2, 5)'}</M> and <M>{'(2, -3)'}</M>?</>} answer={-2} tol={0} hint="Rise = −3 − 5, run = 2 − (−2). Divide rise by run." solution={<M>{'\\frac{-3 - 5}{2 - (-2)} = \\frac{-8}{4} = -2'}</M>} />
        <NumQ
          id="intercept"
          prompt={<>A line has slope 3 and passes through <M>{'(2, 7)'}</M>. What is its intercept <M>c</M>?</>}
          answer={1}
          tol={0}
          hint="Substitute the point into y = 3x + c and solve for c."
          solution={<M>{'7 = 3(2) + c \\Rightarrow c = 1'}</M>}
        />
        <MCQ
          id="vertex"
          prompt={<>Where is the lowest point of <M>{'y = (x - 3)^2 + 1'}</M>?</>}
          choices={[
            { t: <M>{'(3, 1)'}</M>, ok: true, why: 'The square is smallest (0) when x − 3 = 0, at x = 3, and then y = 0 + 1 = 1. The vertex moved right 3 and up 1.' },
            { t: <M>{'(-3, 1)'}</M>, why: 'Inside changes run backwards: x − 3 shifts right, not left.' },
            { t: <M>{'(3, -1)'}</M>, why: 'The +1 is outside the brackets, so it acts on outputs directly: up 1.' },
          ]}
        />
        <MCQ
          id="stretch"
          prompt={<>How does the graph of <M>{'y = 3f(x)'}</M> compare with <M>{'y = f(x)'}</M>?</>}
          choices={[
            { t: 'Stretched vertically by 3', ok: true, why: 'Every output is multiplied by 3, so every point moves to 3 times its height. Points on the x-axis stay put.' },
            { t: 'Squeezed sideways by 3', why: 'That is f(3x): the 3 would be inside the brackets.' },
            { t: 'Moved up by 3', why: 'That is f(x) + 3: adding, not multiplying.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Lines and parabolas grow at steady or polynomial rates. The next kind of curve grows by multiplying: exponentials, and the logarithms that undo them.
      </Callout>
    </>
  )
}
