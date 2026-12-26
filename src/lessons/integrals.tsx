import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { CURVES, density, integrate, riemann, slope, type CurveId, type Rule } from '../math/integrals'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const VIEW: Record<CurveId, [number, number, number, number]> = { parabola: [-0.3, 2.3, -0.25, 4.5], hill: [-0.4, 4.4, -0.12, 2.2], bell: [-3.6, 3.6, -0.025, 0.46] }
const RULES: { v: Rule; l: string }[] = [
  { v: 'left', l: 'Left' },
  { v: 'mid', l: 'Midpoint' },
  { v: 'right', l: 'Right' },
]
const SMALL = { font: '500 11.5px var(--mono)' }
const ITAL = { font: 'italic 600 13px var(--serif)' }

/** Closed area under f between x = a and x = b, as an SVG path (sampled finely). */
function areaPath(s: Scale, f: (x: number) => number, a: number, b: number, n = 160) {
  if (b <= a) return ''
  return pathOf(s, [[a, 0], ...Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n).map((x) => [x, f(x)]), [b, 0]]) + 'Z'
}

export function RiemannFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('integrals', { c: 'parabola' as CurveId, rule: 'left' as Rule, n: 4 })
  const [playing, setPlaying] = useState(false)
  const C = CURVES[st.c]
  const R = riemann(C.f, C.a, C.b, st.n, st.rule)
  const err = R.sum - C.exact
  useLoop(() => (st.n >= 128 ? setPlaying(false) : set((s) => ({ ...s, n: Math.min(128, s.n * 2) }))), playing, 1.4)
  const star = st.rule === 'left' ? 'x_{i-1}' : st.rule === 'right' ? 'x_i' : '\\bar x_i'
  const body =
    st.n <= 5
      ? `&= ${fmt(R.dx, 3)}\\,\\big[${R.rects.map((r) => fmt(r.h, 3)).join(' + ')}\\big]\\\\ `
      : ''
  return (
    <Figure
      no={no}
      title="Riemann sums: rectangles that close in on the area"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\textstyle\\sum_{i=1}^{\\ca{${st.n}}} f(${star})\\,\\Delta x ${body}&= \\cb{${fmt(R.sum, 4)}}\\\\ \\textstyle\\int_{${fmt(C.a, 0)}}^{${fmt(C.b, 0)}} ${C.tex}\\,dx &= \\cd{${fmt(C.exact, 4)}}\\end{aligned}`, true) }} />
          <Slider label="n \text{ (rectangles)}" value={st.n} min={1} max={128} log digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, n: Math.max(1, Math.round(v)) }))} />
          <Seg value={st.rule} label="Height taken at" options={RULES} onChange={(rule) => set((s) => ({ ...s, rule }))} />
          <Readout
            rows={[
              [<>Rectangle width <M>{'\\Delta x = (b - a)/n'}</M></>, fmt(R.dx, 4)],
              [<Key c="cb">{'\\text{rectangles}'}</Key>, fmt(R.sum, 4)],
              [<Key c="cd">{'\\text{exact area}'}</Key>, fmt(C.exact, 4)],
              ['Error', (err >= 0 ? '+' : '') + fmt(err, 4)],
            ]}
          />
          <div className="hint">Press Play to double n until 128. Left and right errors halve each time; midpoint errors shrink four times faster because each strip’s overshoot and undershoot nearly cancel.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(b) => setPlaying(b && st.n < 128)} onStep={() => set((s) => ({ ...s, n: Math.min(128, s.n * 2) }))} stepLabel="Double n" onReset={() => (setPlaying(false), set((s) => ({ ...s, n: 1 })))} counter={`n = ${st.n}`} />
          <Seg value={st.c} label="Function" options={[{ v: 'parabola', l: 'x²' }, { v: 'hill', l: '1 + sin x' }, { v: 'bell', l: 'Gaussian density' }]} onChange={(c) => set((s) => ({ ...s, c }))} />
        </>
      }
    >
      <Plot dom={VIEW[st.c]} aspect={1.7} maxH={400} label="Curve with Riemann rectangles" xlabel="x" ylabel="f(x)">
        {(s) => (
          <>
            <path d={areaPath(s, C.f, C.a, C.b)} fill="var(--cd)" fillOpacity={0.14} />
            {R.rects.map((r, i) => (
              <rect key={i} x={s.x(r.x0)} y={s.y(Math.max(0, r.h))} width={s.x(r.x1) - s.x(r.x0)} height={Math.abs(s.y(0) - s.y(r.h))} fill="var(--cb)" fillOpacity={0.22} stroke="var(--cb)" strokeWidth={st.n > 48 ? 0.4 : 1} />
            ))}
            <path d={fnPath(s, C.f, 400)} fill="none" stroke="var(--ink)" strokeWidth={1.8} />
            {st.n <= 32 && R.rects.map((r, i) => <circle key={'p' + i} cx={s.x(r.xs)} cy={s.y(r.h)} r={st.n > 12 ? 2 : 3.2} fill="var(--cb)" />)}
            {[C.a, C.b].map((x, i) => (
              <text key={i} x={s.x(x)} y={s.y(0) + 14} textAnchor="middle" style={{ ...ITAL, fill: 'var(--ink-3)' }}>{i ? 'b' : 'a'}</text>
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

type DId = 'gauss' | 'expo' | 'mix'
const DVIEW: Record<DId, { x: [number, number]; y: number; k: number }> = { gauss: { x: [-4, 4], y: 0.46, k: 0 }, expo: { x: [-1, 6], y: 1.1, k: 1 }, mix: { x: [-4, 4], y: 0.46, k: 0.6 } }
const DISTS: { v: DId; l: string }[] = [
  { v: 'gauss', l: 'Gaussian' },
  { v: 'expo', l: 'Exponential' },
  { v: 'mix', l: 'Two bumps' },
]

export function SweepFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('integrals-sweep', { d: 'gauss' as DId, x: -0.6, interval: false, a: -1, b: 1 })
  const [playing, setPlaying] = useState(false)
  const V = DVIEW[st.d]
  const D = density(st.d, V.k)
  const [x0, x1] = V.x
  const x = Math.max(x0, Math.min(x1, st.x))
  const [a, b] = [Math.min(st.a, st.b), Math.max(st.a, st.b)]
  const fx = D.f(x)
  const Fx = D.F(x)
  const sl = slope(D.F, x)
  useLoop(() => (st.x >= x1 - 0.05 ? setPlaying(false) : set((s) => ({ ...s, x: +Math.min(x1, s.x + 0.04).toFixed(3) }))), playing, 40)
  const live = st.interval
    ? `\\begin{aligned}P(\\ca{${fmt(a)}} \\le X \\le \\ca{${fmt(b)}}) &= \\textstyle\\int_{\\ca{${fmt(a)}}}^{\\ca{${fmt(b)}}} f(t)\\,dt\\\\ &= F(\\ca{${fmt(b)}}) - F(\\ca{${fmt(a)}})\\\\ &= ${fmt(D.F(b), 3)} - ${fmt(D.F(a), 3)} = \\cd{${fmt(D.F(b) - D.F(a), 3)}}\\end{aligned}`
    : `\\begin{aligned}F(\\ca{${fmt(x)}}) &= \\textstyle\\int_{-\\infty}^{\\ca{${fmt(x)}}} f(t)\\,dt = \\cd{${fmt(Fx, 3)}}\\\\ \\text{slope of } F \\text{ at } \\ca{${fmt(x)}} &= \\cc{${fmt(sl, 3)}} = f(\\ca{${fmt(x)}})\\end{aligned}`
  const both = (top: boolean) => (s: Scale) =>
    top ? (
      <>
        {st.interval ? <path d={areaPath(s, D.f, a, b)} fill="var(--cd)" fillOpacity={0.35} /> : <path d={areaPath(s, D.f, x0, x)} fill="var(--cd)" fillOpacity={0.3} />}
        <path d={fnPath(s, D.f, 500)} fill="none" stroke="var(--ink)" strokeWidth={1.8} />
        {!st.interval && (
          <>
            <rect x={s.x(x) - 3} y={s.y(fx)} width={6} height={Math.max(0, s.y(0) - s.y(fx))} fill="var(--cc)" fillOpacity={0.55} />
            <text x={s.x(x) + 8} y={s.y(fx) - 6} style={{ ...SMALL, fill: 'var(--cc)' }}>height f(x) = {fmt(fx, 3)}</text>
            <text x={s.x((x0 + x) / 2)} y={s.y(0) - 8} textAnchor="middle" style={{ ...SMALL, fill: 'var(--cd)', opacity: x - x0 > 1.6 ? 1 : 0 }}>area {fmt(Fx, 3)}</text>
            <Handle s={s} x={x} y={0} shape="diamond" r={6} color="var(--ca)" label="Sweep position x" onMove={(nx) => (setPlaying(false), set((q) => ({ ...q, x: +nx.toFixed(2) })))} />
          </>
        )}
        {st.interval && (
          <>
            <text x={s.x((a + b) / 2)} y={s.y(0) - 8} textAnchor="middle" style={{ ...SMALL, fill: 'var(--cd)' }}>area {fmt(D.F(b) - D.F(a), 3)}</text>
            <Handle s={s} x={st.a} y={0} shape="diamond" r={6} color="var(--ca)" label="Interval start a" onMove={(nx) => set((q) => ({ ...q, a: +nx.toFixed(2) }))} />
            <Handle s={s} x={st.b} y={0} shape="diamond" r={6} color="var(--ca)" label="Interval end b" onMove={(nx) => set((q) => ({ ...q, b: +nx.toFixed(2) }))} />
          </>
        )}
      </>
    ) : (
      <>
        <path d={fnPath(s, D.F, 500)} fill="none" stroke={st.interval ? 'var(--ink)' : 'var(--ink-4)'} strokeWidth={st.interval ? 1.8 : 1.2} strokeDasharray={st.interval ? undefined : '4 4'} />
        {!st.interval && (
          <>
            <path d={pathOf(s, Array.from({ length: 301 }, (_, i) => x0 + ((x - x0) * i) / 300).map((t) => [t, D.F(t)]))} fill="none" stroke="var(--cd)" strokeWidth={2.4} />
            <line x1={s.x(x - 0.9)} y1={s.y(Fx - 0.9 * fx)} x2={s.x(x + 0.9)} y2={s.y(Fx + 0.9 * fx)} stroke="var(--cc)" strokeWidth={1.8} />
            <line x1={s.x(x0)} x2={s.x(x)} y1={s.y(Fx)} y2={s.y(Fx)} stroke="var(--cd)" strokeDasharray="3 4" strokeOpacity={0.7} />
            <circle cx={s.x(x)} cy={s.y(Fx)} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
            <text x={s.x(x) + 10} y={s.y(Fx) + 16} style={{ ...SMALL, fill: 'var(--cc)' }}>slope {fmt(sl, 3)}</text>
          </>
        )}
        {st.interval && (
          <>
            {[a, b].map((t, i) => (
              <g key={i}>
                <line x1={s.x(t)} x2={s.x(x1)} y1={s.y(D.F(t))} y2={s.y(D.F(t))} stroke="var(--ink-3)" strokeDasharray="3 4" />
                <circle cx={s.x(t)} cy={s.y(D.F(t))} r={4.5} fill="var(--ca)" />
              </g>
            ))}
            <path d={`M${s.x(x1) - 26} ${s.y(D.F(a))}h8V${s.y(D.F(b))}h-8`} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
            <text x={s.x(x1) - 32} y={(s.y(D.F(a)) + s.y(D.F(b))) / 2 + 4} textAnchor="end" style={{ ...SMALL, fill: 'var(--cd)' }}>rise {fmt(D.F(b) - D.F(a), 3)}</text>
          </>
        )}
      </>
    )
  return (
    <Figure
      no={no}
      title="Accumulated area is the CDF, and its slope is the curve’s height"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout
            rows={[
              [<Key c="cc">{'f(x)\\text{, height}'}</Key>, fmt(fx, 4)],
              [<Key c="cd">{'F(x)\\text{, area so far}'}</Key>, fmt(Fx, 4)],
              [<Key c="cc" name="Slope of the area so far">{'\\tfrac{F(x+h)-F(x-h)}{2h}'}</Key>, fmt(sl, 4)],
            ]}
          />
          <div className="hint">
            {st.interval
              ? 'The green area on top equals the rise of the CDF between a and b below. Probability of an interval = a difference of two CDF values.'
              : 'Sweep across the peak: the CDF below climbs fastest exactly where the curve above is tallest. Its gold tangent always has slope equal to the gold height.'}
          </div>
        </>
      }
      foot={
        <>
          {!st.interval && <PlayBar playing={playing} onPlay={(p) => (st.x >= x1 - 0.05 && set((s) => ({ ...s, x: x0 })), setPlaying(p))} onReset={() => (setPlaying(false), set((s) => ({ ...s, x: x0 })))} counter={`x = ${fmt(x)}`} />}
          <Seg value={st.d} label="Density" options={DISTS} onChange={(d) => (setPlaying(false), set((s) => ({ ...s, d, x: DVIEW[d].x[0] + 0.3 })))} />
          <Seg value={st.interval ? 'i' : 's'} label="Mode" options={[{ v: 's', l: 'Sweep' }, { v: 'i', l: 'Interval a to b' }]} onChange={(m) => (setPlaying(false), set((s) => ({ ...s, interval: m === 'i' })))} />
        </>
      }
    >
      <Plot dom={[x0, x1, -0.04 * V.y, V.y]} aspect={2.3} maxH={250} label="Density with accumulated area" xlabel="x" ylabel="f(x)">
        {both(true)}
      </Plot>
      <div style={{ height: 6 }} />
      <Plot dom={[x0, x1, -0.06, 1.1]} aspect={2.3} maxH={250} label="Cumulative distribution function" xlabel="x" ylabel="cumulative F(x)">
        {both(false)}
      </Plot>
    </Figure>
  )
}

export function MeanFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('integrals-mean', { d: 'expo' as DId, gk: 1, ek: 0.6, mk: 0.6 })
  const k = st.d === 'gauss' ? st.gk : st.d === 'expo' ? st.ek : st.mk
  const D = density(st.d, k)
  const g = (x: number) => x * D.f(x)
  const pos = integrate((x) => Math.max(0, g(x)), 0, 14, 3000)
  const neg = -integrate((x) => Math.min(0, g(x)), -8, 0, 3000)
  const grid = Array.from({ length: 241 }, (_, i) => -4 + i * 0.05)
  const argmax = (h: (x: number) => number) => grid.reduce((m, x) => (h(x) > h(m) ? x : m), grid[0])
  const [xp, xg] = [argmax(D.f), argmax(g)]
  return (
    <Figure
      no={no}
      title="Expectation as an area: the integral of x p(x)"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\E[X] &= \\textstyle\\int x\\,p(x)\\,dx\\\\ &= \\htmlClass{pos}{${fmt(pos, 3)}} - \\htmlClass{neg}{${fmt(neg, 3)}} = \\cd{${fmt(pos - neg, 3)}}\\end{aligned}`, true) }} />
          {st.d === 'gauss' && <Slider label="\mu\ \text{(centre of the bell)}" value={st.gk} min={-1.5} max={2.5} step={0.05} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, gk: v }))} />}
          {st.d === 'expo' && <Slider label="\lambda\ \text{(decay rate)}" value={st.ek} min={0.5} max={1.2} step={0.02} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, ek: v }))} />}
          {st.d === 'mix' && <Slider label="\text{weight on right bump}" value={st.mk} min={0} max={1} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, mk: v }))} />}
          <Readout rows={[[<Key c="cd">{'\\E[X]\\text{ (formula)}'}</Key>, fmt(D.mean, 3)], ['Area right of 0 minus left', fmt(pos - neg, 3)]]} />
          <div className="hint">The thin curve is p(x). Multiplying by x stretches it: far-right values count more, values left of 0 count negative. The net area lands exactly on the balance point.</div>
        </>
      }
      foot={<Seg value={st.d} label="Density" options={DISTS} onChange={(d) => set((s) => ({ ...s, d }))} />}
    >
      <Plot dom={[-4, 8, -0.8, 1.15]} aspect={1.9} maxH={380} label="Density and x times density" xlabel="x" ylabel="x·p(x)">
        {(s) => (
          <>
            <style>{'.katex .pos{color:var(--pos)}.katex .neg{color:var(--neg)}'}</style>
            <path d={areaPath(s, (x) => Math.max(0, g(x)), 0, 8, 300)} fill="var(--pos)" fillOpacity={0.3} />
            <path d={areaPath(s, (x) => Math.min(0, g(x)), -4, 0, 300)} fill="var(--neg)" fillOpacity={0.3} />
            <path d={fnPath(s, D.f, 500)} fill="none" stroke="var(--ink-3)" strokeWidth={1.2} strokeDasharray="4 3" />
            <path d={fnPath(s, g, 500)} fill="none" stroke="var(--ink)" strokeWidth={1.8} />
            <text x={s.x(xp) - 8} y={s.y(D.f(xp)) - 4} textAnchor="end" style={{ ...ITAL, fill: 'var(--ink-3)' }}>p(x)</text>
            <text x={s.x(xg) + 8} y={s.y(g(xg)) - 6} style={{ ...ITAL, fill: 'var(--ink)' }}>x·p(x)</text>
            <path d={`M${s.x(D.mean)} ${s.y(0)}L${s.x(D.mean) - 9} ${s.y(0) + 14}L${s.x(D.mean) + 9} ${s.y(0) + 14}Z`} fill="var(--cd)" />
            <text x={s.x(D.mean) + 12} y={s.y(0) + 14} style={{ ...ITAL, fill: 'var(--cd)' }}>E[X] = {fmt(D.mean)}</text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SweepFigure />
    <RiemannFigure />
  </>
)

export default function Integrals() {
  return (
    <>
      <Question>The standard Gaussian density (mean 0, spread 1) is about 0.4 tall at its peak, yet the chance of hitting any exact value is zero. Where does the probability live, and how do you add up infinitely many infinitely thin pieces?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          To find the area under a curve, slice it into thin vertical strips and treat each as a rectangle: width times height. The rectangles overshoot or undershoot a little, but
          thinner strips waste less. The <b>integral</b> is the value these sums settle on as the strips become infinitely thin.
        </p>
        <p>
          For a probability density, area is probability. Sweep a line from the left and keep a running total of the area behind it: that running total is the CDF. It climbs fastest
          where the curve is tallest, because each step adds a strip as tall as the curve.
        </p>
      </Section>

      <Predict
        prompt={<>Four left-end rectangles under <M>{'x^2'}</M> on <M>{'[0, 2]'}</M>. Is their total too small, too big, or exact?</>}
        answer={0}
        options={['Too small', 'Too big', 'Exact']}
        reveal="x² rises, so the left end of each strip is its lowest point: every rectangle sits under the curve. The sum is 1.75 against the true 2.667."
      />
      <RiemannFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Split <M>{'[a, b]'}</M> into <M>n</M> strips of width <M>{'\\Delta x = (b - a)/n'}</M> (Δ, “delta”, means “a change in”). Pick a point <M>{'x_i^*'}</M> in strip <M>i</M> (its left end,
          middle, or right end) and add up the rectangles. This is a <b>Riemann sum</b>:
        </p>
        <MB>{'S_n = \\sum_{i=1}^{\\ca{n}} f(x_i^*)\\,\\Delta x'}</MB>
        <p>Read: “add height times width over all <M>n</M> strips.” The integral is the limit as the strips get thinner:</p>
        <MB>{'\\cd{\\int_a^b f(x)\\,dx} = \\lim_{n\\to\\infty} \\sum_{i=1}^{n} f(x_i^*)\\,\\Delta x'}</MB>
        <p>
          Read: “the integral from <M>a</M> to <M>b</M> of <M>f</M> is what the sums approach.” The symbol <M>{'\\int'}</M> is a stretched S for “sum”, and <M>{'dx'}</M> is the width of an
          infinitely thin strip. Area below the x-axis counts as negative.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            <M>{'f(x) = x^2'}</M> on <M>{'[0, 2]'}</M> with <M>{'n = 4'}</M>, so <M>{'\\Delta x = 0.5'}</M> and the strip edges are 0, 0.5, 1, 1.5, 2.
          </p>
          <ol>
            <li>
              Left ends 0, 0.5, 1, 1.5: <M>{'0.5\\,(0 + 0.25 + 1 + 2.25) = 1.75'}</M>.
            </li>
            <li>
              Right ends 0.5, 1, 1.5, 2: <M>{'0.5\\,(0.25 + 1 + 2.25 + 4) = 3.75'}</M>.
            </li>
            <li>
              Midpoints 0.25, 0.75, 1.25, 1.75: <M>{'0.5\\,(0.0625 + 0.5625 + 1.5625 + 3.0625) = 2.625'}</M>.
            </li>
            <li>
              Exact (derived in §5): <M>{'\\int_0^2 x^2\\,dx = 8/3 \\approx 2.667'}</M>. The midpoint sum is off by only 0.042.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and switch between Left, Midpoint and Right: the panel shows each bracketed sum.</p>
        </Worked>
      </Section>

      <Section id="probability" no="§4" title="Area is probability">
        <p>
          For a continuous random variable with density <M>{'f'}</M>, probability is area. The area from the far left up to <M>x</M> is the cumulative distribution function:
        </p>
        <MB>{'\\cd{F(x)} = P(X \\le x) = \\int_{-\\infty}^{x} f(t)\\,dt, \\qquad P(\\ca{a} \\le X \\le \\ca{b}) = F(\\ca{b}) - F(\\ca{a})'}</MB>
        <p>
          Read: “<M>{'F(x)'}</M> is all the area to the left of <M>x</M>; the area between <M>a</M> and <M>b</M> is what <M>F</M> gains between them.” The letter <M>t</M> is only a placeholder for
          the sweep variable, so it does not clash with the endpoint <M>x</M>.
        </p>
        <Predict
          prompt={<>As the sweep line in Figure 2 crosses the peak of the Gaussian, what does the CDF below do?</>}
          answer={0}
          options={['Climbs fastest', 'Levels off', 'Starts to fall']}
          reveal="Each step adds a strip as tall as the curve, so the climb is steepest at the peak. A CDF never falls: area is never negative."
        />
        <SweepFigure no="2" />
      </Section>

      <Section id="ftc" no="§5" title="The fundamental theorem">
        <p>Figure 2 shows that the slope of the accumulated area equals the height of the curve. Here is why, writing <M>{'A(x) = \\int_a^x f(t)\\,dt'}</M> for the area so far:</p>
        <Steps
          rows={[
            ['A(x + h) - A(x) = \\int_x^{x+h} f(t)\\,dt', 'Moving the sweep line from x to x + h adds just the thin strip between them.'],
            ['\\approx f(x)\\cdot h', 'For small h the strip is nearly a rectangle: height f(x), width h (the gold bar in Figure 2).'],
            ['\\frac{A(x+h) - A(x)}{h} \\approx f(x)', 'Divide by h. The left side is the rise over run of A, its slope over the step.'],
            ['A\'(x) = f(x)', 'As h shrinks the approximation becomes exact (for continuous f). The derivative of accumulated area is the height.'],
          ]}
        />
        <p>
          So integrating undoes differentiating. To find <M>{'\\int_a^b f'}</M>, find any function <M>G</M> with <M>{'G\\,\' = f'}</M> (an <b>antiderivative</b>) and subtract:{' '}
          <M>{'\\int_a^b f(x)\\,dx = G(b) - G(a)'}</M>. For <M>{'x^2'}</M>, <M>{'G = x^3/3'}</M> works because its derivative is <M>{'x^2'}</M>, giving <M>{'8/3 - 0 = 8/3'}</M>.
        </p>
        <Deeper title="Why a density is the derivative of the CDF">
          <p>
            Applied to probability, the theorem says <M>{'f(x) = F\\,\'(x)'}</M>: density is probability per unit length, the rate at which probability accumulates. That is why a density can
            exceed 1. Over a short interval of width <M>h</M> the probability is about <M>{'f(x)\\,h'}</M>, which is small even when <M>{'f(x)'}</M> is large.
          </p>
        </Deeper>
      </Section>

      <Section id="expectation" no="§6" title="Expectation as an integral">
        <p>For a discrete variable the mean is <M>{'\\sum_x x\\,p(x)'}</M>. Replace the sum by an integral and the probability by density times a thin width:</p>
        <MB>{'\\cd{\\E[X]} = \\int_{-\\infty}^{\\infty} x\\,p(x)\\,dx, \\qquad \\mathrm{Var}(X) = \\int_{-\\infty}^{\\infty} (x - \\mu)^2\\,p(x)\\,dx'}</MB>
        <p>
          Read: “weight each value <M>x</M> by its density and add up over every thin strip.” In the figure, the area of <M>{'x\\,p(x)'}</M> right of 0 counts positive (green) and left of 0
          negative (red). Their difference is the mean, the same balance point as in the expectation lesson.
        </p>
        <MeanFigure no="3" />
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Expected loss is an integral you estimate by averaging.</strong> The true risk <M>{'\\int \\text{loss}(x)\\,p(x)\\,dx'}</M> cannot be computed, so training averages the loss
            over samples: a random Riemann sum (Monte Carlo).
          </p>
          <p>
            <strong>Densities must integrate to 1.</strong> Probabilistic models divide by a normalizing constant <M>{'Z = \\int \\tilde p(x)\\,dx'}</M>; when that integral is intractable, whole
            families of methods (MCMC, variational inference) exist to work around it.
          </p>
          <p style={{ margin: 0 }}>
            <strong>CDFs and areas show up in metrics and layers.</strong> AUC is literally the area under the ROC curve, and the GELU activation in transformers is <M>{'x\\,\\Phi(x)'}</M>, where{' '}
            <M>{'\\Phi'}</M> is the Gaussian CDF.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Dropping the width.</strong> Adding heights alone gives <M>{'f(x_1) + \\dots + f(x_n)'}</M>, which grows with <M>n</M>. Each height must be multiplied by{' '}
              <M>{'\\Delta x'}</M>.
            </>,
            <>
              <strong>“Left sums always underestimate.”</strong> Only for rising curves. On a falling curve the left end is the highest point, so left sums overestimate.
            </>,
            <>
              <strong>Reading the CDF’s height as density.</strong> <M>{'F(x)'}</M> is a probability (area so far, between 0 and 1); <M>{'f(x)'}</M> is its slope.
            </>,
            <>
              <strong>Computing <M>{'F(b - a)'}</M> for an interval.</strong> The probability of <M>{'[a, b]'}</M> is <M>{'F(b) - F(a)'}</M>, a difference of two accumulated areas.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="right2"
          prompt={<>Right-end Riemann sum of <M>{'x^2'}</M> on <M>{'[0, 2]'}</M> with <M>{'n = 2'}</M> strips?</>}
          answer={5}
          tol={0.001}
          hint="Δx = 1. The right ends of the two strips are 1 and 2."
          solution={<M>{'1\\cdot(1^2 + 2^2) = 5'}</M>}
        />
        <NumQ
          id="expo1"
          prompt={<>An exponential variable has density <M>{'e^{-x}'}</M> for <M>{'x \\ge 0'}</M> and CDF <M>{'F(x) = 1 - e^{-x}'}</M>. What is <M>{'P(1 \\le X \\le 2)'}</M>? Three decimals.</>}
          answer={Math.exp(-1) - Math.exp(-2)}
          tol={0.003}
          hint="Subtract the accumulated area at 1 from the accumulated area at 2."
          solution={<M>{'F(2) - F(1) = (1 - e^{-2}) - (1 - e^{-1}) = e^{-1} - e^{-2} \\approx 0.233'}</M>}
        />
        <MCQ
          id="slope"
          prompt={<>A CDF rises with slope 0.25 at <M>{'x = 1'}</M>. What is the density there?</>}
          choices={[
            { t: '0.25', ok: true, why: 'The fundamental theorem: the density is the derivative (slope) of the CDF.' },
            { t: '0.75', why: 'That would be 1 − 0.25, a probability of the right tail, not a density.' },
            { t: 'Cannot tell without F(1)', why: 'The height F(1) is not needed: density is about how fast F climbs, not how high it is.' },
          ]}
        />
        <MCQ
          id="unif-mean"
          prompt={<>X is uniform on <M>{'[0, 2]'}</M>, so <M>{'p(x) = 1/2'}</M> there. What is <M>{'\\int x\\,p(x)\\,dx'}</M>?</>}
          choices={[
            { t: '2', why: 'That is ∫x dx over [0, 2] without the density factor 1/2.' },
            { t: '1', ok: true, why: '½ ∫₀² x dx = ½ · 2 = 1, the midpoint, where a uniform distribution balances.' },
            { t: '0.5', why: 'That is the density height, not the mean.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        You can now turn a density into probabilities and means. Likelihood flips the question: given data, which density’s parameters make it most probable, and why that gives the losses you already use.
      </Callout>
    </>
  )
}
