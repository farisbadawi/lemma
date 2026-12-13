import { useMemo, useRef, useState, type PointerEvent as RPE } from 'react'
import { bptt, noiseSeq, type RnnAct } from '../math/rnn'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { useGlide } from '../ui/motion'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const NMAX = 10
const XMAX = 2
const pad = (a: number[]) => [...a, ...new Array(NMAX).fill(0)].slice(0, NMAX)
const INPUTS: Record<string, number[]> = {
  Example: pad([1, -0.5, 0.5]),
  Pulse: pad([1]),
  Silent: pad([]),
  Alternating: Array.from({ length: NMAX }, (_, i) => (i % 2 ? -1 : 1)),
}
const SUB = '₀₁₂₃₄₅₆₇₈₉'
const sub = (k: number) => String(k).split('').map((d) => SUB[+d]).join('')
/** Number for TeX: decimals, or a × 10^k form when very small or very large. */
const tn = (v: number, d = 2) => {
  const s = fmt(v, d)
  const m = s.match(/^(-?[\d.]+)e([+-]?\d+)$/)
  return m ? `${m[1]}\\times 10^{${+m[2]}}` : s
}
/** Number for SVG text, at most 5 characters. */
const sv = (v: number) => {
  const a = Math.abs(v)
  const s = a !== 0 && (a < 0.005 || a >= 100) ? v.toExponential(0) : a >= 10 ? v.toFixed(1) : v.toFixed(2)
  return s.replace('e+', 'e').replace(/-/g, '−')
}
const fill = (v: number, c: string) => `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : c} ${Math.round(6 + Math.min(1, Math.abs(v)) * 56)}%, var(--sheet))`
const LBL = { font: '11px var(--sans)', fill: 'var(--ink-3)' }

export function UnrolledFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('rnn-unrolled', { xs: INPUTS.Example, T: 6, w: 0.8, u: 1, b: 0, act: 'tanh' as RnnAct, sel: 3 })
  const svg = useRef<SVGSVGElement>(null)
  const T = st.T
  const r = bptt(st.xs.slice(0, T), { w: st.w, u: st.u, b: st.b, act: st.act })
  // Animation: phase 0..T reveals the forward pass left to right, T+1..2T the backward pass right to left.
  const [ph, setPh] = useState<number | null>(null)
  useLoop(() => setPh((p) => (p === null || p >= 2 * T ? null : p + 1)), ph !== null, 1.6)
  const fwdOn = (k: number) => ph === null || k <= Math.min(ph, T)
  const bwdOn = (k: number) => ph === null || (ph > T && k >= 2 * T - ph + 1)
  const t = ph === null ? Math.min(Math.max(1, st.sel), T) : ph <= T ? Math.max(1, ph) : 2 * T - ph + 1
  const gS = useGlide(r.g, 0.15)
  const hS = useGlide(r.h, 0.15)
  const W = 600
  const H = 336
  const L = 74
  const step = (W - L - 46) / T
  const cx = (k: number) => L + 18 + k * step
  const cs = Math.min(40, step * 0.62)
  const [BT, BB, CY, GT, GB] = [34, 98, 128, 214, 286]
  const gmax = Math.max(1, ...gS.slice(1).map(Math.abs))
  const gy = (x: number) => GT + ((XMAX - x) / (2 * XMAX)) * (GB - GT)
  const setX = (k: number, v: number) => set((s) => ({ ...s, sel: k, xs: s.xs.map((x, i) => (i === k - 1 ? Math.max(-XMAX, Math.min(XMAX, Math.round(v * 10) / 10)) : x)) }))
  const drag = (e: RPE, k: number) => {
    const b = svg.current?.getBoundingClientRect()
    if (b) setX(k, XMAX - ((((e.clientY - b.top) / b.height) * H - GT) / (GB - GT)) * 2 * XMAX)
  }
  const lin = st.act === 'linear'
  const J = r.J
  const geo = T > 1 ? Math.exp(J.slice(2).reduce((a, j) => a + Math.log(Math.abs(j) || 1e-300), 0) / (T - 1)) : Math.abs(J[1])
  const regime = geo < 0.95 ? 'vanishing' : geo > 1.05 ? 'exploding' : 'steady'
  const fwd = lin
    ? `\\cd{h_{${t}}} = \\ca{w}\\,\\cd{h_{${t - 1}}} + \\ca{u}\\,\\cb{x_{${t}}} + \\ca{b} = (\\ca{${fmt(st.w)}})(${tn(r.h[t - 1])}) + (\\ca{${fmt(st.u)}})(\\cb{${fmt(st.xs[t - 1], 1)}}) + \\ca{${fmt(st.b)}} = \\cd{${tn(r.h[t])}}`
    : `\\cd{h_{${t}}} = \\tanh(\\ca{w}\\,\\cd{h_{${t - 1}}} + \\ca{u}\\,\\cb{x_{${t}}} + \\ca{b}) = \\tanh\\big((\\ca{${fmt(st.w)}})(${tn(r.h[t - 1])}) + (\\ca{${fmt(st.u)}})(\\cb{${fmt(st.xs[t - 1], 1)}}) + \\ca{${fmt(st.b)}}\\big) = \\tanh(${tn(r.z[t])}) = \\cd{${tn(r.h[t])}}`
  const ks = Array.from({ length: T - t }, (_, i) => t + 1 + i)
  const bwd =
    t === T
      ? `\\cc{\\frac{\\partial h_{${T}}}{\\partial h_{${T}}}} = 1 \\quad\\text{(the last state, nothing to pass through)}`
      : `\\cc{\\frac{\\partial h_{${T}}}{\\partial h_{${t}}}} = ${ks.map((k) => `J_{${k}}`).join('\\,')} = ${ks.map((k) => `(\\cc{${tn(J[k])}})`).join('')} = \\cc{${tn(r.g[t])}}`
  const k1 = Math.min(t + 1, T)
  const jl = lin ? `J_{${k1}} = \\ca{w} = ${fmt(st.w)}` : `J_{${k1}} = \\ca{w}\\,(1 - \\cd{h_{${k1}}}^2) = (\\ca{${fmt(st.w)}})(1 - ${tn(r.h[k1])}^2) = \\cc{${tn(J[k1])}}`
  return (
    <Figure
      no={no}
      title="An RNN unrolled through time, forward and backward"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="w\ \text{(weight on memory)}" value={st.w} min={-2} max={2} color="var(--ca)" onChange={(w) => set((s) => ({ ...s, w }))} />
          <Slider label="u\ \text{(weight on input)}" value={st.u} min={-2} max={2} color="var(--ca)" onChange={(u) => set((s) => ({ ...s, u }))} />
          <Slider label="b\ \text{(bias)}" value={st.b} min={-1} max={1} color="var(--ca)" onChange={(b) => set((s) => ({ ...s, b }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Memory at the last step">{`h_{${T}}`}</Key>, sv(r.h[T])],
              [<Key c="cc" name="Gradient reaching step 1">{`\\partial h_{${T}}/\\partial h_1`}</Key>, sv(r.g[1])],
              ['Typical factor per step', fmt(geo, 3)],
            ]}
          />
          <div className="hint">
            <span className={'badge ' + (regime === 'steady' ? 'ok' : 'warn')}>{regime}</span>{' '}
            {regime === 'vanishing'
              ? `Going back one step multiplies the gradient by about ${fmt(geo)}, so early steps barely hear from the end.`
              : regime === 'exploding'
                ? `Going back one step multiplies the gradient by about ${fmt(geo)}, so early steps get enormous updates.`
                : 'Each step back multiplies the gradient by about 1, so it neither fades nor blows up.'}
          </div>
          <div className="hint">Drag the blue input dots up or down. Click any column to see its arithmetic below.</div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => setPh(ph === null ? 0 : null)}>
            <Icon name={ph === null ? 'play' : 'pause'} size={14} /> {ph === null ? 'Play forward, then backward' : 'Stop'}
          </button>
          <Seg value="" label="Input presets" options={Object.keys(INPUTS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, xs: INPUTS[k] }))} />
          <Seg value={st.T} label="Sequence length" options={[4, 6, 8, 10].map((n) => ({ v: n, l: `T = ${n}` }))} onChange={(n) => set((s) => ({ ...s, T: n }))} />
          <Seg value={st.act} label="Activation" options={[{ v: 'tanh', l: 'tanh' }, { v: 'linear', l: 'no squashing' }]} onChange={(act) => set((s) => ({ ...s, act }))} />
        </>
      }
    >
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Unrolled recurrent network: inputs, hidden states and the gradient reaching each state" style={{ display: 'block', touchAction: 'none', userSelect: 'none' }}>
        <rect x={cx(t) - step / 2} y={22} width={step} height={H - 26} rx={6} fill="color-mix(in oklab, var(--ce) 9%, transparent)" />
        <text x={6} y={70} style={{ ...LBL, fill: 'var(--cc)' }}>gradient</text>
        <text x={6} y={84} style={{ ...LBL, fill: 'var(--cc)' }}>{`∂h${sub(T)}/∂hₜ`}</text>
        <text x={6} y={116} style={{ ...LBL, fill: 'var(--cc)' }}>backward</text>
        <text x={6} y={CY + cs / 2 + 4} style={{ ...LBL, fill: 'var(--cd)' }}>state hₜ</text>
        <text x={6} y={(GT + GB) / 2 + 4} style={{ ...LBL, fill: 'var(--cb)' }}>input xₜ</text>
        {gmax > 1 && <line x1={cx(1) - step / 2} x2={cx(T) + step / 2} y1={BB - (BB - BT) / gmax} y2={BB - (BB - BT) / gmax} stroke="var(--ink-3)" strokeDasharray="3 3" />}
        <line x1={cx(1) - step / 2} x2={cx(T) + step / 2} y1={BB} y2={BB} stroke="var(--rule)" />
        <line x1={cx(T)} x2={cx(1) - 8} y1={112} y2={112} stroke="var(--cc)" strokeWidth={1.4} />
        <path d={`M${cx(1) - 8} 112 l7 -4 v8 z`} fill="var(--cc)" />
        {Array.from({ length: T + 1 }, (_, k) => {
          const x = cx(k)
          const h = r.h[k]
          const g = r.g[k]
          const bh = ((BB - BT) * Math.min(1, Math.abs(gS[k]) / gmax)) || 0
          const fade = { transition: 'opacity 260ms ease-out' }
          return (
            <g key={k}>
              {k > 0 && (
                <g onClick={() => set((s) => ({ ...s, sel: k }))} style={{ cursor: 'pointer', ...fade }} opacity={bwdOn(k) ? 1 : 0}>
                  <rect x={x - step / 2} y={BT - 14} width={step} height={BB - BT + 14} fill="transparent" />
                  <rect x={x - cs * 0.3} y={BB - bh} width={cs * 0.6} height={Math.max(0.8, bh)} rx={2} fill="var(--cc)" opacity={g < 0 ? 0.5 : 1} />
                  <text x={x} y={BB - bh - 4} textAnchor="middle" style={{ font: '500 10px var(--mono)', fill: 'var(--ink-2)' }}>
                    {sv(g)}
                  </text>
                </g>
              )}
              {k > 0 && step - cs > 6 && (
                <g>
                  <line x1={cx(k - 1) + cs / 2 + 1} x2={x - cs / 2 - 4} y1={CY + cs / 2} y2={CY + cs / 2} stroke="var(--ca)" strokeWidth={0.8 + 1.6 * Math.min(2, Math.abs(st.w))} />
                  <path d={`M${x - cs / 2 - 1} ${CY + cs / 2} l-6 -3.5 v7 z`} fill="var(--ca)" />
                  {step - cs > 18 && (
                    <text x={(cx(k - 1) + x) / 2} y={CY + cs / 2 - 6} textAnchor="middle" style={{ font: 'italic 12px var(--serif)', fill: 'var(--ca)' }}>
                      w
                    </text>
                  )}
                </g>
              )}
              <rect
                x={x - cs / 2}
                y={CY}
                width={cs}
                height={cs}
                rx={6}
                fill={k === 0 ? 'var(--paper-2)' : fill(hS[k], 'var(--cd)')}
                opacity={fwdOn(k) ? 1 : 0.18}
                stroke={k === t ? 'var(--ink)' : 'var(--ink-3)'}
                strokeWidth={k === t ? 2 : 1}
                onClick={() => k > 0 && set((s) => ({ ...s, sel: k }))}
                style={{ cursor: k > 0 ? 'pointer' : undefined, ...fade }}
              />
              <text x={x} y={CY + cs / 2 + 4} textAnchor="middle" pointerEvents="none" opacity={fwdOn(k) ? 1 : 0} style={{ font: '500 10.5px var(--mono)', fill: 'var(--ink)', ...fade }}>
                {sv(h)}
              </text>
              {k === 0 && (
                <text x={x} y={CY + cs + 14} textAnchor="middle" style={LBL}>
                  h₀
                </text>
              )}
              {k > 0 && (
                <g>
                  <line x1={x} x2={x} y1={GT - 8} y2={CY + cs + 6} stroke="var(--ca)" strokeWidth={0.8 + 1.6 * Math.min(2, Math.abs(st.u))} />
                  <path d={`M${x} ${CY + cs + 1} l-3.5 6 h7 z`} fill="var(--ca)" />
                  {step > 40 && (
                    <text x={x + 6} y={(GT + CY + cs) / 2 + 2} style={{ font: 'italic 12px var(--serif)', fill: 'var(--ca)' }}>
                      u
                    </text>
                  )}
                  <g
                    tabIndex={0}
                    role="slider"
                    aria-label={`Input x${k}`}
                    aria-valuenow={st.xs[k - 1]}
                    aria-valuemin={-XMAX}
                    aria-valuemax={XMAX}
                    style={{ cursor: 'ns-resize', outline: 'none' }}
                    onPointerDown={(e) => {
                      ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
                      drag(e, k)
                    }}
                    onPointerMove={(e) => e.buttons && drag(e, k)}
                    onKeyDown={(e) => {
                      const d = e.key === 'ArrowUp' ? 0.1 : e.key === 'ArrowDown' ? -0.1 : 0
                      if (d) (e.preventDefault(), setX(k, st.xs[k - 1] + d))
                    }}
                  >
                    <rect x={x - step / 2 + 2} y={GT - 6} width={step - 4} height={GB - GT + 12} fill="transparent" />
                    <rect x={x - 2.5} y={GT} width={5} height={GB - GT} rx={2.5} fill="var(--rule)" />
                    <line x1={x - 7} x2={x + 7} y1={gy(0)} y2={gy(0)} stroke="var(--ink-3)" />
                    <rect x={x - 2.5} y={Math.min(gy(0), gy(st.xs[k - 1]))} width={5} height={Math.abs(gy(st.xs[k - 1]) - gy(0))} fill="var(--cb)" />
                    <circle cx={x} cy={gy(st.xs[k - 1])} r={6.5} fill="var(--sheet)" stroke="var(--cb)" strokeWidth={2.2} />
                  </g>
                  <text x={x} y={GB + 18} textAnchor="middle" style={{ font: '500 10.5px var(--mono)', fill: 'var(--cb)' }}>
                    {sv(st.xs[k - 1])}
                  </text>
                  <text x={x} y={H - 6} textAnchor="middle" style={{ ...LBL, fill: k === t ? 'var(--ink)' : 'var(--ink-3)' }}>
                    {`t=${k}`}
                  </text>
                </g>
              )}
            </g>
          )
        })}
      </svg>
      <div className="live" style={{ marginTop: 8 }} dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}&${fwd}\\\\[4pt] &${bwd}\\\\[4pt] &${jl}\\end{aligned}`, true) }} />
    </Figure>
  )
}

const N = 30
export function HorizonFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('rnn-horizon', { w: 1.2, sigma: 0.5, seed: 3 })
  const xs = useMemo(() => noiseSeq(N, st.sigma, st.seed), [st.sigma, st.seed])
  const r = bptt(xs, { w: st.w, u: 1, b: 0, act: 'tanh' })
  const lg = (v: number) => Math.max(-10, Math.min(10, Math.log10(Math.abs(v) || 1e-300)))
  const actual = Array.from({ length: N + 1 }, (_, n) => [n, lg(r.g[N - n])])
  const bound = Array.from({ length: N + 1 }, (_, n) => [n, lg(Math.abs(st.w) ** n)])
  const below = actual.findIndex(([, y]) => y < -3)
  return (
    <Figure
      no={no}
      title="Thirty steps back: how much gradient survives"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="w\ \text{(weight on memory)}" value={st.w} min={0} max={2} color="var(--ca)" onChange={(w) => set((s) => ({ ...s, w }))} />
          <Slider label="\text{input size }\sigma" value={st.sigma} min={0} max={2} color="var(--cb)" onChange={(sigma) => set((s) => ({ ...s, sigma }))} />
          <Readout
            rows={[
              ['Steps back', <span>with tanh / bound</span>],
              ...[10, 20, 30].map((n): [string, string] => [`${n} steps back`, `${sv(r.g[N - n])} / ${sv(Math.abs(st.w) ** n)}`]),
              ['Below 0.001 after', below < 0 ? 'never (in 30)' : `${below} steps`],
            ]}
          />
          <div className="hint">Set the input size to 0: the hidden state stays at 0, tanh has slope 1 there, and the two curves coincide.</div>
        </>
      }
      foot={
        <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
          <Icon name="shuffle" size={13} /> New random inputs
        </button>
      }
    >
      <div style={{ font: '500 12px var(--sans)', color: 'var(--ink-2)', margin: '2px 0 4px 38px' }}>Size of the gradient n steps back, on a log scale: each gridline up is ×10</div>
      <Plot dom={[0, N, -10, 10]} aspect={1.9} maxH={330} label="Log of the gradient magnitude against steps back" xlabel="steps back n" ylabel="log₁₀ |∂h_T/∂h_{T−n}|">
        {(s) => (
          <>
            <rect x={s.x(0)} y={s.y(-3)} width={s.x(N) - s.x(0)} height={s.y(-10) - s.y(-3)} fill="color-mix(in oklab, var(--neg) 7%, transparent)" />
            <text x={s.x(0) + 6} y={s.y(-10) - 8} style={{ font: '11px var(--sans)', fill: 'var(--neg)' }}>
              under 0.001: the early step learns almost nothing
            </text>
            <line x1={s.x(0)} x2={s.x(N)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
            <path d={pathOf(s, bound)} fill="none" stroke="var(--ink-3)" strokeWidth={1.2} strokeDasharray="5 4" />
            <path d={pathOf(s, actual)} fill="none" stroke="var(--cc)" strokeWidth={2} strokeLinejoin="round" />
            <text x={s.x(N) - 4} y={Math.max(s.y(10) + 12, s.y(bound[N][1]) - 7)} textAnchor="end" style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }}>
              |w|ⁿ, the ceiling (exact with no squashing)
            </text>
            <text x={s.x(N) - 4} y={Math.min(s.y(-10) - 22, s.y(actual[N][1]) + 16)} textAnchor="end" style={{ font: '600 11.5px var(--sans)', fill: 'var(--cc)' }}>
              actual gradient, with tanh
            </text>
            {actual.map(([n, y]) => n % 5 === 0 && <circle key={n} cx={s.x(n)} cy={s.y(y)} r={3.2} fill="var(--cc)" />)}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <UnrolledFigure />
    <HorizonFigure />
  </>
)

export default function RNN() {
  return (
    <>
      <Question>A sentence arrives one word at a time. How can a network carry the start of it in mind until the end, and why does training it to do so turn out to be so hard?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          The networks so far take one fixed-size input and give one output. A sentence, a melody or a stock price is a <em>sequence</em> of any length, and order matters. The recurrent idea
          is simple: read one item at a time, and keep a small running memory called the <strong>hidden state</strong> <M>{'\\cd{h_t}'}</M>.
        </p>
        <p>
          At every step the same little rule mixes the old memory with the new input to make the new memory. Drawing a copy of that rule for every step gives the <strong>unrolled</strong>{' '}
          picture below: a chain of identical cells, each handing its state to the next. It looks like a deep network, one layer per time step, except every layer shares the same weights.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Choose the <b>Pulse</b> preset (input 1 at step 1, then silence) and set <M>{'\\ca{w} = 0.5'}</M>. How much of the pulse is still in <M>{'\\cd{h_6}'}</M>?
          </>
        }
        options={['Most of it', 'About half', 'Almost none']}
        reveal="Each step multiplies the old memory by roughly w, so after five silent steps about 0.5⁵ ≈ 3% is left. Then try w = 1 and w = 1.5."
      />
      <UnrolledFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>For a network with one hidden number, the rule applied at step <M>t</M> is</p>
        <MB>{'\\cd{h_t} = \\tanh\\big(\\ca{w}\\,\\cd{h_{t-1}} + \\ca{u}\\,\\cb{x_t} + \\ca{b}\\big)'}</MB>
        <p>
          In words: take the previous memory times <M>{'\\ca{w}'}</M>, add the new input times <M>{'\\ca{u}'}</M>, add a bias, then squash with tanh. Here <M>{'\\cb{x_t}'}</M> is the input at
          step <M>t</M>, <M>{'\\cd{h_{t-1}}'}</M> is the memory from the step before (with <M>{'h_0 = 0'}</M>), <M>{'\\ca{w}'}</M> is the <strong>recurrent weight</strong>, <M>{'\\ca{u}'}</M>{' '}
          the input weight and <M>{'\\ca{b}'}</M> the bias. The <Term t="activation">activation</Term> tanh keeps every state between −1 and 1.
        </p>
        <p>Real networks hold a vector of hidden numbers, so the weights become matrices, and an output is read from the state at each step:</p>
        <MB>{'\\cd{\\mathbf h_t} = \\tanh\\big(\\ca{W}\\cd{\\mathbf h_{t-1}} + \\ca{U}\\cb{\\mathbf x_t} + \\ca{\\mathbf b}\\big), \\qquad \\hat{\\mathbf y}_t = V\\cd{\\mathbf h_t} + \\mathbf c'}</MB>
        <p>
          <M>{'\\ca{W}'}</M> mixes the old memory, <M>{'\\ca{U}'}</M> brings in the input, and <M>V</M> turns the memory into a prediction. Crucially there is only one <M>{'\\ca{W}'}</M>: the
          same <Term t="parameter">parameters</Term> are reused at every step, which is why an RNN can read sequences of any length.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1: <M>{'\\ca{w} = 0.8,\\ \\ca{u} = 1,\\ \\ca{b} = 0'}</M>, inputs <M>{'\\cb{x} = (1, -0.5, 0.5, 0, 0, 0)'}</M>.
          </p>
          <ol>
            <li>
              <M>{'h_1 = \\tanh(0.8\\cdot 0 + 1) = \\tanh(1) = 0.762'}</M>.
            </li>
            <li>
              <M>{'h_2 = \\tanh(0.8\\cdot 0.762 - 0.5) = \\tanh(0.109) = 0.109'}</M>. The negative input nearly cancelled the memory.
            </li>
            <li>
              <M>{'h_3 = \\tanh(0.8\\cdot 0.109 + 0.5) = \\tanh(0.587) = 0.528'}</M>.
            </li>
            <li>
              Steps 4 to 6 have no input, so the state just decays: <M>{'0.399,\\ 0.309,\\ 0.242'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Click columns 1 to 3 and check each line against the live equation. Section 4 finishes this example with the gradient.</p>
        </Worked>
      </Section>

      <Section id="bptt" no="§4" title="Backpropagation through time">
        <p>
          To train, we need to know how a change to an early state would change the final one, <M>{'\\cc{\\partial h_T/\\partial h_t}'}</M>. Since the unrolled network is just a deep chain, we
          apply <Term t="backprop">backpropagation</Term> to it. This is called <strong>backpropagation through time</strong> (BPTT). The <Term t="chain">chain rule</Term> says: multiply the
          sensitivities of every link between <M>t</M> and <M>T</M>.
        </p>
        <Steps
          rows={[
            ['h_T = f(h_{T-1}),\\; h_{T-1} = f(h_{T-2}),\\;\\dots,\\; h_{t+1} = f(h_t)', 'The final state depends on h_t only through this chain of steps (each f also uses that step’s input).'],
            ['\\frac{\\partial h_T}{\\partial h_t} = \\frac{\\partial h_T}{\\partial h_{T-1}}\\cdot\\frac{\\partial h_{T-1}}{\\partial h_{T-2}}\\cdots\\frac{\\partial h_{t+1}}{\\partial h_t}', 'Chain rule: sensitivities along a chain multiply.'],
            ['J_k := \\frac{\\partial h_k}{\\partial h_{k-1}} = \\tanh\'(z_k)\\cdot w, \\quad z_k = w h_{k-1} + u x_k + b', 'Name each link J_k (its Jacobian, which for one number is an ordinary derivative). Differentiate h_k = tanh(z_k): the outer derivative times ∂z_k/∂h_{k−1} = w.'],
            ['\\tanh\'(z_k) = 1 - \\tanh^2(z_k) = 1 - h_k^2', 'A standard identity for tanh, convenient because h_k is already stored from the forward pass.'],
            ['\\frac{\\partial h_T}{\\partial h_t} = \\prod_{k=t+1}^{T} w\\,(1 - h_k^2) = w^{\\,T-t}\\prod_{k=t+1}^{T}(1 - h_k^2)', 'Substitute. ∏ means “multiply these together”. The same w appears T − t times.'],
            ['\\left|\\frac{\\partial h_T}{\\partial h_t}\\right| \\le |w|^{\\,T-t}', 'Every factor 1 − h_k² is between 0 and 1, so the squashing can only shrink the product.'],
          ]}
        />
        <p>
          That last line is the whole story. If <M>{'|w| < 1'}</M>, the gradient shrinks at least geometrically, like <M>{'0.5, 0.25, 0.125, \\dots'}</M>: it <strong>vanishes</strong>. If{' '}
          <M>{'|w| > 1'}</M>, it can grow like <M>{'1.5, 2.25, 3.4, \\dots'}</M>: it <strong>explodes</strong>, but only while the states stay near 0 where tanh is not squashing. Large{' '}
          <M>w</M> usually pushes <M>h</M> towards ±1, where <M>{'1 - h^2'}</M> is tiny, and the gradient vanishes anyway.
        </p>
        <Worked title="Worked example, continued">
          <p style={{ margin: 0 }}>
            With the defaults, <M>{'h_5 = 0.309'}</M> and <M>{'h_6 = 0.242'}</M>. So <M>{'J_5 = 0.8(1 - 0.309^2) = 0.724'}</M> and <M>{'J_6 = 0.8(1 - 0.242^2) = 0.753'}</M>, giving{' '}
            <M>{'\\partial h_6/\\partial h_4 = 0.724 \\times 0.753 = 0.545'}</M>. Click column 4 in Figure 1 to see the same product.
          </p>
        </Worked>
        <HorizonFigure no="2" />
        <p>
          On a log scale, multiplying by the same factor every step draws a straight line, so the dashed line is <M>{'|w|^n'}</M> exactly. The ochre curve can never rise above it. Long-range
          patterns, like a verb agreeing with a subject twenty words back, sit far to the right of this plot, where almost no gradient arrives.
        </p>
        <Deeper title="The vector case: products of Jacobian matrices">
          <p>
            With a hidden vector, each link is a matrix: <M>{'J_k = \\operatorname{diag}(1 - \\mathbf h_k^2)\\,W'}</M>, and the gradient is the matrix product <M>{'J_T J_{T-1}\\cdots J_{t+1}'}</M>.
            The role of <M>{'|w|'}</M> is taken by the largest stretch factor of <M>W</M> (its largest singular value). If it is below 1, vanishing is guaranteed; above 1, exploding becomes
            possible. This is the result of Pascanu, Mikolov and Bengio (2013).
          </p>
        </Deeper>
        <Deeper title="Two practical fixes: clipping and truncation">
          <p>
            <strong>Gradient clipping</strong> rescales the gradient whenever its length exceeds a threshold, so an explosion cannot throw the weights far away. It treats the symptom of
            exploding gradients and works well. <strong>Truncated BPTT</strong> only backpropagates a fixed number of steps, which saves memory but gives up on long-range learning
            deliberately. Neither helps with vanishing gradients; that needs a different cell, the subject of the next lesson.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Language and speech before transformers.</strong> From about 2014 to 2017, machine translation, speech recognition and text generation ran on recurrent networks
            (mostly their gated versions, LSTMs and GRUs).
          </p>
          <p>
            <strong>Streaming and small devices.</strong> An RNN needs only its current state to process the next item, so memory use does not grow with sequence length. That still makes
            recurrence attractive for on-device audio and sensor data.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The recurrence is back.</strong> State-space models such as Mamba are recurrences with carefully designed, near-1 transition factors, chosen exactly so gradients survive
            thousands of steps.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Thinking each time step has its own weights.</strong> The unrolled picture has many cells but one <M>w</M>, one <M>u</M> and one <M>b</M>. The gradient for{' '}
              <M>w</M> is the <em>sum</em> of its contributions from every step.
            </>,
            <>
              <strong>“|w| &gt; 1 always explodes.”</strong> Only without squashing. With tanh, large <M>w</M> saturates the state and the factor <M>{'w(1 - h^2)'}</M> can fall below 1.
            </>,
            <>
              <strong>Confusing the hidden state with the output.</strong> <M>{'h_t'}</M> is internal memory; the prediction is a separate layer <M>{'\\hat y_t = V h_t + c'}</M> read from it.
            </>,
            <>
              <strong>Believing vanishing gradients mean the network forgets.</strong> The forward pass can still carry information (try <M>{'w = 1.5'}</M>). Vanishing gradients mean training
              cannot <em>learn</em> to use it, because the error signal never reaches the early steps.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="jac"
          prompt={
            <>
              A tanh RNN has <M>{'w = 0.8'}</M> and <M>{'h_5 = 0.5'}</M>. What is <M>{'J_5 = \\partial h_5/\\partial h_4'}</M>?
            </>
          }
          answer={0.6}
          tol={0.001}
          hint="Use J_k = w(1 − h_k²). Square 0.5 first."
          solution={<M>{'0.8\\,(1 - 0.25) = 0.8 \\times 0.75 = 0.6'}</M>}
        />
        <NumQ
          id="horizon"
          prompt={
            <>
              Every link has <M>{'J_k = 0.9'}</M>. What is <M>{'\\partial h_{30}/\\partial h_0'}</M>? Give three decimals.
            </>
          }
          answer={0.0424}
          tol={0.02}
          hint="Thirty links, each multiplying by 0.9: compute 0.9 to the power 30."
          solution={
            <>
              <M>{'0.9^{30} \\approx 0.042'}</M>. Even a factor this close to 1 leaves only about 4% of the signal after 30 steps.
            </>
          }
        />
        <MCQ
          id="saturate"
          prompt={
            <>
              A tanh RNN with <M>{'w = 1.5'}</M> reads a pulse and its state settles near <M>{'h = 0.86'}</M>. What happens to the gradient going backwards?
            </>
          }
          choices={[
            { t: 'It explodes, because |w| > 1', why: 'That ignores the tanh slope. Each factor is w(1 − h²), not w alone.' },
            { t: 'It vanishes, because each factor is 1.5 × (1 − 0.86²) ≈ 0.39', ok: true, why: 'Saturation shrinks the tanh slope to about 0.26, so each step back multiplies by about 0.39. Check it with the Pulse preset in Figure 1.' },
            { t: 'It stays at exactly 1', why: 'That would need every factor w(1 − h²) to equal 1, which requires h² = 1/3 at every step.' },
          ]}
        />
        <MCQ
          id="shared"
          prompt="An RNN with one hidden number is unrolled over 100 steps. How many recurrent weights does gradient descent update?"
          choices={[
            { t: '100, one per step', why: 'The steps are copies of the same cell; they share the weight.' },
            { t: 'One, whose gradient is the sum of 100 contributions', ok: true, why: 'Weight sharing means one w. Each step adds its own term to ∂L/∂w, and the terms from far-away steps are the ones scaled by the vanishing product.' },
            { t: '99, one per link between steps', why: 'Every link uses the same w, so there is only one number to update.' },
          ]}
        />
      </Section>
      <Callout label="Up next">
        The trouble is a product of many factors, each a multiplication by roughly <M>w</M>. The LSTM changes the shape of the memory path so that going back one step means adding, with a
        gate close to 1, instead of squashing and multiplying.
      </Callout>
    </>
  )
}
