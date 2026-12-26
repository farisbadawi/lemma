import type { ReactNode } from 'react'
import { type Prec, EXP_LIMITS, naiveSoftmax, runningLik, stableSoftmax, tokenProbs } from '../math/lse'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

/* Colours: logits red (you control), the shift c and max m violet, probabilities green, failures red (--neg). */
const SUB = ['₁', '₂', '₃', '₄']

function num(v: number, d = 4): ReactNode {
  if (Number.isNaN(v)) return <b style={{ color: 'var(--neg)' }}>NaN</b>
  if (!isFinite(v)) return <b style={{ color: 'var(--neg)' }}>{v > 0 ? '∞' : '−∞'}</b>
  if (v === 0) return '0'
  const a = Math.abs(v)
  return (a >= 1e5 || a < 1e-3 ? v.toExponential(2) : String(+v.toFixed(d))).replace('-', '−')
}

/** Probability bar: green when finite, red hatching for NaN, with a ghost outline of the correct value. */
function PBar({ p, truth }: { p: number; truth: number }) {
  const bad = !Number.isFinite(p)
  return (
    <div style={{ position: 'relative', height: 14, background: 'var(--paper-2)', borderRadius: 3, overflow: 'hidden' }}>
      <div style={{ position: 'absolute', inset: 0, width: `${Math.max(0, Math.min(1, truth)) * 100}%`, border: '1px dashed var(--cd)', borderRadius: 3, opacity: 0.6 }} />
      <div
        style={{
          position: 'absolute',
          inset: 0,
          width: bad ? '100%' : `${Math.max(0, Math.min(1, p)) * 100}%`,
          background: bad ? 'repeating-linear-gradient(135deg, color-mix(in oklab, var(--neg) 35%, transparent) 0 4px, transparent 4px 8px)' : 'var(--cd)',
          transition: 'width 300ms ease-out',
          borderRadius: 3,
        }}
      />
    </div>
  )
}

const PRESETS: Record<string, number[]> = { small: [2, 1, 0.5, -1], large: [1000, 999, 998, -1000], negative: [-1000, -1001, -1003, -1010], mixed: [800, -800, 0, 5] }

export function SoftmaxFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lse-fig1', { z: PRESETS.small, prec: 64 as Prec, y: 0 })
  const z = st.z
  const nv = naiveSoftmax(z, st.prec)
  const sb = stableSoftmax(z, st.prec)
  const ceN = -Math.log(nv.p[st.y])
  const ceS = sb.lse - z[st.y]
  const ok = (v: number[]) => v.every(Number.isFinite)
  const head = (t: string, good: boolean) => (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
      <span style={{ font: '600 13px var(--sans)' }}>{t}</span>
      <span className={good ? 'badge ok' : 'badge warn'}>{good ? 'all finite' : 'broken'}</span>
    </div>
  )
  const grid = { display: 'grid', gridTemplateColumns: '28px minmax(0, 0.9fr) minmax(0, 1fr) minmax(0, 1.3fr)', gap: '5px 8px', alignItems: 'center', font: '500 12px var(--mono)' } as const
  const panel = (first: number[], e: number[], p: number[], cols: [string, string]) => (
    <div style={grid}>
      <span />
      <span className="hint" dangerouslySetInnerHTML={{ __html: tex(cols[0]) }} />
      <span className="hint" dangerouslySetInnerHTML={{ __html: tex(cols[1]) }} />
      <span className="hint" dangerouslySetInnerHTML={{ __html: tex('p_i') }} />
      {z.map((_, i) => (
        <div key={i} style={{ display: 'contents' }}>
          <span style={{ color: i === st.y ? 'var(--ink)' : 'var(--ink-3)', fontWeight: i === st.y ? 700 : 500 }}>{i + 1}</span>
          <span style={{ color: 'var(--ca)' }}>{num(first[i], 1)}</span>
          <span>{num(e[i])}</span>
          <span style={{ display: 'grid', gridTemplateColumns: '1fr 48px', gap: 6, alignItems: 'center' }}>
            <PBar p={p[i]} truth={sb.p[i]} />
            <span style={{ color: Number.isFinite(p[i]) ? 'var(--cd)' : undefined }}>{num(p[i], 3)}</span>
          </span>
        </div>
      ))}
    </div>
  )
  return (
    <Figure
      no={no}
      title="The same softmax, computed naively and stably"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          {z.map((v, i) => (
            <Slider key={i} label={`z_${i + 1}\\ \\text{(raw score)}`} value={v} min={-1000} max={1000} step={0.5} digits={1} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, z: s.z.map((q, j) => (j === i ? x : q)) }))} />
          ))}
          <Seg value={st.prec} label="Precision" options={[{ v: 64 as Prec, l: 'float64' }, { v: 32 as Prec, l: 'float32 (GPU)' }]} onChange={(prec) => set((s) => ({ ...s, prec }))} />
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <span className="hint">True class</span>
            <Seg value={st.y} label="True class y" options={[0, 1, 2, 3].map((v) => ({ v, l: String(v + 1) }))} onChange={(y) => set((s) => ({ ...s, y }))} />
          </span>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\operatorname{LSE} &= \\ce{m} + \\log\\textstyle\\sum_j e^{z_j - \\ce{m}}\\\\ &= \\ce{${fmt(sb.m, 1)}} + \\log ${fmt(sb.S, 4)} = \\cd{${fmt(sb.lse, 4)}}\\\\ \\text{CE} &= \\operatorname{LSE} - z_{${st.y + 1}} = \\cd{${fmt(ceS, 4)}}\\end{aligned}`, true) }} />
        </>
      }
      foot={
        <>
          <Seg value="" label="Logit presets" options={[{ v: 'small', l: 'Small' }, { v: 'large', l: 'Large' }, { v: 'negative', l: 'Very negative' }, { v: 'mixed', l: 'Mixed' }]} onChange={(k) => set((s) => ({ ...s, z: PRESETS[k] }))} />
          <span>Dashed outlines show the correct probabilities.</span>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 18, padding: '6px 4px' }}>
        <div>
          {head('Naive: exponentiate, then divide', ok(nv.p))}
          {panel(z, nv.e, nv.p, ['z_i', 'e^{z_i}'])}
          <Readout rows={[[<>Naive sum <M>{'\\textstyle\\sum_j e^{z_j}'}</M></>, num(nv.S)], [<>Cross-entropy <M>{'-\\log p_y'}</M></>, num(ceN)]]} />
        </div>
        <div>
          {head(`Stable: subtract the max first (m = ${+sb.m.toFixed(1)})`, ok(sb.p))}
          {panel(sb.d, sb.e, sb.p, ['z_i - \\ce{m}', 'e^{z_i - \\ce{m}}'])}
          <Readout rows={[[<>Sum after subtracting the max <M>{'\\textstyle\\sum_j e^{z_j - m}'}</M></>, num(sb.S)], [<>Cross-entropy <M>{'\\operatorname{LSE} - z_y'}</M></>, num(ceS)]]} />
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: slide every logit by c ---------- */

const SHIFT: Record<string, { l: string; z: number[] }> = {
  large: { l: 'Large', z: [1000, 998, 995, 990] },
  negative: { l: 'Very negative', z: [-1000, -1002, -1005, -1010] },
  spread: { l: 'Spread out', z: [800, 0, -300, -900] },
}

function ShiftFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('lse-fig2', { preset: 'large', c: 0 })
  const z = SHIFT[st.preset].z
  const m = Math.max(...z)
  const [c] = useGlide([st.c], 6, 1500)
  const sh = z.map((v) => v - c)
  const nv = naiveSoftmax(sh, 64)
  const truth = stableSoftmax(z, 64).p
  const L = EXP_LIMITS[64]
  const lo = Math.min(0, m) - 900
  const hi = Math.max(0, m) + 900
  const good = nv.p.every(Number.isFinite)
  const D = 1150
  const W = 640
  const cl = (v: number) => Math.max(-D, Math.min(D, v))
  const bx = (v: number) => 20 + ((cl(v) + D) / (2 * D)) * (W - 40)
  return (
    <Figure
      no={no}
      title="Slide every logit by the same amount c: the probabilities never change, overflow does"
      side={
        <>
          <Slider label="\text{shift } \ce{c}" value={st.c} min={lo} max={hi} step={1} digits={0} color="var(--ce)" onChange={(v) => set((s) => ({ ...s, c: v }))} />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn primary" onClick={() => set((s) => ({ ...s, c: m }))}>
              Subtract the max (c = {m})
            </button>
            <button className="btn ghost" onClick={() => set((s) => ({ ...s, c: 0 }))}>
              c = 0
            </button>
          </div>
          <Readout
            rows={[
              [<>Largest exponent <M>{'z_{\\max} - c'}</M></>, num(m - c, 1)],
              [<>Largest term after the shift <M>{'e^{z_{\\max} - c}'}</M></>, num(Math.exp(m - c))],
              [<>Sum after the shift <M>{'\\textstyle\\sum_j e^{z_j - c}'}</M></>, num(nv.S)],
              ['Naive softmax', good ? <span className="c-d">correct</span> : <b style={{ color: 'var(--neg)' }}>{nv.S === Infinity ? '∞ / ∞ = NaN' : '0 / 0 = NaN'}</b>],
            ]}
          />
          <div className="hint">
            float64 can only hold <M>{'e^x'}</M> for <M>x</M> between about −745 and 709 (float32: −104 to 88.7). Subtracting the max always lands the largest logit on 0, where <M>{'e^0 = 1'}</M>.
          </div>
        </>
      }
      foot={<Seg value={st.preset} label="Logits" options={Object.keys(SHIFT).map((k) => ({ v: k, l: SHIFT[k].l }))} onChange={(k) => set({ preset: k, c: 0 })} />}
    >
      <svg viewBox={`0 0 ${W} 270`} width="100%" role="img" aria-label="Shifted logits on a number line with the float64 exponent limits, and the resulting probabilities" style={{ display: 'block' }}>
        <rect x={bx(L.over)} y={14} width={bx(D) - bx(L.over)} height={86} fill="var(--neg)" fillOpacity={0.09} />
        <rect x={bx(-D)} y={14} width={bx(L.under) - bx(-D)} height={86} fill="var(--ink-3)" fillOpacity={0.09} />
        <text x={bx(D) - 6} y={28} textAnchor="end" style={{ font: '500 11px var(--sans)', fill: 'var(--neg)' }}>
          eˣ overflows to ∞
        </text>
        <text x={bx(-D) + 6} y={28} style={{ font: '500 11px var(--sans)', fill: 'var(--ink-3)' }}>
          eˣ underflows to 0
        </text>
        <line x1={bx(-D)} x2={bx(D)} y1={70} y2={70} stroke="var(--ink-4)" />
        {[-1000, -500, 0, 500, 1000].map((t) => (
          <g key={t}>
            <line x1={bx(t)} x2={bx(t)} y1={66} y2={74} stroke="var(--ink-4)" />
            <text x={bx(t)} y={92} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {String(t).replace('-', '−')}
            </text>
          </g>
        ))}
        <line x1={bx(0)} x2={bx(0)} y1={36} y2={100} stroke="var(--ink-3)" strokeDasharray="3 3" />
        <text x={bx(0) + 5} y={46} style={{ font: '500 11px var(--sans)', fill: 'var(--ink-2)' }}>
          0, where e⁰ = 1
        </text>
        {sh.map((v, i) => (
          <g key={i}>
            <circle cx={bx(v)} cy={70 - (i % 2 ? 9 : 0)} r={5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.5} opacity={Math.abs(v) > D ? 0.45 : 1} />
            {i === 0 && (
              <text x={bx(v)} y={56 - 6} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ca)' }}>
                z{SUB[0]} − c
              </text>
            )}
          </g>
        ))}
        <text x={20} y={128} style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
          Naive softmax of the shifted logits (dashed: the correct answer)
        </text>
        {z.map((_, i) => {
          const x0 = 40 + i * 150
          const h = 110
          const p = nv.p[i]
          const ph = Number.isFinite(p) ? p * h : h
          return (
            <g key={i}>
              <rect x={x0} y={250 - truth[i] * h} width={70} height={truth[i] * h} fill="none" stroke="var(--cd)" strokeDasharray="4 3" />
              <rect x={x0} y={250 - ph} width={70} height={ph} fill={Number.isFinite(p) ? 'var(--cd)' : 'var(--neg)'} fillOpacity={Number.isFinite(p) ? 0.85 : 0.18} />
              <text x={x0 + 35} y={244 - ph} textAnchor="middle" style={{ font: '600 11.5px var(--mono)', fill: Number.isFinite(p) ? 'var(--cd)' : 'var(--neg)' }}>
                {Number.isFinite(p) ? p.toFixed(3) : 'NaN'}
              </text>
              <text x={x0 + 35} y={266} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
                p{SUB[i]}
              </text>
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: product of token probabilities ---------- */

const PS = tokenProbs(1000)
function ProductFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('lse-fig3', { n: 300, prec: 64 as Prec })
  const run = runningLik(PS, st.prec)
  const floor = Math.log10(st.prec === 64 ? Number.MIN_VALUE : 2 ** -149)
  const at = run[st.n]
  const l10 = at.logsum / Math.LN10
  const zeroAt = run.findIndex((r) => r.prod === 0)
  return (
    <Figure
      no={no}
      title="Probability of a 1000-token sentence: multiply probabilities, or add their logs"
      side={
        <>
          <Slider label="n \text{ (tokens so far)}" value={st.n} min={1} max={1000} step={1} digits={0} color="var(--ca)" onChange={(n) => set((s) => ({ ...s, n }))} />
          <Seg value={st.prec} label="Precision" options={[{ v: 64 as Prec, l: 'float64' }, { v: 32 as Prec, l: 'float32' }]} onChange={(prec) => set((s) => ({ ...s, prec }))} />
          <Readout
            rows={[
              [<span className="c-a">Product of the n probabilities</span>, num(at.prod)],
              [<span className="c-d">Sum of their logs</span>, num(at.logsum, 2)],
              ['So the product really is', `10^${fmt(l10, 1)}`.replace('-', '−')],
              ['Perplexity, e^(−mean log p)', num(Math.exp(-at.logsum / st.n), 3)],
            ]}
          />
          <div className="hint">
            Each token has probability between 0.05 and 0.9. The product becomes exactly 0 after {zeroAt} tokens in {st.prec === 64 ? 'float64' : 'float32'}; the log-sum just keeps going down a straight line.
          </div>
        </>
      }
    >
      <Plot dom={[0, 1000, -420, 10]} aspect={2} maxH={330} label="log10 of the running product and of the running sum of logs" xlabel="tokens" ylabel="log₁₀ probability">
        {(s) => (
          <>
            <rect x={s.x(0)} y={s.y(floor)} width={s.x(1000) - s.x(0)} height={s.y(-420) - s.y(floor)} fill="var(--neg)" fillOpacity={0.07} />
            <text x={s.x(990)} y={s.y(floor) + 16} textAnchor="end" style={{ font: '500 11px var(--sans)', fill: 'var(--neg)' }}>
              below the smallest {st.prec === 64 ? 'float64' : 'float32'}: the product is 0
            </text>
            <path d={pathOf(s, run.map((r, i) => [i, r.logsum / Math.LN10]))} fill="none" stroke="var(--cd)" strokeWidth={2} strokeDasharray="6 4" />
            <path d={pathOf(s, run.map((r, i) => [i, r.prod > 0 ? Math.log10(r.prod) : NaN]))} fill="none" stroke="var(--ca)" strokeWidth={2} />
            <line x1={s.x(st.n)} x2={s.x(st.n)} y1={s.y(10)} y2={s.y(-420)} stroke="var(--ink-4)" strokeDasharray="3 3" />
            <circle cx={s.x(st.n)} cy={s.y(at.prod > 0 ? Math.log10(at.prod) : floor)} r={5} fill={at.prod > 0 ? 'var(--ca)' : 'var(--neg)'} />
            <circle cx={s.x(st.n)} cy={s.y(l10)} r={4} fill="var(--cd)" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <SoftmaxFigure />

export default function Lse() {
  return (
    <>
      <Question>Softmax is one line of maths. Why does the textbook formula return NaN on perfectly reasonable logits, and how does every deep learning library avoid it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          The <Term t="softmax">softmax</Term> turns scores (<Term t="logit">logits</Term>) into probabilities by exponentiating and dividing by the total. The exponential grows absurdly fast:{' '}
          <M>{'e^{710}'}</M> is already beyond the largest float64, and <M>{'e^{89}'}</M> beyond the largest float32. Then the formula computes <M>{'\\infty/\\infty'}</M>, which is NaN.
        </p>
        <p>
          The fix rests on one observation: softmax only cares about the <em>differences</em> between logits. Slide all of them down by the same amount and the probabilities do not change. So slide
          them until the largest is exactly 0. Now the biggest exponential is <M>{'e^0 = 1'}</M> and nothing can overflow.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Choose the Large preset in Figure 1: logits <M>{'(1000, 999, 998, -1000)'}</M>. What does the naive formula return for <M>{'p_1'}</M>?
          </>
        }
        answer={2}
        options={['About 0.67, correct', 'Infinity', 'NaN']}
        reveal="e^1000 overflows to ∞, so the sum is ∞ and p₁ = ∞/∞, which is NaN. Then switch to float32 and find the smallest logit that breaks it."
      />
      <SoftmaxFigure no="1" />

      <Section id="shift" no="§2" title="Why subtracting the max is allowed">
        <p>
          Write the logits as <M>{'\\ca{\\mathbf z} = (z_1, \\dots, z_n)'}</M> and the softmax as <M>{'p_i = e^{z_i} / \\sum_j e^{z_j}'}</M>. Subtract any constant <M>{'\\ce{c}'}</M> from every logit:
        </p>
        <Steps
          rows={[
            ['\\frac{e^{z_i - \\ce{c}}}{\\sum_j e^{z_j - \\ce{c}}}', 'The softmax of the shifted logits.'],
            ['= \\frac{e^{z_i}\\,e^{-\\ce{c}}}{\\sum_j e^{z_j}\\,e^{-\\ce{c}}}', 'Exponent rule: e^(a − b) = e^a · e^(−b).'],
            ['= \\frac{e^{-\\ce{c}}\\,e^{z_i}}{e^{-\\ce{c}}\\sum_j e^{z_j}} = \\frac{e^{z_i}}{\\sum_j e^{z_j}} = p_i', 'e^(−c) is the same in every term, so it factors out of the sum and cancels.'],
          ]}
        />
        <p>
          Mathematically every <M>{'\\ce{c}'}</M> gives the same answer. Numerically they differ a lot. The safe choice is <M>{'\\ce{c} = m = \\max_j z_j'}</M>: then every exponent <M>{'z_j - m \\le 0'}</M>, so no
          term exceeds 1, and the term for the largest logit is exactly <M>{'e^0 = 1'}</M>, so the sum is at least 1 and never 0. Figure 2 lets you drag <M>{'\\ce{c}'}</M> and watch both failure zones.
        </p>
        <ShiftFigure no="2" />
        <p>
          The same idea computes the <Term t="lse">log-sum-exp</Term>, <M>{'\\operatorname{LSE}(\\mathbf z) = \\log\\sum_j e^{z_j}'}</M>, which appears in every softmax-based loss:
        </p>
        <Steps
          rows={[
            ['\\log \\sum_j e^{z_j} = \\log \\Big(e^{m}\\sum_j e^{z_j - m}\\Big)', 'Factor e^m out of every term, as above.'],
            ['= \\log e^{m} + \\log \\sum_j e^{z_j - m}', 'The log of a product is the sum of the logs.'],
            ['= \\ce{m} + \\log \\sum_j e^{z_j - \\ce{m}}', 'log(e^m) = m. The remaining sum lies between 1 and n, so its log is between 0 and log n.'],
          ]}
        />
        <p>
          In words: the log-sum-exp is the largest logit plus a small correction, <M>{'m \\le \\operatorname{LSE} \\le m + \\log n'}</M>. That is also why it is called a “soft maximum”.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Logits <M>{'(1000, 999, 998, -1000)'}</M>, the Large preset of Figure 1.
          </p>
          <ol>
            <li>
              <M>{'m = 1000'}</M>; shifted logits <M>{'(0, -1, -2, -2000)'}</M>.
            </li>
            <li>
              Exponentials: <M>{'(1,\\; 0.368,\\; 0.135,\\; 0)'}</M>. The last underflows to 0, which is harmless: its true value <M>{'e^{-2000}'}</M> is negligible.
            </li>
            <li>
              Sum: <M>{'1.503'}</M>. Probabilities: <M>{'(0.665,\\; 0.245,\\; 0.090,\\; 0)'}</M>.
            </li>
            <li>
              <M>{'\\operatorname{LSE} = 1000 + \\log 1.503 = 1000.408'}</M>.
            </li>
            <li>
              If the true class is 2, the cross-entropy is <M>{'1000.408 - 999 = 1.408'}</M>. If it is 4, it is <M>{'1000.408 + 1000 = 2000.408'}</M>, while the naive route gives <M>{'-\\log 0 = \\infty'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Pick True class 2, then 4, and compare the two cross-entropy rows in Figure 1.</p>
        </Worked>
      </Section>

      <Section id="ce" no="§4" title="Log-softmax and cross-entropy from logits">
        <p>
          Classification losses need <M>{'\\log p_y'}</M>, the log-probability of the true class <M>y</M>. Computing <M>{'p_y'}</M> first and then taking its log fails whenever <M>{'p_y'}</M> underflows
          to 0. Take the log symbolically instead:
        </p>
        <Steps
          rows={[
            ['\\log p_i = \\log \\frac{e^{z_i}}{\\sum_j e^{z_j}}', 'Definition of the softmax, inside a log.'],
            ['= z_i - \\log\\sum_j e^{z_j} = z_i - \\operatorname{LSE}(\\mathbf z)', 'Log of a ratio is a difference, and log(e^z) = z. This is log-softmax.'],
            ['L = -\\log p_y = \\operatorname{LSE}(\\mathbf z) - z_y', 'The cross-entropy loss for true class y, straight from the logits.'],
          ]}
        />
        <p>
          With LSE computed stably, the loss is a subtraction of two well-behaved numbers. It is never <M>\infty</M> or NaN, and it stays accurate even when the model is confidently wrong, which is
          exactly when the gradient matters most.
        </p>
        <MB>{'\\log p_i = z_i - m - \\log\\sum_j e^{z_j - m}, \\qquad L = m + \\log\\sum_j e^{z_j - m} - z_y'}</MB>
        <Deeper title="The gradient is just as tidy">
          <Steps
            rows={[
              ['\\frac{\\partial\\,\\operatorname{LSE}}{\\partial z_i} = \\frac{e^{z_i}}{\\sum_j e^{z_j}} = p_i', 'Chain rule: derivative of log s is (1/s)·ds, and only the i-th term of s depends on zᵢ.'],
              ['\\frac{\\partial L}{\\partial z_i} = p_i - [\\,i = y\\,]', 'Differentiate LSE − z_y. The bracket is 1 when i = y and 0 otherwise.'],
            ]}
          />
          <p>The gradient is “predicted probabilities minus the one-hot target”, bounded between −1 and 1, and computed from the stable softmax.</p>
        </Deeper>
        <Deeper title="The binary case: softplus">
          <p>
            With one logit, the loss involves <M>{'\\log(1 + e^{z})'}</M>, which overflows for large <M>z</M>. The same trick, pulling out the larger of 0 and <M>z</M>, gives{' '}
            <M>{'\\log(1+e^{z}) = \\max(z, 0) + \\log(1 + e^{-|z|})'}</M>. This is how binary cross-entropy “with logits” is implemented.
          </p>
        </Deeper>
      </Section>

      <Section id="products" no="§5" title="Products of probabilities">
        <p>
          The same problem hits from the other side. The probability of a whole sentence, or of a whole dataset, is a product of many numbers below 1. It shrinks geometrically and underflows to exactly 0.
          Logs turn the product into a sum, <M>{'\\log \\prod_t p_t = \\sum_t \\log p_t'}</M>, which just grows steadily negative.
        </p>
        <ProductFigure no="3" />
        <p>
          This is why models report log-likelihoods, and why training minimizes the average negative log-probability per token rather than the probability itself. Perplexity, the exponential of that
          average, turns it back into an interpretable number: about 2.5 for the full sentence here, “as unsure as choosing among 2.5 equally likely tokens”.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Loss functions take logits.</strong> PyTorch’s <code>CrossEntropyLoss</code> and <code>BCEWithLogitsLoss</code> expect raw logits precisely so they can use log-sum-exp and softplus
            internally. Feeding them probabilities throws that protection away.
          </p>
          <p>
            <strong>Attention.</strong> Every attention head runs a softmax over scores, often in float16 or bfloat16. Kernels like FlashAttention keep a running maximum and rescale as they go, an online
            version of exactly this trick.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Anything in log space.</strong> The E step of a Gaussian mixture, the forward algorithm of hidden Markov models, and beam search in language models all add log-probabilities and use
            log-sum-exp wherever the maths says “sum the probabilities”.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Computing log(softmax(z)) in two steps.</strong> If a probability underflows to 0, its log is <M>{'-\\infty'}</M>. Use a fused log-softmax, which computes <M>{'z_i - \\operatorname{LSE}'}</M>.
            </>,
            <>
              <strong>Applying softmax before a loss that expects logits.</strong> The loss applies its own softmax, so the model is trained on a softmax of probabilities: no crash, just a quietly wrong
              model.
            </>,
            <>
              <strong>Subtracting the mean or the minimum.</strong> Only the max guarantees every exponent is at most 0. After subtracting the minimum, all exponents are at least 0 and can still overflow.
            </>,
            <>
              <strong>Patching with a tiny epsilon.</strong> Writing <M>{'\\log(p + 10^{-12})'}</M> hides the NaN but caps the loss and distorts the gradient for confident mistakes. Fix the computation
              instead.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="lse"
          prompt={
            <>
              Compute <M>{'\\operatorname{LSE}(3, 1) = \\log(e^3 + e^1)'}</M> with the stable formula. Give three decimals.
            </>
          }
          answer={3.1269}
          tol={0.0005}
          hint="m = 3. Then add log(e⁰ + e⁻²) = log(1 + 0.135)."
          solution={<M>{'3 + \\log(1 + e^{-2}) = 3 + \\log 1.1353 = 3.127'}</M>}
        />
        <NumQ
          id="ce"
          prompt={
            <>
              Logits <M>{'(2, 0)'}</M> and the true class is the first. What is the cross-entropy <M>{'\\operatorname{LSE}(\\mathbf z) - z_y'}</M>? Give three decimals.
            </>
          }
          answer={0.1269}
          tol={0.002}
          hint="LSE(2, 0) = 2 + log(1 + e⁻²). Subtract z_y = 2."
          solution={<M>{'2 + \\log(1 + e^{-2}) - 2 = \\log 1.1353 \\approx 0.127'}</M>}
        />
        <MCQ
          id="max"
          prompt="Why subtract the maximum logit, rather than the minimum?"
          choices={[
            { t: 'Subtracting the minimum would change the probabilities', why: 'Any constant shift leaves the softmax unchanged. The choice is purely about numerics.' },
            { t: 'After subtracting the max, every exponent is ≤ 0 and the largest term is exactly 1', ok: true, why: 'So no term can overflow, and the sum is at least 1, so it cannot underflow to 0 or produce 0/0.' },
            { t: 'The maximum is faster to compute', why: 'Both take one pass over the logits. Speed is not the reason.' },
          ]}
        />
        <MCQ
          id="logits"
          prompt="Your classifier ends in softmax, and you compute the loss as −log(p_y). Training occasionally produces inf. What is the right fix?"
          choices={[
            { t: 'Clip p_y to at least 1e-12 before the log', why: 'That avoids the inf, but caps the loss and kills the gradient signal for confidently wrong predictions.' },
            { t: 'Remove the softmax and compute LSE(z) − z_y from the logits', ok: true, why: 'This is the cross-entropy from logits: finite for any logits the format can hold, and accurate up to ordinary rounding.' },
            { t: 'Switch to float16 to save memory', why: 'float16 overflows at e^11.1 already, so this makes things worse.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The pattern generalizes: rewrite the formula so large and small numbers never meet, then let the computer do the rest. The next numerical lessons apply it to conditioning and to checking gradients.
      </Callout>
    </>
  )
}
