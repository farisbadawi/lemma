import { useRef, type PointerEvent as RPE } from 'react'
import { crossEntropy, entropy, kl } from '../math/ml'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

const h2 = (p: number) => entropy([p, 1 - p])
const clean = (x: number) => (Math.abs(x) < 1e-9 ? 0 : x) // KL is ≥ 0; hide float noise like −1e−17
const resetBtn = (onClick: () => void) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)

export function CoinFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('entropy-coin', { p: 0.3 })
  const p = st.p
  const sH = -Math.log2(p)
  const sT = -Math.log2(1 - p)
  const H = h2(p)
  const setP = (v: number) => set({ p: +Math.min(0.99, Math.max(0.01, v)).toFixed(3) })
  const left = p > 0.7
  return (
    <Figure
      no={no}
      title="Entropy of a coin: the average surprise"
      actions={resetBtn(reset)}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`H = \\cb{${fmt(p)}}\\cdot\\cc{${fmt(sH)}} + \\cb{${fmt(1 - p)}}\\cdot\\cc{${fmt(sT)}} = \\cd{${fmt(H, 3)}}`, true) }} />
          <Slider label="p\ \text{(chance of heads)}" value={p} min={0.01} max={0.99} color="var(--cb)" onChange={setP} />
          <Readout
            rows={[
              [<Key c="cc">{'-\\log_2 p\\ \\text{(heads)}'}</Key>, `${fmt(sH, 3)} bits`],
              [<Key c="cc">{'-\\log_2 (1-p)\\ \\text{(tails)}'}</Key>, `${fmt(sT, 3)} bits`],
              [<Key c="cd" name="Entropy">{'H(p)'}</Key>, `${fmt(H, 3)} bits`],
            ]}
          />
          <div className="hint">The green point is a probability-weighted average of the two gold points, so it always sits between them. It peaks at p = 0.5, where the flip is least predictable.</div>
        </>
      }
    >
      <Plot dom={[0, 1, 0, 3.5]} maxH={400} label="Surprise of heads and tails, and their average, the binary entropy" xlabel="chance of heads p" ylabel="bits">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => -Math.log2(x))} fill="none" stroke="var(--cc)" strokeWidth={1.6} />
            <path d={fnPath(s, (x) => -Math.log2(1 - x))} fill="none" stroke="var(--cc)" strokeWidth={1.6} strokeDasharray="5 4" />
            <path d={fnPath(s, h2)} fill="none" stroke="var(--cd)" strokeWidth={2.6} />
            <line x1={s.x(p)} x2={s.x(p)} y1={s.y(0)} y2={s.y(Math.max(sH, sT))} stroke="var(--ink-3)" strokeDasharray="3 4" />
            {[sH, sT].map((y, i) => (
              <g key={i}>
                <circle cx={s.x(p)} cy={s.y(y)} r={4.5} fill="var(--cc)" />
                <text x={s.x(p) + (left ? -10 : 10)} y={s.y(y) + 4} textAnchor={left ? 'end' : 'start'} style={{ font: '12px var(--sans)', fill: 'var(--cc)' }}>
                  {i ? 'tails' : 'heads'}
                </text>
              </g>
            ))}
            <Handle s={s} x={p} y={H} color="var(--cd)" label="Coin bias p on the entropy curve" onMove={(x) => setP(x)} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

const OUT = ['sun', 'cloud', 'rain', 'snow']
const BASE = [0.4, 0.3, 0.2, 0.1]
const PRESETS: Record<string, { p: number[]; q: number[] }> = {
  Identical: { p: BASE, q: BASE },
  'q too confident': { p: BASE, q: [0.85, 0.1, 0.04, 0.01] },
  'q too uncertain': { p: BASE, q: [0.25, 0.25, 0.25, 0.25] },
  'q misses snow': { p: BASE, q: [0.45, 0.35, 0.2, 0] },
}

/** Set entry i to v, then rescale the other entries so the distribution still sums to 1. */
function setProb(a: number[], i: number, v: number) {
  const x = Math.min(1, Math.max(0, v))
  const y = x < 0.005 ? 0 : x
  const rest = a.reduce((s, t, j) => (j === i ? s : s + t), 0)
  return a.map((t, j) => (j === i ? y : rest > 1e-12 ? (t / rest) * (1 - y) : (1 - y) / (a.length - 1)))
}

// Bar-chart geometry in viewBox units.
const W = 460
const L = 34
const R = 6
const T = 22
const HC = 180
const SB = T + HC + 40 // baseline of the stacked-bar caption
const VH = SB + 50

function Bar({ x, w, v, color, label, onSet }: { x: number; w: number; v: number; color: string; label: string; onSet: (v: number) => void }) {
  const drag = useRef(false)
  const toV = (e: RPE<SVGGElement>) => {
    const r = e.currentTarget.ownerSVGElement!.getBoundingClientRect()
    return 1 - (((e.clientY - r.top) / r.height) * VH - T) / HC
  }
  const top = T + HC * (1 - v)
  return (
    <g
      className="handle"
      tabIndex={0}
      role="slider"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={1}
      aria-valuenow={+v.toFixed(3)}
      style={{ cursor: 'ns-resize', touchAction: 'none' }}
      onPointerDown={(e) => {
        drag.current = true
        e.currentTarget.setPointerCapture(e.pointerId)
        onSet(toV(e))
      }}
      onPointerMove={(e) => drag.current && onSet(toV(e))}
      onPointerUp={() => (drag.current = false)}
      onKeyDown={(e) => {
        const d = ({ ArrowUp: 0.01, ArrowRight: 0.01, ArrowDown: -0.01, ArrowLeft: -0.01 } as Record<string, number>)[e.key]
        if (d) {
          e.preventDefault()
          onSet(v + d * (e.shiftKey ? 10 : 1))
        }
      }}
    >
      <rect x={x - 3} y={T - 8} width={w + 6} height={HC + 8} fill="transparent" />
      <rect className="core" x={x} y={top} width={w} height={HC * v} fill={color} rx={3} />
      <line x1={x + 6} x2={x + w - 6} y1={top} y2={top} stroke={color} strokeWidth={4} strokeLinecap="round" />
      <text x={x + w / 2} y={top - 7} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ink)' }}>
        {v.toFixed(2)}
      </text>
    </g>
  )
}

export function KLFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('entropy-kl', { p: BASE, q: [0.25, 0.4, 0.25, 0.1], unit: 'bits' as 'bits' | 'nats' })
  const b = st.unit === 'nats' ? Math.E : 2
  const Hp = entropy(st.p, b)
  const Hpq = crossEntropy(st.p, st.q, b)
  const K = clean(kl(st.p, st.q, b))
  const K2 = clean(kl(st.q, st.p, b))
  const val = (x: number) => `${fmtPlain(x, 3)} ${st.unit}`
  const full = st.unit === 'nats' ? 4 * Math.LN2 : 4 // the stacked bar always spans 4 bits
  const sw = W - L - R
  const px = (u: number) => Math.min(1, u / full) * sw
  const gw = sw / OUT.length
  const bw = (gw - 30) / 2
  return (
    <Figure
      no={no}
      title="Cross-entropy and KL divergence between two distributions"
      actions={resetBtn(reset)}
      side={
        <>
          <div className="hint">
            <Key c="cb">p</Key> true distribution &nbsp; <Key c="ca">q</Key> model
          </div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`H(\\cb p,\\ca q) = \\cd{${fmt(Hp, 3)}} + \\ce{${fmt(K, 3)}} = ${fmt(Hpq, 3)}`, true) }} />
          <Readout
            rows={[
              [<Key c="cd" name="Entropy">{'H(p)'}</Key>, val(Hp)],
              [<>Cross-entropy <M>{'H(p,q)'}</M></>, val(Hpq)],
              [<Key c="ce" name="KL divergence">{'D_{KL}(p\\|q)'}</Key>, val(K)],
              [<>KL divergence, reversed <M>{'D_{KL}(q\\|p)'}</M></>, val(K2)],
            ]}
          />
          <Seg value={st.unit} label="Units" options={[{ v: 'bits', l: 'bits (log₂)' }, { v: 'nats', l: 'nats (ln)' }]} onChange={(unit) => set((s) => ({ ...s, unit }))} />
          <div className="hint">Drag a bar, or focus it and press the arrow keys. The other bars of that distribution rescale so it still sums to 1.</div>
        </>
      }
      foot={<Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRESETS[k] }))} />}
    >
      <svg viewBox={`0 0 ${W} ${VH}`} width="100%" role="img" aria-label="Bar chart of distributions p and q, with a stacked bar showing cross-entropy as entropy plus KL" style={{ display: 'block', maxWidth: 600, margin: '0 auto' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={T + HC * (1 - t)} y2={T + HC * (1 - t)} stroke="var(--grid)" />
            <text x={L - 6} y={T + 4 + HC * (1 - t)} textAnchor="end" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {t}
            </text>
          </g>
        ))}
        {OUT.map((o, i) => {
          const gx = L + i * gw + 12
          return (
            <g key={o}>
              <Bar x={gx} w={bw} v={st.p[i]} color="var(--cb)" label={`p(${o})`} onSet={(v) => set((s) => ({ ...s, p: setProb(s.p, i, v) }))} />
              <Bar x={gx + bw + 6} w={bw} v={st.q[i]} color="var(--ca)" label={`q(${o})`} onSet={(v) => set((s) => ({ ...s, q: setProb(s.q, i, v) }))} />
              <text x={gx + bw + 3} y={T + HC + 17} textAnchor="middle" style={{ font: '12.5px var(--sans)', fill: 'var(--ink-2)' }}>
                {o}
              </text>
            </g>
          )
        })}
        <text x={L} y={SB} style={{ font: '12.5px var(--sans)', fill: 'var(--ink-2)' }}>
          H(p,q) = <tspan fill="var(--cd)">H(p)</tspan> + <tspan fill="var(--ce)">KL(p‖q)</tspan>
        </text>
        {Hpq > full && (
          <text x={W - R} y={SB} textAnchor="end" style={{ font: '12px var(--sans)', fill: 'var(--ce)' }}>
            {isFinite(Hpq) ? 'off scale →' : 'infinite →'}
          </text>
        )}
        <rect x={L} y={SB + 8} width={sw} height={16} rx={3} fill="none" stroke="var(--rule)" />
        <rect x={L} y={SB + 8} width={px(Hp)} height={16} fill="var(--cd)" />
        <rect x={L + px(Hp)} y={SB + 8} width={Math.max(0, px(Hpq) - px(Hp))} height={16} fill="var(--ce)" />
        {Array.from({ length: Math.floor(full) + 1 }, (_, k) => (
          <g key={k}>
            <line x1={L + px(k)} x2={L + px(k)} y1={SB + 24} y2={SB + 29} stroke="var(--ink-3)" />
            <text x={L + px(k)} y={SB + 41} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {k}
            </text>
          </g>
        ))}
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <CoinFigure />
    <KLFigure />
  </>
)

export default function Entropy() {
  return (
    <>
      <Question>A weather model said 90% chance of sun, and it rained. How surprised should the model be, and how do we turn that surprise into one number a computer can minimize?</Question>

      <Section id="surprise" no="§1" title="Intuition: surprise is a number">
        <p>
          If something certain happens, you learn nothing. If something rare happens, you learn a lot. The <Term t="surprisal">information content</Term> (or surprisal) of an outcome with
          probability <M>p</M> measures this:
        </p>
        <MB>{'\\cc{s(p)} = -\\log_2 p'}</MB>
        <p>
          A fair coin flip carries <M>{'-\\log_2 \\tfrac12 = 1'}</M> bit. An outcome with probability <M>{'\\tfrac18'}</M> carries 3 bits, the same as three fair flips in a row. The rain in the
          question had probability 0.1 under the model, so it carried <M>{'-\\log_2 0.1 \\approx 3.32'}</M> bits.
        </p>
        <h3>Why a logarithm?</h3>
        <p>
          We want three things from a surprise function <M>s</M>: a certain event (<M>p = 1</M>) gives 0; rarer events give more; and for two independent events, whose probabilities multiply,
          the surprises add. The third rule forces the log.
        </p>
        <Steps
          rows={[
            ['s(p_1 p_2) = s(p_1) + s(p_2)', 'Independent events: P(both) = p₁p₂, and we want their surprises to add.'],
            ['g(t) := s(e^{-t}) \\;\\Rightarrow\\; g(t + u) = g(t) + g(u)', 'Write each probability as p = e^{−t} with t ≥ 0. Multiplying probabilities adds exponents.'],
            ['g(nt) = n\\,g(t), \\quad g(t/m) = g(t)/m', 'Add t to itself n times for the first. Apply the first to t = m · (t/m) for the second. So g(r) = r · g(1) for every positive fraction r.'],
            ['g(t) = c\\,t \\text{ for all } t \\ge 0', 'Every real t sits between fractions as close as we like, and g only grows (rarer means more surprising), so g(t) is squeezed onto the line c t, where c = g(1).'],
            ['s(p) = -c\\ln p = -\\log_2 p \\quad (c = 1/\\ln 2)', 'Undo the substitution: t = −ln p. Choosing the unit so a fair coin gives exactly 1 (one bit) fixes c.'],
          ]}
        />
      </Section>

      <Section id="entropy" no="§2" title="Entropy: average surprise">
        <p>
          Before the outcome is known, ask how surprised you expect to be. Weight each outcome's surprise by its probability and add. That is the <Term t="entropy">entropy</Term>:
        </p>
        <MB>{'H(\\cb p) = \\sum_{i=1}^{K} \\cb{p_i}\\,\\cc{\\big(-\\log_2 \\cb{p_i}\\big)} = -\\sum_{i=1}^{K} \\cb{p_i}\\log_2 \\cb{p_i}'}</MB>
        <p>
          Here <M>K</M> is the number of possible outcomes and <M>{'p_i'}</M> is the probability of outcome <M>i</M>; the <M>{'p_i'}</M> are non-negative and sum to 1. In expectation
          notation, <M>{'H(p) = \\E[-\\log_2 p(X)]'}</M>, where <M>X</M> is the random outcome. With base 2 the unit is the bit; with the natural log <M>{'\\ln'}</M> it is the nat. Since{' '}
          <M>{'\\ln x = \\ln 2 \\cdot \\log_2 x'}</M>, one bit equals <M>{'\\ln 2 \\approx 0.693'}</M> nats.
        </p>
        <p>
          What if some <M>{'p_i = 0'}</M>? Then <M>{'\\log 0 = -\\infty'}</M>, but the product <M>{'p\\log p'}</M> still has a limit. Substitute <M>{'p = 2^{-t}'}</M>, so{' '}
          <M>{'p\\log_2 p = -t\\,2^{-t}'}</M>. As <M>{'p \\to 0'}</M>, <M>{'t \\to \\infty'}</M>, and <M>{'2^{-t}'}</M> shrinks far faster than <M>t</M> grows, so the product goes to 0. Hence the
          convention <M>{'0 \\log 0 = 0'}</M>: an impossible outcome adds nothing to the average surprise, because it never happens.
        </p>
        <p>
          For a coin with <M>{'P(\\text{heads}) = p'}</M>, the entropy is <M>{'H(p) = -p\\log_2 p - (1-p)\\log_2(1-p)'}</M>. Drag the green point along the curve.
        </p>
        <CoinFigure no="1" />
        <p>
          The peak is at <M>{'p = \\tfrac12'}</M>, where <M>H = 1</M> bit. In general, with <M>K</M> outcomes, <M>{'H(p) \\le \\log_2 K'}</M>, with equality exactly when <M>p</M> is uniform: the
          most uncertain distribution spreads its mass evenly. §4 proves this in one line.
        </p>
      </Section>

      <Section id="cross" no="§3" title="Cross-entropy and KL divergence">
        <p>
          Entropy has a concrete meaning: no code that can be decoded exactly uses fewer bits per outcome, on average, over a long stream of outcomes, and coding long runs together gets as close to it as you like. The ideal code gives outcome <M>i</M> a codeword of{' '}
          <M>{'-\\log_2 p_i'}</M> bits, so frequent outcomes get short codewords. For <M>{'p = (\\tfrac12, \\tfrac14, \\tfrac14)'}</M> the codewords <code>0</code>, <code>10</code>,{' '}
          <code>11</code> do exactly this, and their average length is 1.5 bits, which is <M>{'H(p)'}</M>.
        </p>
        <p>
          Now build the code from a model <M>{'\\ca q'}</M> while outcomes keep coming from the true <M>{'\\cb p'}</M>. Outcome <M>i</M> still occurs with probability <M>{'\\cb{p_i}'}</M>, but its
          codeword now has length <M>{'-\\log_2 \\ca{q_i}'}</M>. The average length is the <Term t="ce">cross-entropy</Term>, and the extra cost of the wrong code is the{' '}
          <Term t="kl">KL divergence</Term> (Kullback-Leibler):
        </p>
        <MB>{'H(\\cb p,\\ca q) = -\\sum_{i} \\cb{p_i}\\log_2 \\ca{q_i}, \\qquad \\ce{D_{KL}(\\cb p\\|\\ca q)} = H(\\cb p,\\ca q) - \\cd{H(\\cb p)}'}</MB>
        <Steps
          rows={[
            ['\\ce{D_{KL}(p\\|q)} = -\\sum_i p_i\\log_2 q_i + \\sum_i p_i \\log_2 p_i', 'Substitute the definitions of H(p, q) and H(p). Subtracting H(p) flips its minus sign.'],
            ['= \\sum_i p_i\\big(\\log_2 p_i - \\log_2 q_i\\big)', 'Both sums run over the same outcomes with the same weights pᵢ, so combine them term by term.'],
            ['= \\sum_i p_i \\log_2 \\frac{p_i}{q_i}', 'log a − log b = log(a/b). KL is the p-weighted average of the log-ratio between the two distributions.'],
          ]}
        />
        <Predict
          prompt={
            <>
              Pick the preset where <span className="c-a">q</span> gives snow probability 0, although <span className="c-b">p</span> says it snows 10% of the time. What happens to the two KL
              readouts?
            </>
          }
          answer={1}
          why="Believing something is impossible when it does happen costs endless surprise. The first number, D(p‖q), averages with the true chances p, so it runs into that 10% case. The second, D(q‖p), averages with q, which never expects snow, so it never sees the problem."
          options={['Both become infinite', 'Only D(p‖q) is infinite', 'Only D(q‖p) is infinite']}
          reveal="D(p‖q) weights each log-ratio by p, so snow contributes 0.1 · log(0.1/0) = ∞. D(q‖p) weights by q, which is 0 on snow, so that term is 0 · log 0 = 0 by the convention of §2."
        />
        <KLFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>
            Take <M>{'\\cb p = (0.5, 0.25, 0.25)'}</M> and <M>{'\\ca q = (0.25, 0.5, 0.25)'}</M>. Entropy:{' '}
            <M>{'\\cd{H(p)} = 0.5\\cdot 1 + 0.25\\cdot 2 + 0.25\\cdot 2 = 1.5'}</M> bits, since <M>{'-\\log_2 0.5 = 1'}</M> and <M>{'-\\log_2 0.25 = 2'}</M>. Cross-entropy uses the code lengths of{' '}
            <M>q</M>: <M>{'H(p,q) = 0.5\\cdot 2 + 0.25\\cdot 1 + 0.25\\cdot 2 = 1.75'}</M> bits. So <M>{'\\ce{D_{KL}(p\\|q)} = 0.25'}</M> bits. Directly:{' '}
            <M>{'0.5\\log_2 2 + 0.25\\log_2 \\tfrac12 + 0.25\\log_2 1 = 0.5 - 0.25 + 0 = 0.25'}</M>. Here <M>{'D_{KL}(q\\|p)'}</M> is also 0.25, but only because <M>q</M> is <M>p</M> with two
            entries swapped; the presets above show that the two directions usually differ.
          </p>
        </Worked>
      </Section>

      <Section id="kl" no="§4" title="Why KL is never negative">
        <p>
          Coding with the wrong distribution should never beat coding with the right one. The proof needs one fact: <M>{'\\ln x \\le x - 1'}</M> for every <M>{'x > 0'}</M>. To see it, let{' '}
          <M>{'h(x) = x - 1 - \\ln x'}</M>. Then <M>{'h(1) = 0'}</M>, and <M>{"h'(x) = 1 - 1/x"}</M> is negative for <M>{'x < 1'}</M> and positive for <M>{'x > 1'}</M>, so <M>h</M> falls to 0 at{' '}
          <M>{'x = 1'}</M> and rises after: <M>{'h \\ge 0'}</M> everywhere. Work in nats; KL in bits is the same sum times the positive constant <M>{'1/\\ln 2'}</M>, so the sign agrees. Sums run over
          outcomes with <M>{'p_i > 0'}</M>, since the others contribute 0.
        </p>
        <Steps
          rows={[
            ['-D_{KL}(p\\|q) = \\sum_i p_i \\ln\\frac{q_i}{p_i}', 'Flipping the fraction inside a log flips its sign.'],
            ['\\le \\sum_i p_i\\Big(\\frac{q_i}{p_i} - 1\\Big)', 'Apply ln x ≤ x − 1 with x = qᵢ/pᵢ. Multiplying by pᵢ ≥ 0 keeps each inequality.'],
            ['= \\sum_{i:\\,p_i>0} q_i - \\sum_i p_i', 'The pᵢ cancel in the first term.'],
            ['\\le 1 - 1 = 0', 'q sums to at most 1 over these outcomes, and p sums to exactly 1. So D_KL(p‖q) ≥ 0.'],
          ]}
        />
        <p>
          Equality needs <M>{'q_i/p_i = 1'}</M> for every outcome, so <M>{'D_{KL}(p\\|q) = 0'}</M> exactly when <M>{'q = p'}</M>. The maximum-entropy claim follows: take <M>q</M> uniform,{' '}
          <M>{'q_i = 1/K'}</M>. Then <M>{'D_{KL}(p\\|q) = \\sum_i p_i \\log_2 (p_i K) = \\log_2 K - H(p) \\ge 0'}</M>, so <M>{'H(p) \\le \\log_2 K'}</M>.
        </p>
        <h3>Not a distance: the two directions differ</h3>
        <p>
          <M>{'D_{KL}(\\cb p\\|\\ca q)'}</M> weights the log-ratio by <M>p</M>. It is large when <M>q</M> puts tiny probability where <M>p</M> has mass: the model is blindsided by things that
          actually happen. <M>{'D_{KL}(\\ca q\\|\\cb p)'}</M> weights by <M>q</M> and instead punishes <M>q</M> for putting mass where <M>p</M> has little. In Figure 2 the too-confident{' '}
          <M>q</M> gives 0.84 bits one way and 0.64 the other; the too-uncertain <M>q</M> flips the order, 0.15 against 0.18.
        </p>
      </Section>

      <Section id="training" no="§5" title="Why classifiers minimize cross-entropy">
        <p>
          In training, <M>{'\\cb p'}</M> is the data (fixed) and <M>{'\\ca{q_\\theta}'}</M> is the model, where <M>\theta</M> stands for all the weights. Minimizing cross-entropy, minimizing KL
          and maximizing likelihood are the same goal:
        </p>
        <Steps
          rows={[
            ['H(\\cb p,\\ca{q_\\theta}) = \\cd{H(\\cb p)} + \\ce{D_{KL}(\\cb p\\|\\ca{q_\\theta})}', 'Rearrange the definition of KL from §3.'],
            ['\\arg\\min_\\theta H(\\cb p,\\ca{q_\\theta}) = \\arg\\min_\\theta \\ce{D_{KL}(\\cb p\\|\\ca{q_\\theta})}', 'H(p) contains no θ. It shifts the loss without moving its minimum.'],
            ['\\cb p = \\text{one-hot on class } y: \\quad H(\\cb p,\\ca q) = -\\sum_k \\cb{p_k}\\log \\ca{q_k} = -\\log \\ca{q_y}', 'Every term has p_k = 0 except k = y, where p_y = 1. This is the classification loss from the logistic regression lesson.'],
            ['\\frac1n\\sum_{i=1}^{n} -\\log \\ca{q_\\theta}(y_i\\mid\\vx_i) = -\\frac1n\\log\\prod_{i=1}^{n} \\ca{q_\\theta}(y_i\\mid\\vx_i)', 'Average over n examples (xᵢ, yᵢ). A sum of logs is the log of a product, and that product is the likelihood of the labels. Lower loss means higher likelihood.'],
          ]}
        />
        <p>
          With two classes and <M>{'\\ln'}</M>, <M>{'-\\log q_y'}</M> is exactly binary cross-entropy. With one-hot labels <M>{'H(p) = 0'}</M>, so the loss is pure KL.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <Deeper title="Mutual information is a KL divergence">
          <p>
            How much does knowing <M>Y</M> tell you about <M>X</M>? Compare the true joint distribution with the one you would get if they were independent:{' '}
            <M>{'I(X;Y) = D_{KL}\\big(p(x,y)\\,\\|\\,p(x)p(y)\\big)'}</M>. It is the extra code length paid for wrongly assuming independence, so §4 gives <M>{'I \\ge 0'}</M>, with 0 exactly for
            independent variables. Example: <M>{'X = Y'}</M> = one fair coin. The joint puts <M>{'\\tfrac12'}</M> on (0,0) and (1,1), the product puts <M>{'\\tfrac14'}</M> on all four pairs, so{' '}
            <M>{'I = 2\\cdot\\tfrac12\\log_2\\frac{1/2}{1/4} = 1'}</M> bit: seeing <M>Y</M> reveals the whole coin.
          </p>
        </Deeper>
        <InML>
          <p>
            <strong>Classification and language models</strong> minimize <M>{'-\\log q_y'}</M> in nats. A loss of 2.0 nats per token means the model is as unsure as a uniform choice among{' '}
            <M>{'e^2 \\approx 7.4'}</M> tokens; that number is the perplexity.
          </p>
          <p>
            <strong>Label smoothing</strong> trains on <M>{'p = (1-\\varepsilon)\\,\\text{one-hot} + \\varepsilon/K'}</M>. Now <M>{'H(p) > 0'}</M> and the best <M>q</M> is <M>p</M> itself, so
            the model stops being rewarded for pushing the true-class logit toward infinity.
          </p>
          <p>
            <strong>Variational autoencoders</strong> add <M>{'D_{KL}\\big(q(z\\mid x)\\,\\|\\,\\mathcal N(0, I)\\big)'}</M> to the loss, keeping the encoder's distribution over the latent code{' '}
            <M>z</M> close to a standard normal so new <M>z</M> can be sampled later.
          </p>
          <p>
            <strong>Knowledge distillation</strong> trains a small student on the cross-entropy between <M>{'\\text{softmax}(z_{\\text{teacher}}/T)'}</M> and{' '}
            <M>{'\\text{softmax}(z_{\\text{student}}/T)'}</M>. A temperature <M>{'T > 1'}</M> lifts the small probabilities on wrong classes, which encode what the teacher thinks looks alike.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Decision trees</strong> often pick the split with the highest information gain (others use a similar score called Gini): entropy of the labels minus the size-weighted entropy within each branch. That is the mutual information
            between the split and the label.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Mixing bits and nats.</strong> Libraries use <M>{'\\ln'}</M>, so their losses are in nats. Divide by <M>{'\\ln 2'}</M> for bits. A loss of 0.693 is exactly one bit: a fair coin.
            </>,
            <>
              <strong>Treating KL as a distance.</strong> <M>{'D_{KL}(p\\|q) \\ne D_{KL}(q\\|p)'}</M> in general. The first argument supplies the weights, so decide which direction you mean.
            </>,
            <>
              <strong>Letting the model output an exact zero.</strong> If <M>{'q_y = 0'}</M> for a label that occurs, the loss is <M>{'-\\log 0 = \\infty'}</M> and gradients become NaN. Compute
              the loss from logits with a stable log-softmax.
            </>,
            <>
              <strong>Expecting zero loss with soft targets.</strong> With label smoothing or distillation <M>{'H(p) > 0'}</M>, and <M>{'H(p,q) \\ge H(p)'}</M>. A loss sitting at{' '}
              <M>{'H(p)'}</M> is already perfect; only the KL part can shrink.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="die"
          prompt="What is the entropy, in bits, of a fair 8-sided die?"
          answer={3}
          tol={0}
          hint="Every face has probability 1/8, so every outcome has the same surprise."
          solution={<><M>{'H = 8\\cdot\\tfrac18\\cdot(-\\log_2\\tfrac18) = \\log_2 8 = 3'}</M> bits. A uniform distribution over K outcomes always gives <M>{'\\log_2 K'}</M>.</>}
        />
        <NumQ
          id="klcoin"
          prompt={<><M>{'p = (\\tfrac12, \\tfrac12)'}</M> and <M>{'q = (\\tfrac14, \\tfrac34)'}</M>. Compute <M>{'D_{KL}(p\\|q)'}</M> in bits, to 3 decimals.</>}
          answer={0.2075}
          tol={0.003}
          hint="Use D = Σ pᵢ log₂(pᵢ/qᵢ). The two ratios are 2 and 2/3."
          solution={<M>{'\\tfrac12\\log_2 2 + \\tfrac12\\log_2\\tfrac23 = 0.5 - 0.2925 \\approx 0.208\\text{ bits}'}</M>}
        />
        <MCQ
          id="zero"
          prompt="Your model assigns q = 0 to an outcome that has p = 0.1. Which quantity is infinite?"
          choices={[
            { t: 'D(p‖q) only', ok: true, why: 'Its term for that outcome is 0.1 · log(0.1/0) = ∞. D(q‖p) weights the same outcome by q = 0, which gives 0 by the 0 log 0 convention.' },
            { t: 'Both D(p‖q) and D(q‖p)', why: 'D(q‖p) has the term 0 · log(0/0.1). The 0 log 0 = 0 convention makes it vanish.' },
            { t: 'Neither, because the outcome is rare', why: 'Rarity does not help: any positive p against q = 0 puts log(p/0) = ∞ into D(p‖q).' },
          ]}
        />
        <MCQ
          id="floor"
          prompt="With label smoothing, a target is p = (0.9, 0.05, 0.05). What is the lowest cross-entropy H(p, q) any model q can reach?"
          choices={[
            { t: '0 bits, at q = (1, 0, 0)', why: 'That q gives zero probability to outcomes with p = 0.05, so the loss is infinite, not zero.' },
            { t: 'H(p) ≈ 0.569 bits, at q = p', ok: true, why: 'H(p, q) = H(p) + D(p‖q) and D ≥ 0, with equality only at q = p. So the floor is −(0.9 log₂ 0.9 + 2 · 0.05 log₂ 0.05) ≈ 0.569 bits.' },
            { t: '−log₂ 0.9 ≈ 0.152 bits', why: 'That counts only the likely outcome. The two 5% outcomes still occur and add about 0.43 bits of surprise.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">Attention uses softmax to turn similarity scores into weights. The entropy of those weights tells you whether a head focuses on one token or spreads its attention out.</Callout>
    </>
  )
}
