import { useMemo, useState } from 'react'
import { HE, XAVIER, deepRun, layerFactor, makeBase, neuronDraws, variance, type InitAct } from '../math/init'
import { histogram } from '../math/activations'
import { normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Plot, fnPath } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const WIDTH = 64
const BATCH = 32
const MAXD = 30
const LBL = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const TICK = { font: '10px var(--mono)', fill: 'var(--ink-3)' }
const sci = (x: number) => (x === 0 ? '0' : Math.abs(Math.log10(Math.abs(x))) < 3 ? fmt(x, Math.abs(x) < 0.1 ? 3 : 2) : x.toExponential(1))
const pow10 = (e: number) => (e === 0 ? '1' : e === 1 ? '10' : `1e${e}`.replace('-', '−'))

/** Decade range covering the values, at least `span` decades wide. */
function decades(vals: number[], span = 3) {
  const v = vals.filter((x) => x > 0 && isFinite(x))
  let lo = Math.floor(Math.log10(Math.max(1e-14, Math.min(...v, 1))))
  let hi = Math.ceil(Math.log10(Math.min(1e14, Math.max(...v, 1))))
  if (hi - lo < span) {
    const extra = span - (hi - lo)
    lo -= Math.floor(extra / 2)
    hi += Math.ceil(extra / 2)
  }
  return [lo, hi]
}

const PRESETS: Record<string, { act?: InitAct; gain: number }> = {
  'Xavier (g = 1)': { gain: XAVIER },
  'He (g = √2)': { gain: HE },
  'Too small (g = 0.5)': { gain: 0.5 },
  'Too large (g = 2.5)': { gain: 2.5 },
}

/* ---------- Figure 1 (signature): signal and gradient through depth ---------- */

export function DeepFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('init-fig1', { act: 'tanh' as InitAct, depth: 20, gain: 0.5, seed: 1 })
  const base = useMemo(() => makeBase(MAXD, WIDTH, BATCH, st.seed), [st.seed])
  const act: InitAct = st.act === 'relu' ? 'relu' : 'tanh'
  const D = Math.max(2, Math.min(MAXD, Math.round(st.depth)))
  const r = useMemo(() => deepRun(base, D, act, st.gain), [base, D, act, st.gain])
  const [phase, setPhase] = useState<number | null>(null)
  useLoop(() => setPhase((p) => (p === null || p >= 2 * D ? null : p + 1)), phase !== null, 9)
  const fwdOn = (l: number) => phase === null || l < phase
  const backOn = (l: number) => phase === null || (phase > D && l >= 2 * D - phase)

  const PL = 58
  const PR = 14
  const colW = (640 - PL - PR) / D
  const cx = (l: number) => PL + (l + 0.5) * colW
  // Panel A: violins of a_l.
  const A0 = 24
  const A1 = 160
  const ay = (v: number) => A1 - ((v - r.lo) / (r.hi - r.lo)) * (A1 - A0)
  const nb = r.hist[0]?.length ?? 1
  // Panel B: spread on a log scale.
  const B0 = 196
  const B1 = 282
  const [bl, bh] = useGlide(decades(r.rms, 3), 0.5)
  const by = (v: number) => B1 - ((Math.log10(Math.max(v, 1e-14)) - bl) / (bh - bl)) * (B1 - B0)
  // Panel C: backward signal on a log scale.
  const C0 = 318
  const C1 = 404
  const [cl, ch] = useGlide(decades(r.backNorm, 3), 0.5)
  const cy = (v: number) => C1 - ((Math.log10(Math.max(v, 1e-14)) - cl) / (ch - cl)) * (C1 - C0)
  const step = (lo: number, hi: number) => Math.max(1, Math.ceil((hi - lo) / 4))
  const decTicks = (lo: number, hi: number) => {
    const out: number[] = []
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e += step(lo, hi)) out.push(e)
    return out
  }

  const fac = layerFactor(act, st.gain)
  const ratio = r.rms[D - 1] / r.rms[0]
  const back = r.backNorm[0] / r.backNorm[D - 1]
  const verdict =
    ratio < 0.05 || back < 0.01
      ? 'Vanishing: the signal shrinks layer by layer, and so does the gradient on its way back. Early layers barely learn.'
      : ratio > 20 || back > 100
        ? 'Exploding: activations grow layer by layer and gradients grow on the way back. The first update will be enormous.'
        : act === 'tanh' && r.frac[D - 1] > 0.15
          ? 'Saturating: many tanh units sit at ±1, where the slope is almost 0.'
          : 'Stable: both the forward signal and the backward gradient keep roughly the same size through depth.'
  return (
    <Figure
      no={no}
      title={`A ${D}-layer network at initialization`}
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPhase(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={act} label="Activation" options={[{ v: 'tanh', l: 'tanh' }, { v: 'relu', l: 'ReLU' }]} onChange={(a) => set((q) => ({ ...q, act: a }))} />
          <Slider label="\text{depth } L" value={D} min={2} max={MAXD} step={1} digits={0} color="var(--cb)" onChange={(depth) => (setPhase(null), set((q) => ({ ...q, depth })))} />
          <Slider label="\ca{g}\ \text{(gain: } \sigma_w = g/\sqrt{n})" value={st.gain} min={0.3} max={3} log digits={2} color="var(--ca)" onChange={(gain) => set((q) => ({ ...q, gain }))} />
          <div className="live" style={{ display: 'grid', gap: 4 }}>
            <div dangerouslySetInnerHTML={{ __html: tex(`\\sigma_w = \\frac{\\ca{${fmt(st.gain)}}}{\\sqrt{${WIDTH}}} = ${fmt(st.gain / Math.sqrt(WIDTH), 3)}`, true) }} />
            <div dangerouslySetInnerHTML={{ __html: tex(`\\text{per layer: } ${act === 'relu' ? '\\tfrac12' : ''}\\ca{g}^2 = \\cd{${fmt(fac, 3)}}`, true) }} />
            <div dangerouslySetInnerHTML={{ __html: tex(`\\text{over ${D - 1} layers: } ${fmt(fac, 3)}^{${D - 1}} = \\cd{${sci(fac ** (D - 1))}}`, true) }} />
          </div>
          <Readout
            rows={[
              [<Key c="cb">{'\\text{spread, layer } 1'}</Key>, sci(r.rms[0])],
              [<Key c="cb">{`\\text{spread, layer } ${D}`}</Key>, sci(r.rms[D - 1])],
              [<Key c="cc">{'\\text{gradient, layer } 1'}</Key>, sci(r.backNorm[0])],
              [<Key c="cc">{`\\text{gradient, layer } ${D}`}</Key>, sci(r.backNorm[D - 1])],
              [act === 'tanh' ? `Saturated (|a| > 0.99), layer ${D}` : `Inactive (a = 0), layer ${D}`, `${Math.round(r.frac[D - 1] * 100)}%`],
            ]}
          />
          <div className="hint">{verdict}</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={phase !== null} onPlay={(v) => setPhase(v ? 0 : null)} onReset={() => setPhase(null)} counter={phase === null ? 'all layers' : phase <= D ? `forward: layer ${Math.max(1, phase)}` : `backward: layer ${2 * D - phase + 1}`} />
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((v) => ({ v, l: v }))} onChange={(k) => set((q) => ({ ...q, ...PRESETS[k] }))} />
          <button className="btn ghost" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New random network
          </button>
        </>
      }
    >
      <svg viewBox="0 0 640 432" width="100%" role="img" aria-label="Activation distributions, their spread, and the backward gradient for every layer" style={{ display: 'block' }}>
        {/* Panel A */}
        <text x={PL} y={A0 - 10} style={{ ...LBL, fill: 'var(--cb)' }}>
          activations a of each layer{act === 'relu' ? ' (exact zeros not drawn)' : ''}
        </text>
        <rect x={PL} y={A0} width={640 - PL - PR} height={A1 - A0} fill="var(--sheet)" stroke="var(--rule)" />
        {(act === 'tanh' ? [-1, 0, 1] : [0, 2, 4]).map((t) => (
          <g key={t}>
            <line x1={PL} x2={640 - PR} y1={ay(t)} y2={ay(t)} stroke="var(--grid)" />
            <text x={PL - 6} y={ay(t) + 3.5} textAnchor="end" style={TICK}>
              {String(t).replace('-', '−')}
            </text>
          </g>
        ))}
        {r.hist.map((h, l) => {
          const mx = Math.max(1e-9, ...h)
          const half = colW * 0.46
          const pts = h.map((p, k) => [(p / mx) * half, ay(r.lo + ((k + 0.5) / nb) * (r.hi - r.lo))])
          const d = `M${cx(l)} ${ay(r.lo)}` + pts.map(([w, y]) => `L${cx(l) + w} ${y}`).join('') + `L${cx(l)} ${ay(r.hi)}` + [...pts].reverse().map(([w, y]) => `L${cx(l) - w} ${y}`).join('') + 'Z'
          return (
            <g key={l} opacity={fwdOn(l) ? 1 : 0} style={{ transition: 'opacity 220ms' }}>
              <path d={d} fill="color-mix(in oklab, var(--cb) 30%, transparent)" stroke="var(--cb)" strokeWidth={0.8} strokeLinejoin="round" />
              {r.over[l] > 0.01 && (
                <path d={`M${cx(l) - 4} ${A0 + 9}L${cx(l)} ${A0 + 3}L${cx(l) + 4} ${A0 + 9}Z`} fill="var(--neg)" opacity={Math.min(1, 0.3 + r.over[l] * 2)}>
                  <title>{`${Math.round(r.over[l] * 100)}% of layer ${l + 1} is above ${r.hi}`}</title>
                </path>
              )}
            </g>
          )
        })}
        {/* Panel B */}
        <text x={PL} y={B0 - 10} style={{ ...LBL, fill: 'var(--cb)' }}>
          spread of a (root mean square), log scale
        </text>
        <rect x={PL} y={B0} width={640 - PL - PR} height={B1 - B0} fill="var(--sheet)" stroke="var(--rule)" />
        {decTicks(bl, bh).map((e) => (
          <g key={e}>
            <line x1={PL} x2={640 - PR} y1={by(10 ** e)} y2={by(10 ** e)} stroke={e === 0 ? 'var(--ink-4)' : 'var(--grid)'} strokeDasharray={e === 0 ? '3 4' : undefined} />
            <text x={PL - 6} y={by(10 ** e) + 3.5} textAnchor="end" style={TICK}>
              {pow10(e)}
            </text>
          </g>
        ))}
        <path d={r.rms.map((v, l) => `${l ? 'L' : 'M'}${cx(l)} ${by(v)}`).join('')} fill="none" stroke="var(--cb)" strokeWidth={1.6} opacity={phase === null ? 1 : 0.25} />
        {r.rms.map((v, l) => fwdOn(l) && <circle key={l} cx={cx(l)} cy={by(v)} r={2.6} fill="var(--cb)" />)}
        {/* Panel C */}
        <text x={PL} y={C0 - 10} style={{ ...LBL, fill: 'var(--cc)' }}>
          size of the gradient arriving at each layer on the way back, log scale
        </text>
        <rect x={PL} y={C0} width={640 - PL - PR} height={C1 - C0} fill="var(--sheet)" stroke="var(--rule)" />
        {decTicks(cl, ch).map((e) => (
          <g key={e}>
            <line x1={PL} x2={640 - PR} y1={cy(10 ** e)} y2={cy(10 ** e)} stroke="var(--grid)" />
            <text x={PL - 6} y={cy(10 ** e) + 3.5} textAnchor="end" style={TICK}>
              {pow10(e)}
            </text>
          </g>
        ))}
        {r.backNorm.map((v, l) => (
          <rect key={l} x={cx(l) - colW * 0.32} y={cy(v)} width={colW * 0.64} height={Math.max(0, C1 - cy(v))} rx={1.5} fill="var(--cc)" opacity={backOn(l) ? 0.85 : 0} style={{ transition: 'opacity 220ms' }} />
        ))}
        {Array.from({ length: D }, (_, l) => l)
          .filter((l) => l === 0 || (l + 1) % 5 === 0)
          .map((l) => (
            <text key={l} x={cx(l)} y={C1 + 16} textAnchor="middle" style={TICK}>
              {l + 1}
            </text>
          ))}
        <text x={640 - PR} y={C1 + 28} textAnchor="end" style={LBL}>
          layer →
        </text>
        <text x={PL} y={C1 + 28} style={LBL}>
          input side
        </text>
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: one neuron, Var(z) = n Var(w) Var(x) ---------- */

export function VarFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('init-fig2', { n: 16, sw: 0.5, sx: 1 })
  const n = Math.max(1, Math.min(256, Math.round(st.n)))
  const z = useMemo(() => neuronDraws(n, st.sw, st.sx), [n, st.sw, st.sx])
  const pred = n * st.sw ** 2 * st.sx ** 2
  const meas = variance(z)
  const [sd] = useGlide([Math.sqrt(pred)], Math.sqrt(pred) * 0.25)
  const h = histogram(z, -6, 6, 60)
  const dens = h.counts.map((c) => c / (z.length * h.width))
  const top = Math.max(0.5, Math.min(2.2, 1.2 / (Math.max(sd, 0.05) * Math.sqrt(2 * Math.PI))))
  const outside = z.filter((v) => Math.abs(v) > 6).length / z.length
  return (
    <Figure
      no={no}
      title="One neuron: how n, σ_w and σ_x set the spread of z"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\cb{n}\ \text{(inputs)}" value={n} min={1} max={256} log digits={0} color="var(--cb)" onChange={(v) => set((q) => ({ ...q, n: Math.round(v) }))} />
          <Slider label="\ca{\sigma_w}\ \text{(weight spread)}" value={st.sw} min={0.02} max={1.5} log digits={3} color="var(--ca)" onChange={(sw) => set((q) => ({ ...q, sw }))} />
          <Slider label="\cb{\sigma_x}\ \text{(input spread)}" value={st.sx} min={0.25} max={2} step={0.05} color="var(--cb)" onChange={(sx) => set((q) => ({ ...q, sx }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{Var}(z) = \\cb{${n}}\\cdot\\ca{${fmt(st.sw, 3)}}^2\\cdot\\cb{${fmt(st.sx)}}^2 = \\cd{${fmt(pred, 3)}}`, true) }} />
          <Readout
            rows={[
              [<Key c="cd">{'\\text{predicted Var}(z)'}</Key>, fmt(pred, 3)],
              [<Key c="cb">{'\\text{measured, 1500 draws}'}</Key>, fmt(meas, 3)],
              ['Spread (std) of z', fmt(Math.sqrt(meas), 3)],
            ]}
          />
          <button className="btn" onClick={() => set((q) => ({ ...q, sw: +(1 / Math.sqrt(n)).toFixed(4) }))}>
            Set <M>{'\\sigma_w = 1/\\sqrt{n}'}</M>
          </button>
          <div className="hint">Double n and the bell widens by √2. Setting σ_w = 1/√n cancels n exactly, so z keeps the spread of x.{outside > 0.01 ? ` ${Math.round(outside * 100)}% of draws fall outside the plot.` : ''}</div>
        </>
      }
    >
      <Plot dom={[-6, 6, 0, top]} aspect={1.9} maxH={330} label="Histogram of z with the predicted Gaussian" xlabel="weighted sum z">
        {(s) => (
          <>
            {dens.map((d, i) => (
              <rect key={i} x={s.x(-6 + i * h.width) + 0.5} y={s.y(Math.min(d, top))} width={Math.max(0, s.x(h.width) - s.x(0) - 1)} height={Math.max(0, s.y(0) - s.y(Math.min(d, top)))} fill="color-mix(in oklab, var(--cb) 40%, transparent)" />
            ))}
            <path d={fnPath(s, (x) => normalPdf(x, 0, Math.max(sd, 1e-3)))} fill="none" stroke="var(--cd)" strokeWidth={2} />
            <text x={sd < 2.2 ? s.x(sd + 0.25) : s.x(0)} y={(sd < 2.2 ? s.y(Math.min(top * 0.9, normalPdf(sd, 0, Math.max(sd, 1e-3)))) : s.y(Math.min(top * 0.9, normalPdf(0, 0, sd)))) - 10} textAnchor={sd < 2.2 ? 'start' : 'middle'} style={{ font: '500 11.5px var(--sans)', fill: 'var(--cd)' }}>
              predicted bell curve
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <DeepFigure />
    <VarFigure />
  </>
)

export default function Init() {
  return (
    <>
      <Question>Why does a 30-layer network often refuse to train at all, and how can one number, the scale of the random starting weights, fix it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Before training, every weight is a random number. Each layer then multiplies the signal by a random matrix. If on average that stretches the signal by a factor a little above 1,
          the stretching compounds: <M>{'1.1^{30} \\approx 17'}</M>. A little below 1 and it fades: <M>{'0.9^{30} \\approx 0.04'}</M>.
        </p>
        <p>
          The <Term t="gradient">gradient</Term> has the same problem in reverse. <Term t="backprop">Backpropagation</Term> carries it from the output back to the first layer through the same
          weights, so it also grows or shrinks by a factor per layer. Training needs both signals to arrive at a usable size. The scale of the initial weights sets that factor.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            A 20-layer tanh network has weights with standard deviation <M>{'0.5/\\sqrt{n}'}</M>. What do the last layer’s activations look like?
          </>
        }
        answer={1}
        why="The starting weights are too small. Each layer shrinks the signal by about half, and after 20 layers almost nothing is left."
        options={['Spread between −1 and 1, like the first layer', 'Squashed to almost exactly 0', 'Piled up at −1 and +1']}
        reveal="Figure 1 starts there. Look at the right end of the blue violins, then try the Too large preset and finally Xavier."
      />
      <DeepFigure no="1" />
      <p>
        Read the figure top to bottom. Each blue violin is the distribution of one layer’s activations over a batch of 32 random inputs. The middle panel tracks their spread on a log scale,
        where steady shrinking shows up as a straight downward line. The gold bars are the gradient that reaches each layer on the way back. Press Play to watch the forward pass, then the
        backward pass.
      </p>

      <Section id="math" no="§2" title="The mathematics: variance through one layer">
        <p>
          We need one tool. The <em>variance</em> <M>{'\\text{Var}(x)'}</M> of a random number is the average squared distance from its mean; its square root is the standard deviation, the
          spread. A neuron computes <M>{'z = \\sum_{i=1}^{n} \\ca{w_i}\\,\\cb{x_i}'}</M> from <M>{'\\cb{n}'}</M> inputs (biases start at 0). Assume the weights are independent with mean 0,
          and independent of the inputs.
        </p>
        <Steps
          rows={[
            ['\\text{Var}(z) = \\textstyle\\sum_{i=1}^{n} \\text{Var}(w_i x_i)', 'The weights are independent with mean 0, so any two of the n terms are uncorrelated, and the variance of a sum of uncorrelated terms is the sum of their variances.'],
            ['\\text{Var}(w_i x_i) = \\E[w_i^2 x_i^2] - \\bigl(\\E[w_i x_i]\\bigr)^2', 'Definition of variance: mean of the square minus square of the mean.'],
            ['= \\E[w_i^2]\\,\\E[x_i^2] - 0', 'Independence splits the expectation of a product. E[w] = 0 makes the second term vanish.'],
            ['= \\text{Var}(w)\\,\\E[x^2]', 'With mean 0, E[w²] is exactly Var(w).'],
            ['\\text{Var}(z) = n\\,\\text{Var}(w)\\,\\E[x^2]', 'Add up n identical terms. If x also has mean 0, E[x²] = Var(x).'],
          ]}
        />
        <MB>{'\\cd{\\text{Var}(z)} = \\cb{n}\\cdot\\ca{\\text{Var}(w)}\\cdot\\cb{\\text{Var}(x)}'}</MB>
        <p>
          In words: the spread of a weighted sum grows with the number of inputs and with the spread of the weights. Figure 2 checks this by simulation: the bars are 1500 random neurons, the
          green curve is the prediction.
        </p>
      </Section>
      <VarFigure no="2" />

      <Section id="choices" no="§3" title="Xavier and He: choosing Var(w)">
        <p>
          To keep the signal steady from layer to layer we want the multiplier <M>{'n\\,\\text{Var}(w)'}</M> to equal 1, after accounting for what the activation does to the variance.
        </p>
        <Steps
          rows={[
            ['\\text{tanh near } 0:\\ \\tanh z \\approx z \\;\\Rightarrow\\; \\E[a^2] \\approx \\text{Var}(z)', 'tanh has slope 1 at the origin, so small inputs pass through almost unchanged.'],
            ['n\\,\\text{Var}(w) = 1 \\;\\Rightarrow\\; \\text{Var}(w) = \\dfrac{1}{n}', 'Xavier (Glorot) initialization: standard deviation 1/√n. In Figure 1 that is g = 1.'],
            ['\\text{ReLU}:\\ \\E[a^2] = \\tfrac12\\,\\text{Var}(z)', 'z is symmetric about 0 and ReLU zeroes the negative half, so it keeps exactly half the mean square.'],
            ['n\\,\\text{Var}(w)\\cdot\\tfrac12 = 1 \\;\\Rightarrow\\; \\text{Var}(w) = \\dfrac{2}{n}', 'He (Kaiming) initialization: standard deviation √(2/n). In Figure 1 that is g = √2.'],
          ]}
        />
        <p>
          Writing <M>{'\\sigma_w = \\ca{g}/\\sqrt{n}'}</M>, the per-layer multiplier is <M>{'\\ca{g}^2'}</M> for tanh (only while its signals stay near 0) and <M>{'\\tfrac12\\ca{g}^2'}</M> for ReLU. After <M>L</M> layers it has been
          applied <M>L</M> times, which is why the middle panel of Figure 1 is close to a straight line, on its log scale, for ReLU and for tanh with small weights.
        </p>
        <Deeper title="The backward pass obeys the same rule">
          <p>
            Going backwards, the gradient arriving at unit <M>i</M> of the previous layer collects contributions from every unit it feeds (its fan-out, <M>{'n_{\\text{out}}'}</M> of them):
          </p>
          <Steps
            rows={[
              ["\\delta_i = f'(z_i)\\textstyle\\sum_{j} W_{ij}\\,\\delta_j", 'Chain rule. δ is shorthand for ∂L/∂z.'],
              ["\\text{Var}(\\delta_i) \\approx \\E[f'^2]\\; n_{\\text{out}}\\,\\text{Var}(w)\\;\\text{Var}(\\delta_j)", 'The same variance argument, now summing over n_out terms.'],
              ["\\E[f'^2] = \\tfrac12 \\text{ (ReLU)}, \\;\\approx 1 \\text{ (tanh near 0)}", 'ReLU’s slope is 1 on half the inputs and 0 on the other half.'],
            ]}
          />
          <p>
            When <M>{'n_{\\text{in}} = n_{\\text{out}}'}</M>, the same <M>{'\\text{Var}(w)'}</M> stabilizes both directions. Glorot and Bengio’s original Xavier rule,{' '}
            <M>{'\\text{Var}(w) = 2/(n_{\\text{in}} + n_{\\text{out}})'}</M>, is a compromise for layers where the two differ.
          </p>
        </Deeper>
        <Deeper title="Why Xavier still slowly shrinks a deep tanh network">
          <p>
            The derivation assumed tanh is linear. Away from 0 its slope is below 1, so each layer loses a little more than predicted; Figure 1 with tanh and g = 1 drifts down over 30
            layers. PyTorch’s recommended gain for tanh is 5/3, well above 1, which makes up for that loss. Try g = 1.67.
          </p>
        </Deeper>
      </Section>

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Figure 1’s layers have width n = 64.</p>
          <ol>
            <li>
              Xavier: <M>{'\\sigma_w = 1/\\sqrt{64} = 0.125'}</M>. He: <M>{'\\sigma_w = \\sqrt{2/64} = 0.177'}</M>.
            </li>
            <li>
              A common shortcut is <M>{'\\sigma_w = 0.2'}</M> for every layer. With ReLU that means <M>{'g = 0.2\\times8 = 1.6'}</M>, and a per-layer multiplier of{' '}
              <M>{'\\tfrac12(1.6)^2 = 1.28'}</M>.
            </li>
            <li>
              From layer 1 to layer 30 that is applied 29 times: <M>{'1.28^{29} \\approx 1290'}</M> in variance, so <M>{'\\sqrt{1290} \\approx 36'}</M> times in spread.
            </li>
            <li>
              Set ReLU, depth 30 and g = 1.6 in Figure 1. This random network shows about 23×: finite layers fluctuate around the prediction. Press New random network a few times.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Framework defaults</strong> keep the <M>{'1/n'}</M> scaling but not always the exact rule. PyTorch’s <code>nn.Linear</code> draws weights uniformly from <M>{'\\pm1/\\sqrt{n}'}</M> (variance <M>{'1/(3n)'}</M>), and{' '}
            <code>kaiming_normal_</code> gives He initialization for ReLU networks.
          </p>
          <p>
            <strong>ResNets</strong> were initialized with He’s rule, which is part of why networks with dozens of ReLU layers became trainable around 2015.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Transformers</strong> such as GPT-2 use a small fixed standard deviation (0.02) and scale the residual output projections by <M>{'1/\\sqrt{N}'}</M> for <M>N</M> residual
            layers, so the sum of many residual branches keeps a stable variance.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>One fixed scale for every layer.</strong> The right <M>{'\\sigma_w'}</M> depends on the fan-in <M>n</M>. A value that suits a 64-wide layer is too large for a 4096-wide one.
            </>,
            <>
              <strong>Xavier with ReLU.</strong> ReLU halves the mean square every layer, so from layer 1 to layer 30 it falls to <M>{'2^{-29}\\approx 2\\times10^{-9}'}</M> of its size. Use He for ReLU.
            </>,
            <>
              <strong>All-zero initialization.</strong> Every unit in a layer then computes the same thing and receives the same gradient, so they stay identical forever. Randomness breaks the
              symmetry.
            </>,
            <>
              <strong>Blaming the learning rate first.</strong> If the per-layer gradients differ by orders of magnitude, no single learning rate suits every layer. Check the per-layer norms.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="he512"
          prompt="A ReLU layer has fan-in n = 512. What standard deviation does He initialization use? Give four decimals."
          answer={0.0625}
          tol={0.01}
          hint="Variance 2/n, then take the square root."
          solution={<M>{'\\sqrt{2/512} = \\sqrt{1/256} = 1/16 = 0.0625'}</M>}
        />
        <NumQ
          id="varz"
          prompt={
            <>
              A neuron has <M>{'n = 100'}</M> inputs with <M>{'\\text{Var}(x) = 1'}</M> and weights with <M>{'\\text{Var}(w) = 0.02'}</M>. What is <M>{'\\text{Var}(z)'}</M>?
            </>
          }
          answer={2}
          tol={0.001}
          hint="Multiply the three factors n, Var(w) and Var(x)."
          solution={<M>{'100\\times0.02\\times1 = 2'}</M>}
        />
        <MCQ
          id="xavier-relu"
          prompt="A deep ReLU network is initialized with Var(w) = 1/n (Xavier). What happens to the mean square of the activations from one layer to the next?"
          choices={[
            { t: 'It stays the same', why: 'That would need n·Var(w)·½ = 1, i.e. Var(w) = 2/n. With 1/n the product is ½.' },
            { t: 'It halves', ok: true, why: 'n·(1/n)·½ = ½: ReLU discards half of the mean square and Xavier does not compensate.' },
            { t: 'It doubles', why: 'Doubling would need Var(w) = 4/n.' },
          ]}
        />
        <MCQ
          id="zero"
          prompt="Why not start every weight at exactly 0?"
          choices={[
            { t: 'Because zero weights make the loss infinite', why: 'The loss is finite; the network just outputs a constant.' },
            { t: 'Because every unit would stay identical to the others', ok: true, why: 'Identical starting points plus identical gradients keep the units identical. Random initialization breaks this symmetry.' },
            { t: 'Because gradients cannot be computed at 0', why: 'Gradients are well defined at 0. The issue is that they are identical across units (and with ReLU they are zero).' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Initialization only fixes the starting point. During training the weights move and the variance can drift again. Normalization layers and residual connections keep it in range for the
        whole run.
      </Callout>
    </>
  )
}
