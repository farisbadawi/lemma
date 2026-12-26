import { useMemo, useState } from 'react'
import { gap, gdPath, histogram, makeHouses, meanStd, sliceProblem, stepsToConverge, type House } from '../math/scaling'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { eigSym2 } from '../math/linalg'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Plot, pathOf, type Dom } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const HOUSES = makeHouses()
const lab = { font: '500 11.5px var(--sans)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 } as const
const big = (n: number) => (isFinite(n) ? Math.round(n).toLocaleString('en-US') : 'over 5,000,000')

function solveSteps(center: number, scale: number) {
  const P = sliceProblem(HOUSES, center, scale)
  return { P, eta: 1 / P.lmax, steps: stepsToConverge(P.A, P.wStar, [0, 0], 1 / P.lmax, 1e-3 * P.Lstar) }
}
const PRESETS = [
  { v: 'raw', l: 'Raw', sc: 0, ce: 0 },
  { v: 'scale', l: 'Divide by σ', sc: 1, ce: 0 },
  { v: 'std', l: 'Standardize', sc: 1, ce: 1 },
] as const
const PRESET_STEPS = PRESETS.map((p) => solveSteps(p.ce, p.sc).steps)

/* ---------- Steps on a log scale, so 17 and 38,000 fit on one ruler ---------- */
function StepsRuler({ current }: { current: number }) {
  const W = 280
  const L = 74
  const top = 5 // 10^5
  const x = (n: number) => L + (Math.log10(Math.max(1, n)) / top) * (W - L - 8)
  return (
    <svg viewBox={`0 0 ${W} 92`} width="100%" role="img" aria-label="Steps to converge for each preset on a logarithmic scale">
      {[0, 1, 2, 3, 4, 5].map((k) => (
        <g key={k}>
          <line x1={x(10 ** k)} x2={x(10 ** k)} y1={0} y2={72} stroke="var(--grid)" />
          <text x={x(10 ** k)} y={86} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
            {['1', '10', '100', '1k', '10k', '100k'][k]}
          </text>
        </g>
      ))}
      {PRESETS.map((p, i) => (
        <g key={p.v}>
          <text x={0} y={i * 22 + 14} style={{ font: '11.5px var(--sans)', fill: 'var(--ink-2)' }}>
            {p.l}
          </text>
          <rect x={L} y={i * 22 + 4} width={x(PRESET_STEPS[i]) - L} height={12} rx={2} fill="color-mix(in oklab, var(--ink-3) 30%, var(--sheet))" />
          <text x={x(PRESET_STEPS[i]) + 4} y={i * 22 + 14} style={{ font: '10.5px var(--mono)', fill: 'var(--ink-2)' }}>
            {big(PRESET_STEPS[i])}
          </text>
        </g>
      ))}
      <line x1={x(current)} x2={x(current)} y1={0} y2={70} stroke="var(--ca)" strokeWidth={2} />
    </svg>
  )
}

/* ---------- Figure 1: the bowl morphs as the features are rescaled and centered ---------- */
export function MorphFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('scaling-morph', { sc: 0, ce: 0 })
  const [sc, ce] = useGlide([st.sc, st.ce], 0.08, 1100)
  const { P, eta, steps } = useMemo(() => solveSteps(ce, sc), [ce, sc])
  const [shown, setShown] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const N = Math.min(isFinite(steps) ? steps : 300, 300)
  const path = gdPath(P.A, P.wStar, [0, 0], eta, N)
  const k = Math.min(shown ?? N, N)
  useLoop(() => setShown((n) => ((n ?? 0) >= N ? (setPlaying(false), N) : (n ?? 0) + 1)), playing, 12)
  const R = 0.78 * Math.max(Math.abs(P.wStar[0]), Math.abs(P.wStar[1]))
  const cx = P.wStar[0] / 2
  const cy = P.wStar[1] / 2
  const dom: Dom = [cx - R, cx + R, cy - R, cy + R]
  const q0 = gap(P.A, P.wStar, [0, 0])
  // Level sets of (w − w*)ᵀA(w − w*) are exact ellipses: semi-axes √(level/aᵢ) along A's eigenvectors.
  const rings = useMemo(() => {
    const { values, vectors } = eigSym2(P.A)
    const levels = [values[1] * (0.25 * R) ** 2, values[1] * (0.55 * R) ** 2, ...[0.3, 0.6, 1, 1.4].map((r) => q0 * r * r)]
    return levels.map((L) => {
      const r1 = Math.sqrt(L / values[0])
      const r2 = Math.sqrt(L / values[1])
      return Array.from({ length: 181 }, (_, i) => {
        const t = (i / 180) * 2 * Math.PI
        return [P.wStar[0] + r1 * Math.cos(t) * vectors[0][0] + r2 * Math.sin(t) * vectors[1][0], P.wStar[1] + r1 * Math.cos(t) * vectors[0][1] + r2 * Math.sin(t) * vectors[1][1]]
      })
    })
  }, [sc, ce]) // eslint-disable-line react-hooks/exhaustive-deps
  const preset = PRESETS.find((p) => p.sc === st.sc && p.ce === st.ce)?.v ?? ''
  const change = (p: { sc?: number; ce?: number }) => (set((s) => ({ ...s, ...p })), setPlaying(false), setShown(null))
  return (
    <Figure
      no={no}
      title="Rescale and center the features; watch the valley change shape"
      actions={<Seg value={preset} label="Feature preprocessing" options={PRESETS.map((p) => ({ v: p.v, l: p.l }))} onChange={(v) => { const p = PRESETS.find((q) => q.v === v)!; change({ sc: p.sc, ce: p.ce }) }} />}
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{ __html: tex(`\\cb{z_1} = \\frac{x_1 - ${fmt(P.m[0], 1)}}{${fmt(P.d[0], 2)}},\\qquad \\cb{z_2} = \\frac{x_2 - ${fmt(P.m[1], 2)}}{${fmt(P.d[1], 2)}}`, true) }}
          />
          <Slider label="\text{rescale: divide by } \sigma^{s},\ s" value={st.sc} min={0} max={1} digits={2} color="var(--ca)" onChange={(v) => change({ sc: v })} />
          <Slider label="\text{center: subtract } c\,\mu,\ c" value={st.ce} min={0} max={1} digits={2} color="var(--ca)" onChange={(v) => change({ ce: v })} />
          <Readout
            rows={[
              [<>Condition number <M>{'\\kappa = \\lambda_{\\max}/\\lambda_{\\min}'}</M></>, big(P.kappa)],
              [<>Largest safe learning rate <M>{'\\eta = 1/\\lambda_{\\max}'}</M></>, fmt(eta, eta < 0.01 ? 6 : 3)],
              ['Steps to within 0.1% of the best loss', big(steps)],
            ]}
          />
          <div>
            <div className="eyebrow" style={{ marginBottom: 4 }}>Steps needed (log scale)</div>
            <StepsRuler current={steps} />
          </div>
          <div className="hint">x₁ is size in m², x₂ is rooms. The red line marks the current setting.</div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(v) => (v && k >= N && setShown(0), setPlaying(v))}
            onStep={() => setShown((n) => ((n ?? N) >= N ? 1 : (n ?? 0) + 1))}
            onReset={() => (reset(), setPlaying(false), setShown(null))}
            counter={`step ${k} of ${big(steps)}${steps > 300 ? ' (first 300 drawn)' : ''}`}
          />
        </>
      }
    >
      <Plot dom={dom} equal maxH={430} label="Loss contours over the two weights with the gradient descent path" xlabel="w₁ (size)" ylabel="w₂ (rooms)">
        {(s) => (
          <>
            {rings.map((c, i) => (
              <path key={i} d={pathOf(s, c) + 'Z'} fill="none" stroke={i === 4 ? 'var(--ink-2)' : 'var(--ink-3)'} strokeOpacity={i === 4 ? 0.75 : 0.4} strokeWidth={i === 4 ? 1.3 : 0.9} />
            ))}
            <path d={pathOf(s, path.slice(0, k + 1))} fill="none" stroke="var(--ca)" strokeWidth={1.5} strokeLinejoin="round" />
            {path.slice(0, Math.min(k + 1, 80)).map((q, i) => (
              <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={2.1} fill="var(--ca)" />
            ))}
            <circle cx={s.x(0)} cy={s.y(0)} r={4.5} fill="var(--ink)" />
            <text x={s.x(0) + 8} y={s.y(0) + 16} style={{ ...lab, fill: 'var(--ink-2)' }}>
              start
            </text>
            <path d={`M${s.x(P.wStar[0]) - 5} ${s.y(P.wStar[1])}h10M${s.x(P.wStar[0])} ${s.y(P.wStar[1]) - 5}v10`} stroke="var(--cd)" strokeWidth={1.8} />
            <text x={s.x(P.wStar[0]) + 9} y={s.y(P.wStar[1]) - 8} style={{ ...lab, fill: 'var(--cd)' }}>
              best weights
            </text>
          </>
        )}
      </Plot>
      <div className="hint" style={{ marginTop: 6 }}>
        Both axes use the same scale, so the bowl's true shape shows. The darker ring passes through the start. The intercept is held at its best value throughout.
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: the data table and the histograms before and after ---------- */
function Hist({ series, dom, label, xlabel }: { series: { xs: number[]; lo: number; w: number; nb: number; c: string; name: string; half?: 0 | 1 }[]; dom: [number, number]; label: string; xlabel: string }) {
  const hs = series.map((q) => histogram(q.xs, q.lo, q.w, q.nb))
  const ymax = Math.max(...hs.flat()) + 1
  return (
    <Plot dom={[dom[0], dom[1], 0, ymax]} aspect={2.7} maxH={190} label={label} xlabel={xlabel} ylabel="houses">
      {(s) => (
        <>
          {series.map((q, k) => {
            const peak = hs[k].indexOf(Math.max(...hs[k]))
            const half = q.half === undefined ? [0, 1] : q.half === 0 ? [0, 0.5] : [0.5, 1]
            return (
              <g key={k}>
                {hs[k].map((c, i) =>
                  c ? <rect key={i} x={s.x(q.lo + (i + half[0]) * q.w) + 0.5} y={s.y(c)} width={Math.max(1, s.x(q.lo + (i + half[1]) * q.w) - s.x(q.lo + (i + half[0]) * q.w) - 1)} height={s.y(0) - s.y(c)} rx={1.5} fill={q.c} fillOpacity={0.8} style={{ transition: 'y 200ms, height 200ms' }} /> : null,
                )}
                <text x={s.x(q.lo + (peak + 0.5) * q.w) + (k ? 10 : -10)} y={s.y(hs[k][peak]) - 6} textAnchor={k ? 'start' : 'end'} style={{ ...lab, fill: q.c }}>
                  {q.name}
                </text>
              </g>
            )
          })}
        </>
      )}
    </Plot>
  )
}

export function TableFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('scaling-table', { sel: 1, sizes: HOUSES.map((h) => h.size) })
  const H: House[] = HOUSES.map((h, i) => ({ ...h, size: st.sizes[i] ?? h.size }))
  const sizes = H.map((h) => h.size)
  const rooms = H.map((h) => h.rooms)
  const s1 = meanStd(sizes)
  const s2 = meanStd(rooms)
  const z1 = sizes.map((x) => (x - s1.mu) / s1.sigma)
  const z2 = rooms.map((x) => (x - s2.mu) / s2.sigma)
  const h = H[st.sel]
  const zmin = Math.min(-3, ...z1, ...z2)
  const zmax = Math.max(3, ...z1, ...z2)
  const rawMax = Math.max(220, ...sizes) + 10
  const cell = { padding: '4px 6px', textAlign: 'right' as const, font: '500 12px/1.2 var(--mono)' }
  return (
    <Figure
      no={no}
      title="Standardizing the houses, one column at a time"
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
              __html:
                tex(`\\cb{z_1} = \\frac{${h.size} - ${fmt(s1.mu, 2)}}{${fmt(s1.sigma, 2)}} = ${fmt(z1[st.sel], 2)}`, true) +
                tex(`\\ce{z_2} = \\frac{${h.rooms} - ${fmt(s2.mu, 3)}}{${fmt(s2.sigma, 3)}} = ${fmt(z2[st.sel], 2)}`, true),
            }}
          />
          <Slider label={`\\text{size of house ${st.sel + 1} (m}^2\\text{)}`} value={h.size} min={30} max={600} step={1} digits={0} color="var(--cb)" onChange={(v) => set((q) => ({ ...q, sizes: q.sizes.map((x, i) => (i === q.sel ? Math.round(v) : x)) }))} />
          <div style={{ maxHeight: 250, overflow: 'auto', border: '1px solid var(--rule-2)', borderRadius: 6 }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
              <thead style={{ position: 'sticky', top: 0, background: 'var(--sheet)' }}>
                <tr style={{ color: 'var(--ink-3)' }}>
                  <th style={{ ...cell, font: '500 11px var(--sans)' }}>#</th>
                  <th style={{ ...cell, font: '500 11px var(--sans)', color: 'var(--cb)' }}>size</th>
                  <th style={{ ...cell, font: '500 11px var(--sans)', color: 'var(--ce)' }}>rooms</th>
                  <th style={{ ...cell, font: '500 11px var(--sans)', color: 'var(--cb)' }}>z₁</th>
                  <th style={{ ...cell, font: '500 11px var(--sans)', color: 'var(--ce)' }}>z₂</th>
                </tr>
              </thead>
              <tbody>
                {H.map((q, i) => (
                  <tr key={i} onClick={() => set((s) => ({ ...s, sel: i }))} style={{ cursor: 'pointer', background: i === st.sel ? 'color-mix(in oklab, var(--ca) 12%, transparent)' : undefined, borderTop: '1px dashed var(--rule-2)' }}>
                    <td style={{ ...cell, color: 'var(--ink-3)' }}>{i + 1}</td>
                    <td style={cell}>{q.size}</td>
                    <td style={cell}>{q.rooms}</td>
                    <td style={cell}>{fmt(z1[i], 2)}</td>
                    <td style={cell}>{fmt(z2[i], 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Readout
            rows={[
              [<>Feature 1 mean and spread <M>{'\\mu_1,\\ \\sigma_1'}</M></>, `${fmt(s1.mu, 2)}, ${fmt(s1.sigma, 2)}`],
              [<>Feature 2 mean and spread <M>{'\\mu_2,\\ \\sigma_2'}</M></>, `${fmt(s2.mu, 3)}, ${fmt(s2.sigma, 3)}`],
            ]}
          />
          <div className="hint">Click a row to see its arithmetic. Drag its size to 600 m² to see what one mansion does to everyone else's z.</div>
        </>
      }
    >
      <div className="eyebrow" style={{ margin: '2px 0 4px' }}>Before: raw units on one axis</div>
      <Hist
        label="Histograms of size and rooms in raw units on a shared axis"
        xlabel="raw value"
        dom={[0, rawMax]}
        series={[
          { xs: rooms, lo: 0.5, w: 1, nb: 7, c: 'var(--ce)', name: 'rooms' },
          { xs: sizes, lo: 0, w: 10, nb: Math.ceil(rawMax / 10), c: 'var(--cb)', name: 'size (m²)' },
        ]}
      />
      <div className="eyebrow" style={{ margin: '12px 0 4px' }}>After: standardized, on one axis</div>
      <Hist
        label="Histograms of standardized size and rooms on a shared axis"
        xlabel="z (standard deviations from the mean)"
        dom={[zmin - 0.2, zmax + 0.2]}
        series={[
          { xs: z1, lo: -10, w: 0.5, nb: 40, c: 'var(--cb)', name: 'size', half: 0 },
          { xs: z2, lo: -10, w: 0.5, nb: 40, c: 'var(--ce)', name: 'rooms', half: 1 },
        ]}
      />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MorphFigure />
    <TableFigure />
  </>
)

export default function Scaling() {
  return (
    <>
      <Question>House size is around 120 and the number of rooms is around 3. Why would gradient descent care which units you measured them in?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Predict price from two features: <M>{'\\hat y = w_1 x_1 + w_2 x_2 + b'}</M>, with <M>{'x_1'}</M> the size in m² and <M>{'x_2'}</M> the number of rooms. Nudge <M>{'w_1'}</M> by 0.1
          and every prediction moves by about 12, because sizes are about 120. Nudge <M>{'w_2'}</M> by the same 0.1 and predictions move by about 0.3.
        </p>
        <p>
          So the <Term t="loss">loss</Term> is very steep along <M>{'w_1'}</M> and nearly flat along <M>{'w_2'}</M>: a long, thin valley. Gradient descent uses one{' '}
          <Term t="lr">learning rate</Term> for both. It must be tiny to avoid flying off the steep walls, and a tiny step crawls along the flat floor.
        </p>
      </Section>

      <Predict
        prompt={<>With the raw features and the largest learning rate that never overshoots, roughly how many steps does gradient descent need to get within 0.1% of the best loss?</>}
        answer={2}
        why="The raw features have very different sizes, so the loss is a long thin valley. A step small enough not to overshoot across it is far too small to get along it, so progress is painfully slow."
        options={['About 20', 'About 1,000', 'Tens of thousands']}
        reveal="Read the step counter for Raw, then press Standardize and watch the valley inflate."
      />
      <MorphFigure no="1" />
      <p>
        Three things changed together as you standardized. The thin sliver became a nearly round bowl, the condition number <M>\kappa</M> (the ratio of steepest to flattest curvature, from
        the convexity lesson) fell from about 12,600 to under 5, and the step count fell from about 38,000 to 17. Dividing by <M>\sigma</M> alone gets you most of the way; centering finishes
        the job.
      </p>

      <Section id="math" no="§2" title="Standardization">
        <p>For each feature separately, subtract its mean and divide by its standard deviation:</p>
        <MB>{'\\cb{z} = \\frac{x - \\mu}{\\sigma}, \\qquad \\mu = \\frac1N\\sum_{i=1}^N x_i, \\qquad \\sigma = \\sqrt{\\frac1N\\sum_{i=1}^N (x_i - \\mu)^2}'}</MB>
        <p>
          In words: <M>\mu</M> (mu) is the average value of the feature and <M>\sigma</M> (sigma) is its typical distance from that average. The new value <M>z</M>, called a z-score, says
          how many standard deviations a house sits above (positive) or below (negative) the average house. Every standardized feature has mean 0 and standard deviation 1, whatever its
          original units.
        </p>
        <TableFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>House 2 in Figure 2 has 179 m² and 4 rooms. Across the 40 houses, size has <M>{'\\mu_1 = 119.95'}</M>, <M>{'\\sigma_1 = 36.30'}</M>, and rooms have <M>{'\\mu_2 = 2.875'}</M>, <M>{'\\sigma_2 = 1.469'}</M>.</p>
          <ol>
            <li>
              Size: <M>{'z_1 = (179 - 119.95)/36.30 = 59.05/36.30 \\approx 1.63'}</M>. About one and a half standard deviations larger than average.
            </li>
            <li>
              Rooms: <M>{'z_2 = (4 - 2.875)/1.469 = 1.125/1.469 \\approx 0.77'}</M>.
            </li>
            <li>
              In raw units the two numbers were 179 and 4, a factor of 45 apart. As z-scores they are 1.63 and 0.77: directly comparable.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 2 and click row 2 to check every number.</p>
        </Worked>
      </Section>

      <Section id="why" no="§3" title="Why the units shape the bowl">
        <p>
          Hold the intercept <M>b</M> at its best value and look at the loss as a function of the two weights. Its curvature along each weight comes straight from the data:
        </p>
        <Steps
          rows={[
            ['L(\\mathbf w) = \\frac1N\\sum_{i=1}^N \\big(w_1x_{1i} + w_2x_{2i} + b - y_i\\big)^2', 'Mean squared error with two features; xⱼᵢ is feature j of house i.'],
            ['\\frac{\\partial^2 L}{\\partial w_1^2} = \\frac2N\\sum_i x_{1i}^2, \\qquad \\frac{\\partial^2 L}{\\partial w_2^2} = \\frac2N\\sum_i x_{2i}^2', 'Differentiate twice. The curvature along a weight is twice the average square of its feature.'],
            ['2\\,(119.95^2 + 36.30^2) \\approx 31{,}400 \\quad\\text{vs}\\quad 2\\,(2.875^2 + 1.469^2) \\approx 21', 'Average of x² is μ² + σ². Our houses: the w₁ direction is about 1,500 times more curved.'],
            ['x_1 \\to a\\,x_1 \\;\\Rightarrow\\; \\frac{\\partial^2 L}{\\partial w_1^2} \\to a^2\\,\\frac{\\partial^2 L}{\\partial w_1^2}', 'Change units (m² to cm² is a = 10,000) and the curvature scales by a². Units are not cosmetic to gradient descent.'],
            ['z = \\frac{x-\\mu}{\\sigma} \\;\\Rightarrow\\; \\frac2N\\sum_i z_i^2 = 2', 'Standardized features have mean 0 and variance 1, so every weight gets curvature exactly 2.'],
          ]}
        />
        <p>
          The diagonal alone gives a ratio of 1,500, yet the raw <M>\kappa</M> is about 12,600. The extra comes from the off-diagonal term <M>{'\\frac2N\\sum_i x_{1i}x_{2i}'}</M>: big features
          with big means look alike to the loss, which tilts and further thins the valley. After standardizing, all that remains is the genuine correlation <M>\rho</M> between size and rooms
          (here 0.65), which leaves <M>{'\\kappa = (1+\\rho)/(1-\\rho) \\approx 4.7'}</M>.
        </p>
        <Deeper title="Why centering matters, and what would remove the last tilt">
          <p>
            A feature with a large mean is mostly a constant: every size is “120 plus a bit”. Two such columns are both mostly that constant, so the loss cannot easily tell their weights
            apart, which is exactly a thin diagonal valley. Subtracting <M>\mu</M> removes the shared constant. It also helps the intercept: with centered features its best value is simply
            the mean price, whatever the weights, so <M>b</M> no longer interferes with them.
          </p>
          <p>
            Standardizing fixes each feature's scale but not the correlation between features. Rotating the features onto their principal components and then scaling those (called
            whitening) would make the bowl perfectly round, <M>{'\\kappa = 1'}</M>. It is rarely worth it for inputs: a mild leftover tilt costs only a few extra steps. Adam does not remove it either, because it rescales one weight at a time and cannot rotate.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Standard preprocessing.</strong> scikit-learn's <code>StandardScaler</code> computes exactly this <M>\mu</M> and <M>\sigma</M>. Images are scaled from 0..255 to 0..1 and
            often standardized per colour channel.
          </p>
          <p>
            <strong>Inside networks.</strong> Batch normalization and layer normalization standardize the activations between layers during training, for the same reason: keep every layer's
            inputs on a comparable scale so one learning rate suits all weights.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Beyond speed.</strong> Anything that measures distance or size treats features unequally when their units differ: k-nearest neighbours, k-means, SVMs with RBF kernels and
            L2 or L1 penalties. Tree models split one feature at a time and do not care.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§5" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Computing μ and σ on all the data.</strong> Fit them on the training set only, then reuse those numbers on validation and test data. Otherwise test information leaks into
              training.
            </>,
            <>
              <strong>Forgetting the transform at prediction time.</strong> A model trained on z-scores must be fed z-scores, computed with the training μ and σ.
            </>,
            <>
              <strong>Expecting different predictions.</strong> For unregularized linear regression, standardizing changes the speed of training and the units of the weights, not the fitted
              predictions.
            </>,
            <>
              <strong>Ignoring outliers.</strong> One 600 m² mansion inflates <M>\sigma</M> and squashes every ordinary house toward 0. Robust scaling (median and interquartile range) resists
              this.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§6" title="Check your understanding">
        <NumQ
          id="z"
          prompt={
            <>
              A feature has mean <M>{'\\mu = 100'}</M> and standard deviation <M>{'\\sigma = 20'}</M>. What is the z-score of <M>{'x = 130'}</M>?
            </>
          }
          answer={1.5}
          tol={0}
          hint="Subtract the mean, then divide by the standard deviation."
          solution={<M>{'(130 - 100)/20 = 1.5'}</M>}
        />
        <NumQ
          id="units"
          prompt={
            <>
              You switch size from m² to cm² (multiply every size by 10,000). By what factor does the curvature <M>{'\\partial^2 L/\\partial w_1^2'}</M> change?
            </>
          }
          answer={1e8}
          tol={0.001}
          hint="The curvature is the average of x₁² (times 2). What happens to x₁² when x₁ is multiplied by 10,000?"
          solution={
            <>
              <M>{'(10^4)^2 = 10^8'}</M>. The valley gets a hundred million times steeper in that direction.
            </>
          }
        />
        <MCQ
          id="predictions"
          prompt="You standardize both features and refit an unregularized linear regression to convergence. Compared with the raw fit, the predictions are:"
          choices={[
            { t: 'Identical', ok: true, why: 'Standardizing is an invertible change of units; the best model is the same model, written with different weights.' },
            { t: 'More accurate', why: 'The set of models you can express is unchanged, so the best one is unchanged. Only training speed improves.' },
            { t: 'Centered around zero', why: 'The inputs are centered, not the outputs; with the intercept, predictions are still in thousands.' },
          ]}
        />
        <MCQ
          id="leak"
          prompt="Which data should μ and σ be computed from?"
          choices={[
            { t: 'The whole dataset, so the estimates are as precise as possible', why: 'That lets the test set influence training, so test scores become optimistic.' },
            { t: 'The training set only, then reused everywhere', ok: true, why: 'The test set must stay unseen. Apply the training μ and σ to it, exactly as you would to new data in production.' },
            { t: 'Each set separately', why: 'Then the same raw house would get different z-scores in training and test, and the weights would not mean the same thing.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        So far the weights could go anywhere. The lesson on constraints covers optimizing when they must satisfy a condition, the idea behind support vector machines and a new reading of regularization.
      </Callout>
    </>
  )
}
