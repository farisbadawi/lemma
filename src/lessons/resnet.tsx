import { useMemo, useState } from 'react'
import { gradProfile, identityError, perLayerFactor, scalarBlock, type ResAct } from '../math/resnet'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const GLIDE = 'transform 420ms cubic-bezier(.2,.8,.2,1), opacity 220ms'
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹'
const sci = (x: number) => {
  if (!isFinite(x) || x === 0) return '0'
  if (x >= 0.01 && x < 1000) return fmt(x, x < 1 ? 3 : 2)
  const e = Math.floor(Math.log10(x))
  return `${(x / 10 ** e).toFixed(1)} × 10${(e < 0 ? '⁻' : '') + String(Math.abs(e)).split('').map((c) => SUP[+c]).join('')}`
}
const texSci = (x: number) => {
  if (x >= 0.01 && x < 1000) return fmt(x, x < 1 ? 3 : 2)
  const e = Math.floor(Math.log10(x))
  return `${(x / 10 ** e).toFixed(1)}\\times10^{${e}}`
}

/* ---------- Figure 1: how much gradient survives the trip back ---------- */

const LO = -12
const HI = 4
export function GradFlowFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('resnet-flow', { depth: 30, act: 'relu' as ResAct, g: 1 })
  const [shown, setShown] = useState<number | null>(null) // layers revealed during the replay, counted from the output
  const L = st.depth
  const plain = useMemo(() => gradProfile(L, st.act, st.g, 'plain'), [L, st.act, st.g])
  const res = useMemo(() => gradProfile(L, st.act, st.g, 'residual'), [L, st.act, st.g])
  useLoop(() => setShown((s) => (s === null || s >= L ? null : s + 1)), shown !== null, 14)
  const W = 720
  const ML = 52
  const PH = 118
  const top = [24, 24 + PH + 46]
  const bw = (W - ML - 10) / (L + 1)
  const ly = (v: number) => (Math.max(LO, Math.min(HI, Math.log10(Math.max(v, 1e-300)))) - LO) / (HI - LO)
  const rho = [perLayerFactor(plain.rel), perLayerFactor(res.rel)]
  const panel = (k: 0 | 1, rel: number[], color: string, name: string, eq: string) => (
    <g>
      <text x={ML} y={top[k] - 8} style={{ font: '600 12.5px var(--sans)', fill: color }}>
        {name}
        <tspan style={{ font: 'italic 12.5px var(--serif)', fill: 'var(--ink-2)' }} dx={8}>
          {eq}
        </tspan>
      </text>
      {[-12, -8, -4, 0, 4].map((e) => (
        <g key={e}>
          <line x1={ML} x2={W - 10} y1={top[k] + PH * (1 - (e - LO) / (HI - LO))} y2={top[k] + PH * (1 - (e - LO) / (HI - LO))} stroke={e === 0 ? 'var(--ink-3)' : 'var(--grid)'} strokeDasharray={e === 0 ? '4 3' : undefined} />
          <text x={ML - 6} y={top[k] + PH * (1 - (e - LO) / (HI - LO)) + 3.5} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
            {e === 0 ? '1' : `10${(e < 0 ? '⁻' : '') + String(Math.abs(e)).split('').map((c) => SUP[+c]).join('')}`}
          </text>
        </g>
      ))}
      {rel.map((v, l) => {
        const h = PH * ly(v)
        const vis = shown === null || l >= L - shown
        return (
          <g key={l}>
            <rect x={0} y={0} width={Math.max(1, bw * 0.72)} height={1} fill={color} fillOpacity={v < 10 ** LO ? 0.3 : 0.85} style={{ transform: `translate(${ML + (l + 0.14) * bw}px, ${top[k] + PH}px) scale(1, ${-h})`, transition: GLIDE, opacity: vis ? 1 : 0 }}>
              <title>{`layer ${l}: ${sci(v)}`}</title>
            </rect>
          </g>
        )
      })}
    </g>
  )
  return (
    <Figure
      no={no}
      title="How much of the error signal reaches each layer"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setShown(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.act} label="Activation" options={(['relu', 'tanh', 'sigmoid'] as ResAct[]).map((a) => ({ v: a, l: a === 'relu' ? 'ReLU' : a }))} onChange={(act) => set((s) => ({ ...s, act }))} />
          <Slider label="\text{depth } L" value={L} min={2} max={60} step={1} digits={0} onChange={(d) => set((s) => ({ ...s, depth: Math.round(d) }))} />
          <Slider label="\text{weight scale } \ca{g}" value={st.g} min={0.25} max={4} log digits={2} color="var(--ca)" onChange={(g) => set((s) => ({ ...s, g }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned} \\textstyle\\frac{\\|\\cc{g_0}\\|}{\\|\\cc{g_L}\\|} &\\approx \\rho^{L} \\\\ \\ca{\\text{plain}}: &\\; ${fmt(rho[0], 2)}^{${L}} = ${texSci(plain.rel[0])} \\\\ \\cd{\\text{residual}}: &\\; ${fmt(rho[1], 3)}^{${L}} = ${texSci(res.rel[0])} \\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<Key c="ca">{'\\rho_{\\text{plain}}'}</Key>, fmt(rho[0], 3)],
              [<Key c="cd">{'\\rho_{\\text{res}}'}</Key>, fmt(rho[1], 3)],
              ['Branch scale β', fmt(1 / Math.sqrt(L), 3)],
            ]}
          />
          <div className="hint">
            <M>{'\\rho'}</M> is the average factor each layer multiplies the signal by. Hunt for the <M>{'\\ca{g}'}</M> that keeps the plain net near 1: ReLU needs about 1.41, tanh about 1.
          </div>
        </>
      }
      foot={
        <button className="btn" onClick={() => setShown(0)} disabled={shown !== null}>
          <Icon name="play" size={13} /> Replay the backward pass
        </button>
      }
    >
      <svg viewBox={`0 0 ${W} ${top[1] + PH + 34}`} width="100%" role="img" aria-label="Gradient norm reaching each layer, on a log scale, for a plain and a residual network" style={{ display: 'block' }}>
        {panel(0, plain.rel, 'var(--ca)', 'plain', 'hₗ = Wₗ φ(hₗ₋₁)')}
        {panel(1, res.rel, 'var(--cd)', 'residual', 'hₗ = hₗ₋₁ + β Wₗ φ(hₗ₋₁)')}
        <text x={ML} y={top[1] + PH + 16} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          layer 0 (input)
        </text>
        <text x={W - 10} y={top[1] + PH + 16} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          layer {L} (output)
        </text>
        <path d={`M${W / 2 + 60} ${top[1] + PH + 24}h-120m6 -4l-6 4l6 4`} fill="none" stroke="var(--cc)" strokeWidth={1.3} />
        <text x={W / 2} y={top[1] + PH + 16} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--cc)' }}>
          gradient travels this way
        </text>
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: one residual block, forward and backward ---------- */

type Pt = [number, number]
const along = (pts: Pt[], t: number): Pt => {
  const seg = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]))
  let d = t * seg.reduce((a, b) => a + b, 0)
  for (let i = 0; i < seg.length; i++) {
    if (d <= seg[i]) return [pts[i][0] + ((pts[i + 1][0] - pts[i][0]) * d) / seg[i], pts[i][1] + ((pts[i + 1][1] - pts[i][1]) * d) / seg[i]]
    d -= seg[i]
  }
  return pts[pts.length - 1]
}

const bez = (a: Pt, b: Pt, c: Pt, d: Pt, n = 16): Pt[] =>
  Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n
    const u = 1 - t
    return [u * u * u * a[0] + 3 * u * u * t * b[0] + 3 * u * t * t * c[0] + t * t * t * d[0], u * u * u * a[1] + 3 * u * u * t * b[1] + 3 * u * t * t * c[1] + t * t * t * d[1]]
  })
const X0: Pt = [70, 92]
const SUM: Pt = [600, 92]
const FPATH: Pt[] = [X0, [170, 92], [520, 92], SUM]
const IPATH: Pt[] = [X0, ...bez([110, 92], [128, 92], [124, 176], [160, 176]), ...bez([520, 176], [560, 176], [578, 150], [SUM[0], SUM[1] + 14]), SUM]
const poly = (pts: Pt[]) => 'M' + pts.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('L')

export function BlockFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('resnet-block', { x: 1, w1: 1, w2: 0.2, mode: 'backward' as 'forward' | 'backward' })
  const [phase, setPhase] = useState<number | null>(null)
  useLoop(() => setPhase((p) => (p === null ? null : p >= 1 ? null : p + 0.012)), phase !== null, 60)
  const b = scalarBlock(st.x, st.w1, st.w2)
  const fwd = st.mode === 'forward'
  const boxes = [
    { x: 190, t: 'W₁' },
    { x: 300, t: 'tanh' },
    { x: 410, t: 'W₂' },
  ]
  const k = phase === null ? null : fwd ? phase : 1 - phase
  const dotF = k === null ? null : along(FPATH, k)
  const dotI = k === null ? null : along(IPATH.slice(0, -1), k)
  // Dot area tracks magnitude: full size on the shortcut; on the branch it shrinks (or grows) to |F/x| or |∂F/∂x| while crossing the boxes.
  const magF = fwd ? Math.abs(b.F) / Math.max(Math.abs(st.x), 1e-9) : Math.abs(b.dF)
  const through = k === null ? 0 : Math.max(0, Math.min(1, ((fwd ? k : 1 - k) - 0.23) / 0.58))
  const rF = 7 + (7 * Math.sqrt(Math.min(4, magF)) - 7) * through
  const val = (x: number, y: number, s: string, c: string) => (
    <text x={x} y={y} textAnchor="middle" style={{ font: '500 12px var(--mono)', fill: c }}>
      {s}
    </text>
  )
  return (
    <Figure
      no={no}
      title="A residual block: two routes from x to y"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\cb{x}\ \text{(input)}" value={st.x} min={-2} max={2} color="var(--cb)" onChange={(x) => set((s) => ({ ...s, x }))} />
          <Slider label="\ca{w_1}\ \text{(first weight)}" value={st.w1} min={-3} max={3} color="var(--ca)" onChange={(w1) => set((s) => ({ ...s, w1 }))} />
          <Slider label="\ca{w_2}\ \text{(second weight)}" value={st.w2} min={-2} max={2} color="var(--ca)" onChange={(w2) => set((s) => ({ ...s, w2 }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned} \\ca{F} &= \\ca{w_2}\\tanh(\\ca{w_1}\\cb{x}) = ${fmt(b.F, 3)} \\\\ y &= \\cb{x} + \\ca{F} = ${fmt(b.y, 3)} \\\\ \\cc{\\tfrac{\\partial F}{\\partial x}} &= \\ca{w_2 w_1}(1-\\tanh^2(\\ca{w_1}\\cb{x})) = ${fmt(b.dF, 3)} \\\\ \\cc{\\tfrac{\\partial y}{\\partial x}} &= \\cd{1} + \\cc{\\tfrac{\\partial F}{\\partial x}} = ${fmt(b.dy, 3)} \\end{aligned}`,
                true,
              ),
            }}
          />
          <div className="hint">
            Set <M>{'\\ca{w_2} = 0'}</M>: the branch goes silent, yet the block still passes a slope of exactly 1 along the green route.
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.mode} label="Direction" options={[{ v: 'forward', l: 'Forward values' }, { v: 'backward', l: 'Backward gradients' }]} onChange={(mode) => set((s) => ({ ...s, mode }))} />
          <button className="btn" onClick={() => setPhase(0)} disabled={phase !== null}>
            <Icon name="play" size={13} /> {fwd ? 'Send x through' : 'Send the gradient back'}
          </button>
        </>
      }
    >
      <svg viewBox="0 0 700 210" width="100%" role="img" aria-label="Block diagram: x splits into a learned branch F and an identity shortcut, which are added to give y" style={{ display: 'block' }}>
        <path d={poly(FPATH)} fill="none" stroke="var(--ca)" strokeWidth={1.6} />
        <path d={poly(IPATH.slice(0, -1))} fill="none" stroke="var(--cd)" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
        <line x1={SUM[0] + 14} y1={92} x2={672} y2={92} stroke="var(--ink-2)" strokeWidth={1.6} />
        {boxes.map((q) => (
          <g key={q.t}>
            <rect x={q.x} y={72} width={88} height={40} rx={7} fill="var(--sheet)" stroke="var(--ca)" strokeWidth={1.4} />
            <text x={q.x + 44} y={97} textAnchor="middle" style={{ font: 'italic 14px var(--serif)', fill: 'var(--ca)' }}>
              {q.t}
            </text>
          </g>
        ))}
        <text x={345} y={56} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--ca)' }}>
          learned branch F(x)
        </text>
        <text x={345} y={198} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--cd)' }}>
          identity shortcut: copies x unchanged
        </text>
        <circle cx={SUM[0]} cy={SUM[1]} r={14} fill="var(--sheet)" stroke="var(--ink-2)" strokeWidth={1.4} />
        <path d={`M${SUM[0] - 7} ${SUM[1]}h14M${SUM[0]} ${SUM[1] - 7}v14`} stroke="var(--ink)" strokeWidth={1.6} />
        <circle cx={X0[0]} cy={X0[1]} r={5} fill="var(--cb)" />
        <text x={X0[0] - 12} y={X0[1] + 5} textAnchor="end" style={{ font: 'italic 600 16px var(--serif)', fill: 'var(--cb)' }}>
          x
        </text>
        <text x={684} y={97} style={{ font: 'italic 600 16px var(--serif)', fill: 'var(--ink)' }}>
          y
        </text>
        {fwd ? (
          <>
            {val(X0[0], 70, fmt(st.x), 'var(--cb)')}
            {val(555, 82, `F = ${fmt(b.F)}`, 'var(--ca)')}
            {val(555, 160, `+ ${fmt(st.x)}`, 'var(--cd)')}
            {val(650, 80, fmt(b.y), 'var(--ink)')}
          </>
        ) : (
          <>
            {val(650, 80, '1.00', 'var(--cc)')}
            {val(140, 82, `× ${fmt(b.dF, 3)}`, 'var(--cc)')}
            {val(200, 164, '× 1', 'var(--cc)')}
            {val(X0[0], 70, fmt(b.dy, 3), 'var(--cc)')}
          </>
        )}
        {dotF && <circle cx={dotF[0]} cy={dotF[1]} r={Math.max(1.5, rF)} fill={fwd ? 'var(--cb)' : 'var(--cc)'} />}
        {dotI && <circle cx={dotI[0]} cy={dotI[1]} r={7} fill={fwd ? 'var(--cb)' : 'var(--cc)'} />}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: can a block learn to do nothing? ---------- */

const bestA = (w: number) => {
  let num = 0
  let den = 0
  for (let i = 0; i <= 40; i++) {
    const x = -2 + i / 10
    const t = Math.tanh(w * x)
    num += x * t
    den += t * t
  }
  return den > 1e-12 ? num / den : NaN
}
const heatOf = (kind: 'plain' | 'residual') => (w: number, a: number) => (Math.log10(identityError(kind, w, a) + 1e-4) + 4) / 5

export function IdentityFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('resnet-identity', { w: 1.5, a: 1.2 })
  const ep = identityError('plain', st.w, st.a)
  const er = identityError('residual', st.w, st.a)
  const move = (w: number, a: number) => set({ w: +w.toFixed(2), a: +a.toFixed(2) })
  const land = (kind: 'plain' | 'residual') => (
    <div style={{ flex: '1 1 260px', minWidth: 0 }}>
      <div style={{ fontSize: 13, margin: '0 0 4px 38px', color: kind === 'plain' ? 'var(--ca)' : 'var(--cd)' }}>
        {kind === 'plain' ? 'plain: y = a·tanh(wx)' : 'residual: y = x + a·tanh(wx)'}
      </div>
      <Plot dom={[-3, 3, -3, 3]} equal maxH={300} xlabel="w" ylabel="a" label={`Identity error of a ${kind} block over w and a`} heat={{ key: kind, f: heatOf(kind), colors: ['--cd', '--paper'], alpha: 0.75 }}>
        {(s) => (
          <>
            {kind === 'plain' ? (
              <>
                <path d={fnPath(s, (w) => (Math.abs(w) < 0.05 ? NaN : bestA(w)))} fill="none" stroke="var(--cd)" strokeWidth={1.4} strokeDasharray="5 4" />
                <text x={s.x(0.45)} y={s.y(2.75)} style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
                  valley runs off to w → 0, a → ∞
                </text>
              </>
            ) : (
              <>
                <line x1={s.x(-3)} x2={s.x(3)} y1={s.y(0)} y2={s.y(0)} stroke="var(--cd)" strokeWidth={2.4} />
                <text x={s.x(-2.85)} y={s.y(0) - 8} style={{ font: '11px var(--sans)', fill: 'var(--cd)' }}>
                  a = 0: exact identity, error 0
                </text>
              </>
            )}
            <Handle s={s} x={st.w} y={st.a} color={kind === 'plain' ? 'var(--ca)' : 'var(--cd)'} label={`Weights (w, a), ${kind} block`} onMove={move} />
          </>
        )}
      </Plot>
    </div>
  )
  return (
    <Figure
      no={no}
      title="Can one block learn to do nothing? Identity error over its two weights"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Plot dom={[-2, 2, -2.6, 2.6]} aspect={1.25} maxH={200} xlabel="x" ylabel="y" label="The two blocks' outputs against the identity line">
            {(s) => (
              <>
                <path d={fnPath(s, (x) => x)} fill="none" stroke="var(--ink-3)" strokeDasharray="4 4" />
                <path d={fnPath(s, (x) => st.a * Math.tanh(st.w * x))} fill="none" stroke="var(--ca)" strokeWidth={2} />
                <path d={fnPath(s, (x) => x + st.a * Math.tanh(st.w * x))} fill="none" stroke="var(--cd)" strokeWidth={2} />
              </>
            )}
          </Plot>
          <Readout
            rows={[
              [<Key c="ca">{'\\text{plain error}'}</Key>, fmt(ep, 4)],
              [<Key c="cd">{'\\text{residual error}'}</Key>, fmt(er, 4)],
            ]}
          />
          <div className="hint">Dashed: the identity y = x. Drag the handle in either map; both share the same w and a. Darker green means closer to the identity.</div>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
        {land('plain')}
        {land('residual')}
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GradFlowFigure />
    <BlockFigure />
  </>
)

export default function ResNet() {
  return (
    <>
      <Question>If a 20-layer network works, why does a 56-layer version of it do worse, even on the data it was trained on?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          <Term t="backprop">Backpropagation</Term> sends the error signal from the output back to the first layer, and every layer it passes through multiplies it by that layer’s local
          slope. Multiply 50 numbers that are each a little below 1 and you get almost nothing; a little above 1 and you get an explosion. Deep plain networks live on that knife edge.
        </p>
        <p>
          A residual block changes one thing. Instead of replacing its input, it <em>adds a correction</em> to it: <M>{'y = x + F(x)'}</M>. The input now has a direct route to the
          output, and so does the gradient on the way back. Each block’s slope becomes “1 plus something”, and if those somethings are small enough for the depth, the product stays near 1.
        </p>
      </Section>

      <Predict
        prompt="A plain 30-layer ReLU network with ordinary small random weights. What fraction of the output's gradient reaches layer 0?"
        answer={2}
        options={['About the same (within 10×)', 'About 1/100', 'Less than 1/10,000']}
        reveal="The default settings answer it: about 2.6 × 10⁻⁵ for the plain net. The residual net, with the same weights, loses none of it: about 1.8 times the output’s gradient arrives. Replay the backward pass to watch the signal travel."
      />
      <GradFlowFigure no="1" />
      <p>
        On a log scale an exponential decay is a straight ramp, which is exactly what the red bars show. Moving <M>{'\\ca{g}'}</M> tilts the ramp up or down; only one value
        flattens it. The green bars move far less: at <M>{'\\ca{g} = 4'}</M> with 30 layers the residual gradient grows about 180 times, the plain one about 10¹⁴ times.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write <M>{'h_l'}</M> for the vector of activations after layer <M>l</M> and <M>{'\\cc{g_l} = \\partial L/\\partial h_l'}</M> for the gradient of the loss <M>L</M> with
          respect to it. A <strong>Jacobian</strong> <M>{'\\partial h_l/\\partial h_{l-1}'}</M> is the matrix of every partial derivative of the layer’s outputs with respect to its inputs:
          the many-variable version of a slope. The <Term t="chain">chain rule</Term> sends the gradient back one layer at a time:
        </p>
        <MB>{'\\cc{g_{l-1}} = \\left(\\frac{\\partial h_l}{\\partial h_{l-1}}\\right)^{\\!\\top} \\cc{g_l} \\quad\\Rightarrow\\quad \\cc{g_0} = J_1^\\top J_2^\\top \\cdots J_L^\\top\\, \\cc{g_L}'}</MB>
        <p>
          In words: the gradient at the first layer is the output gradient pushed back through all <M>L</M> Jacobians, one after another. If each shrinks vectors by a factor{' '}
          <M>{'\\rho'}</M> on average, the result has size about <M>{'\\rho^L \\|\\cc{g_L}\\|'}</M>. That is the formula in the figure’s panel.
        </p>
        <p>
          A residual block computes <M>{'y = x + \\ca{F}(x)'}</M>, where <M>{'\\ca{F}'}</M> is a small stack of layers (the learned branch) and <M>x</M> also travels unchanged
          along a shortcut. Differentiate:
        </p>
        <Steps
          rows={[
            ['y = x + F(x)', 'The block’s definition. Both terms are vectors of the same size.'],
            ['\\frac{\\partial y}{\\partial x} = \\frac{\\partial x}{\\partial x} + \\frac{\\partial F}{\\partial x}', 'The derivative of a sum is the sum of the derivatives.'],
            ['\\frac{\\partial x}{\\partial x} = I', <>Each output of the copy depends only on the matching input, with slope 1. That is the identity matrix <M>I</M>: ones on the diagonal, zeros elsewhere.</>],
            ['\\frac{\\partial y}{\\partial x} = I + \\frac{\\partial F}{\\partial x}', 'Substitute. The block’s Jacobian is the identity plus the branch’s Jacobian.'],
            ['\\cc{g_x} = \\cc{g_y} + \\left(\\frac{\\partial F}{\\partial x}\\right)^{\\!\\top}\\cc{g_y}', <>Apply the chain rule: the incoming gradient arrives <em>untouched</em> via the shortcut, plus whatever the branch adds.</>],
          ]}
        />
        <p>
          So the plain product <M>{'J_1^\\top\\cdots J_L^\\top'}</M> becomes <M>{'(I + \\ca{A_1})^\\top\\cdots(I + \\ca{A_L})^\\top'}</M>, with <M>{'\\ca{A_l}'}</M> the branch Jacobians. When
          the branches start small, every factor is close to <M>I</M> and the product cannot collapse. Our figure scales each branch by <M>{'\\beta = 1/\\sqrt{L}'}</M> to keep them small;
          real ResNets get the same effect from normalization layers inside the branch.
        </p>
        <BlockFigure no="2" />
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 2: <M>{'\\cb{x} = 1'}</M>, <M>{'\\ca{w_1} = 1'}</M>, <M>{'\\ca{w_2} = 0.2'}</M>, so the branch is <M>{'F(x) = 0.2\\tanh(x)'}</M>.
          </p>
          <ol>
            <li>
              Forward: <M>{'\\tanh(1) = 0.762'}</M>, so <M>{'F = 0.2 \\times 0.762 = 0.152'}</M> and <M>{'y = 1 + 0.152 = 1.152'}</M>.
            </li>
            <li>
              Branch slope: <M>{'\\frac{\\partial F}{\\partial x} = 0.2 \\times 1 \\times (1 - 0.762^2) = 0.2 \\times 0.420 = 0.084'}</M>.
            </li>
            <li>
              Block slope: <M>{'\\frac{\\partial y}{\\partial x} = 1 + 0.084 = 1.084'}</M>.
            </li>
            <li>
              Stack ten blocks with that same slope. Plain (branch only): <M>{'0.084^{10} \\approx 1.7\\times10^{-11}'}</M>. Residual: <M>{'1.084^{10} \\approx 2.2'}</M>. One signal is gone;
              the other is still the same order of size.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="degradation" no="§4" title="The degradation problem">
        <p>
          In 2015, He and colleagues trained plain networks of 20 and 56 layers on the same images. The deeper one had higher error on the <em>training</em> set. That rules out{' '}
          <Term t="overfit">overfitting</Term>, which makes training error lower, not higher. They called it degradation.
        </p>
        <p>
          It should not happen. Copy the 20 good layers and make the 36 extra ones do nothing (output their input), and the deep net equals the shallow one. So a solution at least as good
          exists; the optimizer just fails to find it. Their networks used normalization, so vanishing gradients at the start were not the whole story. The question is: how easy is it for a
          block to learn “do nothing”?
        </p>
        <IdentityFigure no="3" />
        <p>
          For the plain block, error 0 is never reached inside the box: tanh bends, so matching a straight line needs a tiny <M>w</M> and a huge <M>a</M>, far from where training starts.
          For the residual block, the whole line <M>{'a = 0'}</M> is perfect. “Do nothing” is the easiest thing a residual block can do, so extra blocks cost nothing and the deep network is
          free to use them only where they help.
        </p>
        <Deeper title="A residual network is many networks of different depths">
          <p>
            Multiply out two blocks: <M>{'(I + A_1)(I + A_2) = I + A_1 + A_2 + A_1A_2'}</M>. Each term is a route through the network that uses some branches and skips the others. With{' '}
            <M>L</M> blocks there are <M>{'2^L'}</M> routes, and the number that pass through exactly <M>k</M> branches is <M>{'\\binom{L}{k}'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            Most routes are of medium length, and the very long ones carry tiny gradients (they multiply many small <M>A</M>s). Experiments that delete single blocks from a trained ResNet
            barely hurt it, while deleting a layer from a plain net destroys it. The residual net behaves like a large ensemble of shallower networks sharing weights.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>ResNets.</strong> ResNet-50 and ResNet-152 stack bottleneck blocks (1×1, 3×3, 1×1 convolutions) with shortcuts around each. When a block changes the number of channels
            or the resolution, the shortcut uses a 1×1 convolution so the shapes still add.
          </p>
          <p>
            <strong>Transformers.</strong> Every attention layer and every MLP in a transformer is wrapped as <M>{'x + \\text{Sublayer}(x)'}</M>. The running vector that flows through the
            shortcuts is often called the residual stream, and it is why models with a hundred layers train at all.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Zero-initialised branches.</strong> A common trick sets the last scale of each branch to 0 at the start, so every block begins as the exact identity and the network
            starts out effectively shallow.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Calling it a fix for overfitting.</strong> Residual connections fix <em>optimization</em>: the deep plain net was worse on its own training data.
            </>,
            <>
              <strong>Forgetting the shapes must match.</strong> <M>{'x + F(x)'}</M> needs both to have the same size. When a block downsamples, the shortcut needs its own projection.
            </>,
            <>
              <strong>Confusing addition with concatenation.</strong> A U-Net or DenseNet skip <em>stacks</em> features side by side; a residual skip <em>adds</em> them. Only addition gives
              the <M>{'I + \\partial F/\\partial x'}</M> Jacobian.
            </>,
            <>
              <strong>Thinking the shortcut alone is enough.</strong> With large branches the factors <M>{'I + A_l'}</M> can still multiply up and explode. Normalization or small branch
              scales keep them near <M>I</M>.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="slope"
          prompt={
            <>
              A scalar residual block has branch slope <M>{'\\partial F/\\partial x = -0.3'}</M> at the current input. What is <M>{'\\partial y/\\partial x'}</M>?
            </>
          }
          answer={0.7}
          tol={0.001}
          hint="The block is y = x + F(x). Differentiate each term."
          solution={<M>{'\\partial y/\\partial x = 1 + (-0.3) = 0.7'}</M>}
        />
        <NumQ
          id="decay"
          prompt="In a plain network every layer multiplies the gradient's size by 0.8. What fraction of the output gradient reaches the input of a 20-layer network? Give 4 decimals."
          answer={0.0115}
          tol={0.0006}
          hint="Twenty factors of 0.8 multiply together."
          solution={<M>{'0.8^{20} \\approx 0.0115'}</M>}
        />
        <MCQ
          id="identity"
          prompt="What must a residual block y = x + F(x) learn in order to pass its input through unchanged?"
          choices={[
            { t: 'Its branch weights must make F(x) = x', why: 'That would give y = 2x. The shortcut already supplies the x.' },
            { t: 'F(x) = 0, for example by setting the branch’s last weights to zero', ok: true, why: 'Then y = x exactly. Zero is easy to reach, which is why extra residual blocks rarely make training harder.' },
            { t: 'Nothing is possible: the block always changes its input', why: 'Setting the branch to zero gives exactly y = x.' },
            { t: 'Very large weights in the branch', why: 'Large branch weights move y further from x, not closer.' },
          ]}
        />
        <MCQ
          id="degrade"
          prompt="A 56-layer plain network has higher training error than a 20-layer one. Which explanation fits?"
          choices={[
            { t: 'Overfitting: the deep network memorised the training set', why: 'Memorising would make training error lower, not higher.' },
            { t: 'The deep network cannot represent what the shallow one does', why: 'It can: copy the 20 layers and make the rest the identity.' },
            { t: 'Optimization: gradient descent fails to find good weights for the deep plain stack', ok: true, why: 'A good solution exists but is hard to reach. Residual blocks make the identity, and so the shallow solution, easy to reach.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Recurrent networks apply the same layer again and again through time, so their gradients face the same product of many factors. LSTMs solve it with a path that adds rather than
        multiplies, the same idea as the shortcut here.
      </Callout>
    </>
  )
}
