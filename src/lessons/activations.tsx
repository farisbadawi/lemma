import { useMemo, useState, type ReactNode } from 'react'
import { ACTS, ACT_IDS, LEAK, Phi, TAU, bendNet, blend, gaussSamples, histogram, lowGradIntervals, phi, pushThrough, type ActId } from '../math/activations'
import { sigmoid } from '../math/ml'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { REDUCED, easeOut, useGlide } from '../ui/motion'
import { Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const OPTS = ACT_IDS.map((v) => ({ v, l: ACTS[v].name }))
const LBL = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const pct = (x: number) => `${(x * 100).toFixed(1)}%`

/* ---------- Figure 1: f and f′ side by side ---------- */

const ZS = Array.from({ length: 201 }, (_, i) => -5 + i * 0.05)
const at = (arr: number[], z: number) => arr[Math.max(0, Math.min(arr.length - 1, Math.round((z + 5) / 0.05)))]

/** f at the probe, with the numbers substituted. */
function fLine(id: ActId, z: number) {
  const Z = `\\ca{${fmt(z)}}`
  const y = `\\cd{${fmt(ACTS[id].f(z), 3)}}`
  if (id === 'relu') return `f(${Z}) = \\max(0,\\,${Z}) = ${y}`
  if (id === 'leaky') return z > 0 ? `f(${Z}) = ${Z} = ${y}` : `f(${Z}) = ${LEAK}\\times${Z} = ${y}`
  if (id === 'tanh') return `f(${Z}) = \\tanh(${Z}) = ${y}`
  if (id === 'sigmoid') return `f(${Z}) = \\frac{1}{1+e^{${fmt(-z)}}} = ${y}`
  if (id === 'gelu') return `f(${Z}) = ${Z}\\,\\Phi(${Z}) = (${fmt(z)})(${fmt(Phi(z), 3)}) = ${y}`
  return `f(${Z}) = ${Z}\\,\\sigma(${Z}) = (${fmt(z)})(${fmt(sigmoid(z), 3)}) = ${y}`
}
/** f′ at the probe, with the numbers substituted. */
function dLine(id: ActId, z: number) {
  const Z = `\\ca{${fmt(z)}}`
  const d = `\\cc{${fmt(ACTS[id].df(z), 3)}}`
  const s = sigmoid(z)
  if (id === 'relu' || id === 'leaky') return `f'(${Z}) = ${d}\\quad(z ${z > 0 ? '>' : '\\le'} 0)`
  if (id === 'tanh') return `f'(${Z}) = 1-(${fmt(Math.tanh(z), 3)})^2 = ${d}`
  if (id === 'sigmoid') return `f'(${Z}) = (${fmt(s, 3)})(1-${fmt(s, 3)}) = ${d}`
  if (id === 'gelu') return `f'(${Z}) = ${fmt(Phi(z), 3)} + (${fmt(z)})(${fmt(phi(z), 3)}) = ${d}`
  return `f'(${Z}) = ${fmt(s, 3)}\\,\\bigl(1+(${fmt(z)})(${fmt(1 - s, 3)})\\bigr) = ${d}`
}

const NOTE: Record<ActId, ReactNode> = {
  relu: 'Slope exactly 1 for z > 0 and exactly 0 for z < 0. No saturation on the right; a hard dead zone on the left.',
  leaky: 'Like ReLU, but negative inputs keep slope 0.1 here (0.01 is the usual default), so the gradient never stops completely.',
  tanh: 'Outputs between −1 and 1, centred on 0. The slope peaks at 1 when z = 0 and drops below 0.05 once |z| > 2.18.',
  sigmoid: 'Outputs between 0 and 1. The slope peaks at only 0.25 and drops below 0.05 once |z| > 2.89.',
  gelu: 'A smooth ReLU: z times Φ(z), the chance that a standard Gaussian falls below z. It dips to −0.17 at z ≈ −0.75, where its slope crosses zero.',
  silu: 'z times σ(z), another smooth ReLU. It dips to −0.28 at z ≈ −1.28 and goes flat again far to the left.',
}

export function CurveFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('activations-fig1', { act: 'tanh' as ActId, z0: 1, shade: true })
  const A = ACTS[st.act] ?? ACTS.tanh
  const fy = useGlide(ZS.map(A.f), 0.25)
  const dy = useGlide(ZS.map(A.df), 0.25)
  const bands = useMemo(() => lowGradIntervals(A.df, -5, 5), [A])
  const z0 = st.z0
  const y0 = A.f(z0)
  const d0 = A.df(z0)
  const blocked = Math.abs(d0) < TAU
  const zf = at(fy, 3.6) > 2.6 ? 2.15 : 3.6
  return (
    <Figure
      no={no}
      title="An activation and its slope"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.act} label="Activation" options={OPTS} onChange={(act) => set((q) => ({ ...q, act }))} />
          <div className="live" style={{ display: 'grid', gap: 4 }}>
            <div dangerouslySetInnerHTML={{ __html: tex(fLine(st.act, z0), true) }} />
            <div dangerouslySetInnerHTML={{ __html: tex(dLine(st.act, z0), true) }} />
          </div>
          <Readout
            rows={[
              [<Key c="ca" name="Input">{'z'}</Key>, fmt(z0)],
              [<Key c="cd" name="Output">{'f(z)'}</Key>, fmt(y0, 3)],
              [<Key c="cc" name="Slope">{"f'(z)"}</Key>, fmt(d0, 3)],
              ['Share of gradient passed back', pct(Math.abs(d0))],
            ]}
          />
          <div>{blocked ? <span className="badge warn">Gradient blocked here</span> : <span className="badge ok">Gradient flows here</span>}</div>
          <div className="hint">{NOTE[st.act]}</div>
        </>
      }
      foot={
        <>
          <Seg value={NaN} label="Jump the probe" options={[-4, -2, -0.75, 0, 1, 4].map((v) => ({ v, l: `z = ${fmt(v, v % 1 ? 2 : 0).replace('-', '−')}` }))} onChange={(v) => set((q) => ({ ...q, z0: v }))} />
          <Toggle checked={st.shade} onChange={(b) => set((q) => ({ ...q, shade: b }))}>
            Shade where |f′| &lt; 0.05
          </Toggle>
        </>
      }
    >
      <Plot dom={[-5, 5, -1.5, 3]} aspect={1.7} maxH={430} label={`${A.name} and its derivative`} xlabel="input z">
        {(s) => (
          <>
            {st.shade &&
              bands.map(([a, b], i) => (
                <g key={i}>
                  <rect x={s.x(a)} y={s.pad.t} width={Math.max(0, s.x(b) - s.x(a))} height={s.h} fill="var(--ink-3)" opacity={0.1} />
                  {s.x(b) - s.x(a) > 70 && (
                    <text x={(s.x(a) + s.x(b)) / 2} y={s.pad.t + 16} textAnchor="middle" style={LBL}>
                      gradient blocked
                    </text>
                  )}
                </g>
              ))}
            <line x1={s.x(-5)} x2={s.x(5)} y1={s.y(-1.25)} y2={s.y(-1.25)} stroke="var(--rule)" strokeWidth={3} strokeLinecap="round" />
            <line x1={s.x(z0)} x2={s.x(z0)} y1={s.y(-1.25)} y2={s.y(Math.max(y0, d0))} stroke="var(--ink-4)" strokeDasharray="2 4" />
            <line x1={s.x(z0 - 1.1)} y1={s.y(y0 - 1.1 * d0)} x2={s.x(z0 + 1.1)} y2={s.y(y0 + 1.1 * d0)} stroke="var(--cc)" strokeWidth={1} strokeDasharray="4 3" />
            <path d={pathOf(s, ZS.map((z, i) => [z, dy[i]]))} fill="none" stroke="var(--cc)" strokeWidth={1.6} />
            <path d={pathOf(s, ZS.map((z, i) => [z, fy[i]]))} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
            <text x={s.x(zf) - 6} y={s.y(at(fy, zf)) - 9} textAnchor="end" style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cd)' }}>
              f(z)
            </text>
            <text x={s.x(4.3)} y={s.y(at(dy, 4.3)) - 8} textAnchor="middle" style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cc)' }}>
              f′(z)
            </text>
            <circle cx={s.x(z0)} cy={s.y(d0)} r={4} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.5} />
            <circle cx={s.x(z0)} cy={s.y(y0)} r={4.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={s.x(-4.9)} y={s.y(-1.25) - 8} style={LBL}>
              drag z
            </text>
            <Handle s={s} x={z0} y={-1.25} r={6} label="Probe input z" onMove={(x) => set((q) => ({ ...q, z0: +x.toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2 (signature): a whole batch pushed through the activation ---------- */

const EPS = gaussSamples(4000, 11)
const ZLO = -6
const ZHI = 6
const NB = 60
const NO = 48
const DECILES = [-1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816]
const OUT_DOM: Record<ActId, [number, number]> = { relu: [-1, 6], leaky: [-1, 6], gelu: [-1, 6], silu: [-1, 6], tanh: [-1.25, 1.25], sigmoid: [-0.15, 1.15] }
const OUT_TICKS: Record<ActId, number[]> = { relu: [0, 2, 4], leaky: [0, 2, 4], gelu: [0, 2, 4], silu: [0, 2, 4], tanh: [-1, 0, 1], sigmoid: [0, 0.5, 1] }
const PRESETS: Record<string, [number, number]> = { Healthy: [0, 1], Wide: [0, 3], Narrow: [0, 0.3], Shifted: [2, 1], 'Dead unit': [-3, 1] }
// Layout of the transfer diagram (viewBox units).
const VW = 640
const VH = 436
const MX0 = 142
const MX1 = 626
const MY0 = 12
const MY1 = 300
const IB = 306 // input histogram baseline (bars hang down from here)
const OB = 134 // output histogram baseline (bars grow left from here)
const ZG = Array.from({ length: 241 }, (_, i) => ZLO + ((ZHI - ZLO) * i) / 240)
const NDOTS = 44

export function TransferFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('activations-fig2', { act: 'tanh' as ActId, mu: 0, sd: 2 })
  const [k, setK] = useState<number | null>(null)
  useLoop(() => setK((v) => (v === null || v >= 1.7 ? null : v + 1 / 80)), k !== null, 60)
  const id = ACTS[st.act] ? st.act : 'tanh'
  const A = ACTS[id]
  const r = useMemo(() => pushThrough(id, st.mu, st.sd, EPS), [id, st.mu, st.sd])
  const [alo, ahi] = OUT_DOM[id]
  const X = (z: number) => MX0 + ((z - ZLO) / (ZHI - ZLO)) * (MX1 - MX0)
  const Y = (a: number) => MY1 - ((Math.max(alo, Math.min(ahi, a)) - alo) / (ahi - alo)) * (MY1 - MY0)
  const hin = histogram(r.z, ZLO, ZHI, NB)
  const hout = histogram(r.a, alo, ahi, NO)
  const maxIn = Math.max(1, ...hin.counts)
  const maxOut = Math.max(1, ...hout.counts)
  const inH = useGlide(hin.counts.map((c) => (c / maxIn) * 96), 18)
  const outH = useGlide(hout.counts.map((c) => (c / maxOut) * 112), 18)
  const curve = useGlide(ZG.map((z) => Y(A.f(z))), 6)
  const qz = DECILES.map((q) => st.mu + st.sd * q)
  const qy = useGlide(qz.map((z) => Y(A.f(z))), 6)
  const bands = useMemo(() => lowGradIntervals(A.df, ZLO, ZHI), [A])
  const spike = hout.counts.indexOf(maxOut)
  const spikeFrac = maxOut / EPS.length
  const verdict =
    r.fracLow > 0.9
      ? 'Almost every input lands where the slope is flat. This unit is dead or saturated: its weights receive almost no gradient.'
      : r.fracLow > 0.3
        ? 'A large share of the batch sends back almost no gradient. Learning for this unit is slowed.'
        : 'Most inputs land where f is sloped, so gradients flow back.'
  return (
    <Figure
      no={no}
      title="Push a whole batch through the activation"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setK(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={id} label="Activation" options={OPTS} onChange={(act) => set((q) => ({ ...q, act }))} />
          <Slider label="\mu\ \text{(mean of } z)" value={st.mu} min={-3} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(mu) => set((q) => ({ ...q, mu }))} />
          <Slider label="\sigma\ \text{(spread of } z)" value={st.sd} min={0.2} max={3} step={0.05} color="var(--ca)" onChange={(sd) => set((q) => ({ ...q, sd }))} />
          <div className="live" style={{ display: 'grid', gap: 4 }}>
            <div dangerouslySetInnerHTML={{ __html: tex(`\\frac{\\#\\{\\,|f'(z_i)| < ${TAU}\\,\\}}{${EPS.length}} = \\frac{${r.low}}{${EPS.length}} = \\cc{${fmt(r.fracLow, 3)}}`, true) }} />
            {id === 'relu' && <div dangerouslySetInnerHTML={{ __html: tex(`\\text{exact: }\\Phi\\!\\left(\\tfrac{-\\ca{${fmt(st.mu, 1)}}}{\\ca{${fmt(st.sd)}}}\\right) = \\Phi(${fmt(-st.mu / st.sd)}) = \\cc{${fmt(Phi(-st.mu / st.sd), 3)}}`, true) }} />}
          </div>
          <Readout
            rows={[
              ['Inputs with gradient blocked', pct(r.fracLow)],
              [<span>Average slope <M>{"\\overline{f'(z)}"}</M></span>, fmt(r.meanGrad, 3)],
              ['Output mean', fmt(r.meanOut, 3)],
              ['Output spread (std)', fmt(r.sdOut, 3)],
            ]}
          />
          <div className="hint">{verdict}</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Input presets" options={Object.keys(PRESETS).map((v) => ({ v, l: v }))} onChange={(p) => set((q) => ({ ...q, mu: PRESETS[p][0], sd: PRESETS[p][1] }))} />
          {!REDUCED && (
            <button className="btn primary" onClick={() => setK(0)} disabled={k !== null}>
              <Icon name="play" size={13} /> Send {NDOTS} examples through
            </button>
          )}
        </>
      }
    >
      <svg viewBox={`0 0 ${VW} ${VH}`} width="100%" role="img" aria-label={`Input distribution, ${A.name} curve and output distribution`} style={{ display: 'block', maxHeight: 480 }}>
        <rect x={MX0} y={MY0} width={MX1 - MX0} height={MY1 - MY0} fill="var(--sheet)" stroke="var(--rule)" />
        {bands.map(([a, b], i) => (
          <g key={i}>
            <rect x={X(a)} y={MY0} width={Math.max(0, X(b) - X(a))} height={IB + 100 - MY0} fill="var(--ink-3)" opacity={0.09} />
            {X(b) - X(a) > 74 && (
              <text x={(X(a) + X(b)) / 2} y={MY0 + 16} textAnchor="middle" style={LBL}>
                gradient blocked
              </text>
            )}
          </g>
        ))}
        {OUT_TICKS[id].map((t) => (
          <g key={t}>
            <line x1={MX0} x2={MX1} y1={Y(t)} y2={Y(t)} stroke="var(--grid)" />
            <text x={MX0 + 5} y={Y(t) - 4} style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
              {String(t).replace('-', '−')}
            </text>
          </g>
        ))}
        {[-6, -4, -2, 0, 2, 4, 6].map((t) => (
          <g key={t}>
            <line x1={X(t)} x2={X(t)} y1={MY1} y2={MY1 + 4} stroke="var(--ink-4)" />
            <text x={X(t)} y={VH - 8} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
              {String(t).replace('-', '−')}
            </text>
          </g>
        ))}
        {/* equal-probability slices: each gap between neighbouring lines holds 10% of the batch */}
        {qz.map((z, i) =>
          z < ZLO || z > ZHI ? null : (
            <g key={i}>
              <path d={`M${X(z)} ${IB}V${qy[i]}H${OB + 6}`} fill="none" stroke="var(--cb)" strokeOpacity={i === 4 ? 0.75 : 0.35} strokeWidth={i === 4 ? 1.3 : 1} />
              <line x1={OB} x2={OB + 8} y1={qy[i]} y2={qy[i]} stroke="var(--cd)" strokeWidth={1.6} />
            </g>
          ),
        )}
        <path d={curve.map((y, i) => `${i ? 'L' : 'M'}${X(ZG[i]).toFixed(1)} ${y.toFixed(1)}`).join('')} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
        <text x={MX1 - 8} y={curve[curve.length - 1] + (curve[curve.length - 1] < MY0 + 30 ? 20 : -10)} textAnchor="end" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--cd)' }}>
          f
        </text>
        {/* input histogram, hanging below the z axis; faded where the slope is small */}
        {inH.map((h, i) => {
          const c = ZLO + (i + 0.5) * hin.width
          const g = Math.abs(A.df(c))
          return <rect key={i} x={X(ZLO + i * hin.width) + 0.6} y={IB} width={Math.max(0, X(ZLO + hin.width) - X(ZLO) - 1.2)} height={Math.max(0, h)} fill={g < TAU ? 'var(--ink-4)' : 'var(--cb)'} opacity={g < TAU ? 0.8 : 0.3 + 0.7 * Math.min(1, g)} />
        })}
        <text x={OB} y={IB + 18} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
          inputs z
        </text>
        <text x={OB} y={IB + 34} textAnchor="end" style={LBL}>
          bars fade as f′ shrinks
        </text>
        <text x={OB} y={IB + 50} textAnchor="end" style={LBL}>
          grey: blocked
        </text>
        {/* output histogram, growing left from the output axis */}
        {outH.map((w, i) => {
          const ya = Y(alo + (i + 1) * hout.width)
          const yb = Y(alo + i * hout.width)
          return <rect key={i} x={OB - Math.max(0, w)} y={ya + 0.5} width={Math.max(0, w)} height={Math.max(0, yb - ya - 1)} fill="var(--cd)" opacity={0.75} />
        })}
        <line x1={OB} x2={OB} y1={MY0} y2={MY1} stroke="var(--ink-4)" />
        <text x={OB} y={9} textAnchor="end" style={{ ...LBL, fill: 'var(--cd)' }}>
          outputs f(z)
        </text>
        {spikeFrac > 0.2 && (
          <text x={OB - outH[spike] - 2} y={Y(alo + (spike + 0.5) * hout.width) - 8} style={{ font: '500 11px var(--sans)', fill: 'var(--cd)' }}>
            {Math.round(spikeFrac * 100)}% here
          </text>
        )}
        {k !== null &&
          EPS.slice(0, NDOTS).map((e, i) => {
            const z = st.mu + st.sd * e
            if (z < ZLO || z > ZHI) return null
            const p = (k - (i / NDOTS) * 0.7) / 1
            if (p <= 0) return null
            const yTop = Y(A.f(z))
            const up = easeOut(Math.min(1, p / 0.5))
            const across = easeOut(Math.max(0, Math.min(1, (p - 0.5) / 0.5)))
            const cx = X(z) + (OB + 4 - X(z)) * across
            const cy = IB + 40 + (yTop - IB - 40) * up
            return <circle key={i} cx={cx} cy={cy} r={3.6} fill={p < 0.5 ? 'var(--cb)' : 'var(--cd)'} stroke="var(--sheet)" strokeWidth={1} opacity={p > 1 ? Math.max(0, 1 - (p - 1) * 2) : 1} />
          })}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: bending a decision boundary ---------- */

const BDOM: [number, number, number, number] = [-3, 3, -3, 3]

export function BendFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('activations-fig3', { act: 'relu' as ActId, t: 1, c: -1.2, p: [1, 0.5] })
  const [anim, setAnim] = useState(false)
  useLoop(() => set((q) => (q.t >= 1 ? (setAnim(false), { ...q, t: 1 }) : { ...q, t: Math.min(1, +(q.t + 0.01).toFixed(3)) })), anim, 40)
  const id = ACTS[st.act] ? st.act : 'relu'
  const ph = blend(id, st.t)
  const g = (x: number, y: number) => bendNet(ph, st.c, x, y).g
  const segs = contours(g, BDOM, [0], 90)[0].segs
  const r = bendNet(ph, st.c, st.p[0], st.p[1])
  const lab = segs.reduce((b, sg) => (sg[0] > b[0] && Math.abs(sg[1]) < 2.6 ? sg : b), [-9, 0, 0, 0])
  const cls = r.g > 0
  const P = (v: number) => fmt(v)
  return (
    <Figure
      no={no}
      title="Two hidden units bend a straight boundary"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setAnim(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={id} label="Activation" options={OPTS} onChange={(act) => set((q) => ({ ...q, act }))} />
          <Slider label="t\ \text{(0 = linear, 1 = full } f)" value={st.t} min={0} max={1} step={0.01} color="var(--ca)" onChange={(t) => (setAnim(false), set((q) => ({ ...q, t })))} />
          <Slider label="c\ \text{(output bias)}" value={st.c} min={-3} max={1} step={0.05} color="var(--ca)" onChange={(c) => set((q) => ({ ...q, c }))} />
          <div className="live" style={{ display: 'grid', gap: 2 }}>
            <div dangerouslySetInnerHTML={{ __html: tex(`h_1 = \\varphi(x_1 + x_2) = \\varphi(${P(r.z1)}) = ${P(r.h1)}`) }} />
            <div dangerouslySetInnerHTML={{ __html: tex(`h_2 = \\varphi(x_2 - x_1) = \\varphi(${P(r.z2)}) = ${P(r.h2)}`) }} />
            <div dangerouslySetInnerHTML={{ __html: tex(`g = h_1 + h_2 + \\ca{c} = \\cd{${P(r.g)}}`) }} />
          </div>
          <Readout
            rows={[
              ['Probe point', `(${fmt(st.p[0])}, ${fmt(st.p[1])})`],
              ['Predicted side', <span style={{ color: cls ? 'var(--ca)' : 'var(--cb)' }}>{cls ? 'red (g > 0)' : 'blue (g < 0)'}</span>],
            ]}
          />
          <div className="hint">
            <M>{'\\varphi(z) = (1-t)\\,z + t\\,f(z)'}</M>. At <M>{'t = 0'}</M> both units are linear and the boundary is a straight line. Raise <M>t</M> and it bends where it crosses the violet hinge
            lines.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (set((q) => ({ ...q, t: 0 })), setAnim(true))} disabled={anim}>
            <Icon name="play" size={13} /> Bend it: t from 0 to 1
          </button>
          <span className="hint">Drag the black point to trace any input.</span>
        </>
      }
    >
      <Plot dom={BDOM} equal maxH={440} label="Decision regions of a two-unit network" xlabel="x₁" ylabel="x₂" heat={{ key: `${id}${st.t}${st.c}`, f: (x, y) => sigmoid(3 * g(x, y)), colors: ['--cb', '--ca'], alpha: 0.3 }}>
        {(s) => (
          <>
            <line x1={s.x(-3)} y1={s.y(3)} x2={s.x(3)} y2={s.y(-3)} stroke="var(--ce)" strokeDasharray="5 5" strokeWidth={1} />
            <line x1={s.x(-3)} y1={s.y(-3)} x2={s.x(3)} y2={s.y(3)} stroke="var(--ce)" strokeDasharray="5 5" strokeWidth={1} />
            <text x={s.x(-2.8)} y={s.y(2.55)} style={{ font: '11px var(--sans)', fill: 'var(--ce)' }}>
              h₁ switches on/off
            </text>
            <text x={s.x(2.8)} y={s.y(2.55)} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ce)' }}>
              h₂ switches on/off
            </text>
            <path d={segPath(s, segs)} stroke="var(--ink)" strokeWidth={2} fill="none" strokeLinecap="round" />
            {lab[0] > -9 && (
              <text x={s.x(lab[0]) - 6} y={s.y(lab[1]) - 8} textAnchor="end" style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--ink)' }}>
                g = 0
              </text>
            )}
            <Handle s={s} x={st.p[0]} y={st.p[1]} color="var(--ink)" label="Probe point" onMove={(x, y) => set((q) => ({ ...q, p: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <TransferFigure />
    <CurveFigure />
    <BendFigure />
  </>
)

const TROWS: [string, string, string, string][] = [
  ['ReLU', '\\max(0,\\,z)', '1 \\text{ if } z>0,\\ 0 \\text{ if } z<0', 'Cheap. Never saturates for z > 0; dead for z < 0.'],
  ['Leaky ReLU', 'z \\text{ if } z>0,\\ \\alpha z \\text{ otherwise}', '1 \\text{ or } \\alpha', 'A small slope α keeps negative inputs alive.'],
  ['tanh', '\\dfrac{e^{z}-e^{-z}}{e^{z}+e^{-z}}', '1-\\tanh^2 z', 'S-curve centred on 0; saturates for |z| > 2.2.'],
  ['Sigmoid', '\\sigma(z) = \\dfrac{1}{1+e^{-z}}', '\\sigma(z)\\,(1-\\sigma(z))', 'S-curve in (0, 1); slope never above 0.25.'],
  ['GELU', 'z\\,\\Phi(z)', '\\Phi(z)+z\\,\\varphi(z)', 'Smooth ReLU; used in BERT and GPT-2.'],
  ['SiLU (swish)', 'z\\,\\sigma(z)', '\\sigma(z)\\,\\bigl(1+z(1-\\sigma(z))\\bigr)', 'Smooth ReLU; used in many vision and language models.'],
]
const td = { padding: '7px 10px', borderBottom: '1px solid var(--rule-2)', verticalAlign: 'middle' as const }

export default function Activations() {
  return (
    <>
      <Question>A neural network is layers of weighted sums. Why does it need a bent function between them, and why does the exact shape of that bend decide whether it can learn at all?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Each <Term t="neuron">neuron</Term> computes a weighted sum of its inputs, <M>{'z = \\vw\\cdot\\vx + b'}</M>, then passes it through an <Term t="activation">activation function</Term>{' '}
          <M>f</M>. Its output is <M>{'a = f(z)'}</M>. Without <M>f</M>, stacking layers achieves nothing: weighted sums of weighted sums are just one weighted sum (§5 proves it).
        </p>
        <p>
          The activation has a second, quieter job. During training the gradient that flows backwards through a neuron gets multiplied by the slope <M>{"f'(z)"}</M>. Where <M>f</M> is
          flat, that slope is near zero and the learning signal stops. So every activation is really two curves: <M>f</M>, which shapes the output, and <M>{"f'"}</M>, which decides how
          much gradient gets through.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Pick tanh and drag <M>{'\\ca{z}'}</M> to 4. What share of the incoming gradient does the neuron pass back?
          </>
        }
        answer={2}
        why="At z = 4 the tanh curve is almost flat, and a flat curve passes back almost nothing."
        options={['Almost all of it', 'About half', 'Less than 1%']}
        reveal="Use the z = 4 button. The gold slope is 0.0013, so 0.13% gets through. The grey bands mark every z where less than 5% does."
      />
      <CurveFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Name the pieces. <M>{'\\ca{z}'}</M> is the pre-activation (the weighted sum, a single number). <M>{'\\cd{a} = f(\\ca{z})'}</M> is the activation, the neuron’s output.{' '}
          <M>{"\\cc{f'(z)}"}</M> is the <Term t="derivative">derivative</Term> of <M>f</M>: the slope of the green curve at <M>z</M>. Backpropagation applies the <Term t="chain">chain rule</Term>{' '}
          at every neuron:
        </p>
        <MB>{"\\cc{\\frac{\\partial L}{\\partial z}} \\;=\\; \\cc{\\frac{\\partial L}{\\partial a}} \\cdot \\cc{f'(z)}"}</MB>
        <p>
          In words: the gradient of the <Term t="loss">loss</Term> <M>L</M> with respect to <M>z</M> equals the gradient arriving from the layer above, times the slope of <M>f</M> at <M>z</M>.
          If <M>{"f'(z) = 0.01"}</M>, only 1% of the arriving signal reaches the weights below. When <M>{"|f'(z)| < 0.05"}</M> we say the neuron is <em>saturated</em> (an S-curve gone flat) or{' '}
          <em>dead</em> (ReLU on its zero side).
        </p>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13.5, background: 'var(--sheet)', borderRadius: 6, margin: '14px 0' }}>
          <thead>
            <tr style={{ font: '600 11px var(--sans)', color: 'var(--ink-3)', textTransform: 'uppercase', letterSpacing: '0.06em', textAlign: 'left' }}>
              <th style={td}>Name</th>
              <th style={td}>f(z)</th>
              <th style={td}>f′(z)</th>
              <th style={td}>Character</th>
            </tr>
          </thead>
          <tbody>
            {TROWS.map(([n, f, d, c]) => (
              <tr key={n}>
                <td style={{ ...td, fontWeight: 500, whiteSpace: 'nowrap' }}>{n}</td>
                <td style={td} dangerouslySetInnerHTML={{ __html: tex(f) }} />
                <td style={td} dangerouslySetInnerHTML={{ __html: tex(d) }} />
                <td style={{ ...td, fontSize: 12.5, color: 'var(--ink-2)' }}>{c}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          Two new symbols appear in GELU. <M>{'\\Phi(z)'}</M> is the probability that a standard Gaussian (bell-curve) number falls below <M>z</M>; it rises from 0 to 1 like a sigmoid.{' '}
          <M>{'\\varphi(z)'}</M> is the bell curve itself, which is the slope of <M>{'\\Phi'}</M>. So GELU multiplies <M>z</M> by a soft switch that is nearly off for very negative <M>z</M> and
          nearly on for large positive <M>z</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Set each case in Figure 1 and check the readout.</p>
          <ol>
            <li>
              tanh at <M>{'z = 1'}</M>: <M>{'f = \\tanh 1 = 0.762'}</M>. Slope <M>{"f' = 1 - 0.762^2 = 1 - 0.580 = 0.420"}</M>. The neuron passes back 42% of the gradient.
            </li>
            <li>
              Sigmoid at <M>{'z = 2'}</M>: <M>{'\\sigma(2) = 1/(1 + e^{-2}) = 1/1.135 = 0.881'}</M>. Slope <M>{"0.881 \\times 0.119 = 0.105"}</M>: about 10%.
            </li>
            <li>
              ReLU at <M>{'z = -0.5'}</M>: <M>{'f = \\max(0, -0.5) = 0'}</M> and <M>{"f' = 0"}</M>. Nothing passes back, whatever the loss.
            </li>
            <li>
              Ten sigmoid layers in a row, each at its best point <M>{'z = 0'}</M>, multiply the gradient by at most <M>{'0.25^{10} \\approx 9.5\\times10^{-7}'}</M>. That is the{' '}
              <em>vanishing gradient</em>: the first layers barely learn.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the slope formulas come from">
        <p>The sigmoid’s slope can be written using the sigmoid itself, which is why it is cheap to compute during backprop.</p>
        <Steps
          rows={[
            ['\\sigma(z) = (1 + e^{-z})^{-1}', 'Rewrite the fraction as a power so the chain rule applies.'],
            ["\\sigma'(z) = -(1 + e^{-z})^{-2}\\cdot(-e^{-z})", 'Chain rule: the slope of u⁻¹ is −u⁻² times the slope of u, and the slope of u = 1 + e⁻ᶻ is −e⁻ᶻ.'],
            ['= \\dfrac{e^{-z}}{(1 + e^{-z})^2}', 'The two minus signs cancel.'],
            ['= \\dfrac{1}{1 + e^{-z}}\\cdot\\dfrac{e^{-z}}{1 + e^{-z}}', 'Split the squared denominator into two fractions.'],
            ['= \\sigma(z)\\,\\bigl(1 - \\sigma(z)\\bigr)', 'The first fraction is σ(z). The second is (1 + e⁻ᶻ − 1)/(1 + e⁻ᶻ) = 1 − σ(z).'],
          ]}
        />
        <p>
          Two numbers that add to 1 have the largest product when both equal 0.5, giving <M>{'0.5\\times0.5 = 0.25'}</M>. So a sigmoid never passes back more than a quarter of the gradient.
        </p>
        <Deeper title="tanh is a stretched sigmoid">
          <p>
            Check numerically that <M>{'\\tanh z = 2\\sigma(2z) - 1'}</M> (at <M>{'z = 1'}</M>: <M>{'2(0.881) - 1 = 0.762'}</M>). Differentiate with the chain rule, writing{' '}
            <M>{'s = \\sigma(2z)'}</M>:
          </p>
          <Steps
            rows={[
              ["\\tfrac{d}{dz}\\tanh z = 2\\cdot\\sigma'(2z)\\cdot 2 = 4s(1-s)", 'Outer slope σ′ = s(1 − s), inner slope of 2z is 2, times the constant 2.'],
              ['1 - \\tanh^2 z = 1 - (2s-1)^2 = 4s - 4s^2 = 4s(1-s)', 'Expand the square. The two expressions agree, so tanh′ = 1 − tanh².'],
            ]}
          />
          <p>The stretch makes tanh’s peak slope 1 instead of 0.25. That, and outputs centred on 0 rather than always positive, is why it was preferred to the sigmoid in hidden layers before ReLU took over.</p>
        </Deeper>
        <Deeper title="GELU and SiLU: the product rule">
          <p>
            Both are <M>z</M> times a switch. The product rule (slope of <M>{'u\\cdot v'}</M> is <M>{"u'v + uv'"}</M>) gives <M>{"\\tfrac{d}{dz}[z\\,\\Phi(z)] = \\Phi(z) + z\\,\\varphi(z)"}</M> and{' '}
            <M>{"\\tfrac{d}{dz}[z\\,\\sigma(z)] = \\sigma(z) + z\\,\\sigma(z)(1-\\sigma(z))"}</M>. For negative <M>z</M> the second term is negative, which is why both curves dip below zero before
            flattening out.
          </p>
        </Deeper>
      </Section>

      <Section id="batch" no="§5" title="A whole batch at once">
        <p>
          A neuron never sees just one <M>z</M>. Each example in a batch gives it a different <M>z</M>, and early in training these values spread out roughly like a bell curve with mean{' '}
          <M>{'\\ca{\\mu}'}</M> and standard deviation <M>{'\\ca{\\sigma}'}</M> (here <M>{'\\sigma'}</M> means spread, not the sigmoid). The activation reshapes that whole cloud at once.
        </p>
        <p>
          Figure 2 shows it as a machine. Inputs hang below the axis in blue. Each rises to the green curve and moves left to become an output. The thin blue lines cut the inputs into ten
          slices of 10% each, so where those lines bunch together on the output side, the activation is squeezing many different inputs into nearly the same output.
        </p>
      </Section>
      <TransferFigure no="2" />
      <p>
        Try tanh on the <em>Wide</em> preset: the slices pile up at −1 and +1 and almost half the batch is in the grey zone. Then try sigmoid on <em>Healthy</em>. Few inputs are blocked, yet
        the average slope is only about 0.21, the 0.25 ceiling at work.
      </p>
      <Section id="dead" no="§6" title="Dead ReLUs">
        <p>For ReLU the share of blocked gradients has an exact formula, because the slope is zero precisely when <M>z</M> is negative.</p>
        <Steps
          rows={[
            ["P\\bigl(f'(z) = 0\\bigr) = P(z < 0)", 'ReLU’s slope is 0 exactly when z < 0.'],
            ['= P\\!\\left(\\dfrac{z - \\mu}{\\sigma} < \\dfrac{-\\mu}{\\sigma}\\right)', 'Subtract μ from both sides, then divide by σ. σ is positive, so the inequality keeps its direction.'],
            ['= \\Phi\\!\\left(-\\mu/\\sigma\\right)', '(z − μ)/σ is a standard Gaussian, and Φ gives the probability that it lies below a value.'],
          ]}
        />
        <p>
          At <M>{'\\mu = 0'}</M> that is <M>{'\\Phi(0) = 0.5'}</M>: half the batch. Select ReLU in Figure 2 and press <em>Dead unit</em> (<M>{'\\mu = -3,\\ \\sigma = 1'}</M>):{' '}
          <M>{'\\Phi(3) = 0.9987'}</M>, so 99.9% of examples send back nothing.
        </p>
        <p>
          That is a <strong>dead ReLU</strong>. If <M>z</M> is negative for every example, the gradients of the neuron’s weights and bias are all exactly zero, so gradient descent never
          changes them while that lasts. In the first hidden layer, where the inputs are fixed, the neuron is then dead for good. Deeper in the network it can revive only if earlier layers change its inputs. The usual cause is one oversized update (a <Term t="lr">learning rate</Term> too large) that shoves the bias far
          negative.
        </p>
        <p>
          Leaky ReLU keeps a small slope <M>{'\\alpha'}</M> where <M>z</M> is negative, so it cannot die. GELU and SiLU keep a small nonzero slope for moderately negative <M>z</M>, which helps, but they also go flat far
          to the left: try them on <em>Dead unit</em> too.
        </p>
      </Section>

      <Section id="bend" no="§7" title="Why the bend makes curved boundaries">
        <p>Here is the claim from §1. Stack two layers with no activation, where each layer multiplies by a weight <Term t="matrix">matrix</Term> and adds a bias vector:</p>
        <Steps
          rows={[
            ['\\mathbf h = W_1\\vx + \\mathbf b_1', 'First layer: one weighted sum per hidden unit.'],
            ['y = W_2\\mathbf h + b_2', 'Second layer acts on the hidden values.'],
            ['= W_2(W_1\\vx + \\mathbf b_1) + b_2', 'Substitute h.'],
            ['= (W_2W_1)\\,\\vx + (W_2\\mathbf b_1 + b_2)', 'Multiply out. W₂W₁ is a single matrix and W₂b₁ + b₂ a single number: one linear layer.'],
          ]}
        />
        <p>
          However many linear layers you stack, the set of inputs where <M>{'y = 0'}</M> (the <Term t="boundary">decision boundary</Term>) stays a straight line, or a flat plane in more
          dimensions. Put <M>f</M> between the layers and the third row becomes <M>{'W_2\\,f(W_1\\vx + \\mathbf b_1)'}</M>, which cannot be multiplied out.
        </p>
        <p>
          Figure 3 has two hidden units, <M>{'h_1 = \\varphi(x_1 + x_2)'}</M> and <M>{'h_2 = \\varphi(x_2 - x_1)'}</M>, and output <M>{'g = h_1 + h_2 + \\ca{c}'}</M>. The slider{' '}
          <M>{'\\ca{t}'}</M> blends each unit from linear to fully bent: <M>{'\\varphi(z) = (1-\\ca{t})\\,z + \\ca{t}\\,f(z)'}</M>.
        </p>
      </Section>
      <BendFigure no="3" />
      <Worked title="Worked example: one point changes sides">
        <p style={{ margin: 0 }}>
          Reset Figure 3 (ReLU, <M>{'c = -1.2'}</M>, point <M>{'(1, 0.5)'}</M>).
        </p>
        <ol>
          <li>
            Full ReLU (<M>{'t = 1'}</M>): <M>{'z_1 = 1.5,\\ h_1 = 1.5'}</M>; <M>{'z_2 = -0.5,\\ h_2 = 0'}</M>. So <M>{'g = 1.5 + 0 - 1.2 = 0.3 > 0'}</M>: red.
          </li>
          <li>
            Linear (<M>{'t = 0'}</M>): <M>{'h_2 = -0.5'}</M> now counts. <M>{'g = 1.5 - 0.5 - 1.2 = -0.2 < 0'}</M>: blue.
          </li>
        </ol>
        <p style={{ margin: 0 }}>
          ReLU threw away unit 2’s negative evidence, which flipped the point. The boundary is built from straight pieces that bend only where a unit switches on or off (the violet lines). A
          large network has thousands of such hinges, enough pieces to trace almost any curve.
        </p>
      </Worked>

      <Section id="ml" no="§8" title="Where this appears in ML">
        <InML>
          <p>
            <strong>ReLU</strong> is the default in convolutional networks: one comparison per neuron, and a slope of exactly 1 for active units, so an active unit passes its gradient back at full strength.
          </p>
          <p>
            <strong>GELU</strong> sits inside the feed-forward block of BERT and GPT-style transformers, and <strong>SiLU</strong> inside the SwiGLU blocks of LLaMA-style language models. Their
            main attraction is slightly better measured accuracy, at the cost of a few more operations. Why they help is not settled.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Sigmoid and tanh</strong> survive where a bounded output is the point: probabilities at a binary output, and the gates of LSTMs that decide how much to remember (0 to 1).
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§9" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting the activation.</strong> Stacking linear layers without <M>f</M> between them gives a deep-looking model that is exactly one linear layer (§7).
            </>,
            <>
              <strong>Sigmoid in deep hidden layers.</strong> Its slope never exceeds 0.25, so each layer’s activation alone shrinks the gradient by at least 4×. Use ReLU, GELU or SiLU inside the network.
            </>,
            <>
              <strong>Ignoring dead units.</strong> A ReLU unit that outputs 0 for every example gets no gradient, so it cannot repair itself. If many units are always zero, lower the learning rate or use leaky ReLU.
            </>,
            <>
              <strong>Confusing hidden and output activations.</strong> The output activation is chosen by the task (sigmoid for a probability, nothing for regression). A ReLU on a regression
              output cannot predict negative values.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§10" title="Check your understanding">
        <NumQ
          id="sig0"
          prompt={
            <>
              What is the slope of the sigmoid at <M>{'z = 0'}</M>?
            </>
          }
          answer={0.25}
          tol={0.01}
          hint="σ(0) = 1/(1 + e⁰) = 0.5. Then use σ′ = σ(1 − σ)."
          solution={<M>{'\\sigma(0)(1-\\sigma(0)) = 0.5\\times0.5 = 0.25'}</M>}
        />
        <NumQ
          id="tanh2"
          prompt={
            <>
              A tanh neuron receives <M>{'z = 2'}</M>. What is <M>{"f'(2)"}</M>? Give three decimals.
            </>
          }
          answer={0.0707}
          tol={0.02}
          hint="tanh 2 ≈ 0.964. Then compute 1 − tanh² 2."
          solution={
            <>
              <M>{'1 - 0.964^2 = 1 - 0.929 = 0.071'}</M>: only about 7% of the gradient passes back.
            </>
          }
        />
        <MCQ
          id="linear-stack"
          prompt="A model is five linear layers stacked with no activation between them. Can it learn XOR (opposite corners of a square share a class)?"
          choices={[
            { t: 'Yes, five layers give it enough capacity', why: 'Depth only helps with nonlinearity. Five linear layers multiply out to one matrix, which still draws a single straight boundary.' },
            { t: 'No, it is equivalent to one linear layer', ok: true, why: 'W₅W₄W₃W₂W₁ is one matrix. One straight line cannot separate one pair of opposite corners from the other pair.' },
            { t: 'Only if the layers are wide enough', why: 'Width does not help either: the product of any number of matrices, of any size, is still a linear map.' },
          ]}
        />
        <MCQ
          id="dead"
          prompt="A ReLU neuron has bias b = −10, and w·x lies between −2 and 2 for every training example. What happens during training?"
          choices={[
            { t: 'The bias increases until the neuron activates', why: 'The bias gradient is ∂L/∂a · f′(z), and f′(z) = 0 for every example, so the bias gradient is zero too.' },
            { t: 'Nothing: every gradient for it is zero', ok: true, why: 'z = w·x − 10 ≤ −8 for every example. ReLU’s slope is 0 there, so the weights and the bias receive zero gradient: a dead ReLU.' },
            { t: 'Its weights shrink towards zero', why: 'Shrinking would need a nonzero gradient (or weight decay, which is a separate mechanism). The loss gradient for these weights is exactly zero.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        One neuron loses gradient when its <M>z</M> lands in a flat region. In a deep network these slopes multiply across dozens of layers. Initialization is about choosing starting weights
        that keep every layer’s <M>z</M> in the useful range.
      </Callout>
    </>
  )
}
