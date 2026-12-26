import { useState, type CSSProperties, type ReactNode } from 'react'
import { BASE2, dfLam, fLam, flowFwd, logpx2, polyArea, probit, sFn, type Map1 } from '../math/flows'
import { normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const lbl = (c: string, size = 13): CSSProperties => ({ font: `italic 600 ${size}px var(--serif)`, fill: c })
const small: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const NS = 10
/** Boundaries of 10 equal-probability strips of the standard normal (outer ones clipped). */
const QB = [-3.6, ...Array.from({ length: NS - 1 }, (_, i) => probit((i + 1) / NS)), 3.6]
const zs = (a: number, b: number, n = 36) => Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n)

const PRESETS: Record<string, Partial<Map1>> = {
  'Shift and scale': { a: 2, b: 1, nonlin: false },
  Pinch: { a: 1.2, b: 0.3, alpha: -0.6, c: 0.6, nonlin: true },
  Split: { a: 1.4, b: 0, alpha: 3, c: 0, nonlin: true },
}

/* ---------- Figure 1: a density pushed through a 1D map ---------- */
export function DensityFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('flows-fig1', { a: 1.4, b: 0, alpha: 3, c: 0, nonlin: true, z0: 0.5, lam: 1 })
  const [playing, setPlaying] = useState(false)
  const p: Map1 = st
  const lam = st.lam
  const F = (z: number) => fLam(p, lam, z)
  const dF = (z: number) => dfLam(p, lam, z)
  const pxAt = (z: number) => normalPdf(z) / Math.abs(dF(z))
  useLoop(
    () =>
      set((s) => {
        const l = Math.min(1, s.lam + 1 / 80)
        if (l >= 1) setPlaying(false)
        return { ...s, lam: +l.toFixed(4) }
      }),
    playing,
    40,
  )
  const z0 = st.z0
  const x0 = F(z0)
  const pz0 = normalPdf(z0)
  const st0 = 1 / Math.abs(dF(z0))
  const band = (i: number, c: string) => `color-mix(in oklab, ${c} ${i % 2 ? 12 : 30}%, transparent)`
  return (
    <Figure
      no={no}
      title="Pushing a bell curve through a map: probability is moved, never made"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.nonlin ? 'n' : 'a'} label="Map" options={[{ v: 'a', l: 'Affine' }, { v: 'n', l: 'Affine, then tanh' }]} onChange={(v) => set((s) => ({ ...s, nonlin: v === 'n' }))} />
          <Slider label="a\ \text{(stretch)}" value={st.a} min={0.3} max={3} step={0.05} color="var(--ca)" onChange={(a) => set((s) => ({ ...s, a }))} />
          <Slider label="b\ \text{(shift)}" value={st.b} min={-2} max={2} step={0.05} color="var(--ca)" onChange={(b) => set((s) => ({ ...s, b }))} />
          {st.nonlin && (
            <>
              <Slider label="\alpha\ \text{(bend strength)}" value={st.alpha} min={-0.9} max={3} step={0.05} color="var(--ca)" onChange={(alpha) => set((s) => ({ ...s, alpha }))} />
              <Slider label="c\ \text{(where it bends)}" value={st.c} min={-2} max={2} step={0.05} color="var(--ca)" onChange={(c) => set((s) => ({ ...s, c }))} />
            </>
          )}
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\cd{p_x(${fmt(x0)})} = \\ce{p_z(${fmt(z0)})}\\cdot\\cc{\\left|\\tfrac{dz}{dx}\\right|} = \\ce{${fmt(pz0, 3)}}\\times\\cc{${fmt(st0, 3)}} = \\cd{${fmt(pz0 * st0, 3)}}`, true),
            }}
          />
          <Readout
            rows={[
              [<>Output <M>{'x = f(z)'}</M></>, fmt(x0, 3)],
              [<Key c="cc" name="Local stretch">{"f'(z) = dx/dz"}</Key>, fmt(dF(z0), 3)],
            ]}
          />
          <div className="hint">Each shaded strip holds exactly 10% of the probability, before and after. Narrow strips must be tall.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && st.lam >= 1 && set((s) => ({ ...s, lam: 0 })), setPlaying(v))} onReset={() => (setPlaying(false), set((s) => ({ ...s, lam: 0 })))} counter={`flow ${Math.round(lam * 100)}%`} />
          <div style={{ width: 170 }}>
            <Slider label="\lambda\ \text{(progress)}" value={lam} min={0} max={1} step={0.01} color="var(--ce)" onChange={(l) => (setPlaying(false), set((s) => ({ ...s, lam: l })))} />
          </div>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRESETS[k], lam: 1 }))} />
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14, alignItems: 'start' }}>
        <Plot dom={[-3.5, 3.5, -6, 6]} aspect={0.95} maxH={420} label="The map from z to x with equal-probability strips" xlabel="input z" ylabel="x" grid={false}>
          {(s) => (
            <>
              {QB.slice(0, -1).map((q, i) => (
                <g key={i}>
                  <rect x={s.x(Math.max(-3.5, q))} y={s.y(-5.66)} width={s.x(Math.min(3.5, QB[i + 1])) - s.x(Math.max(-3.5, q))} height={s.y(-6) - s.y(-5.66)} fill={band(i, 'var(--ce)')} />
                  <rect x={s.x(-3.5)} y={s.y(Math.min(6, F(QB[i + 1])))} width={s.x(-3.22) - s.x(-3.5)} height={Math.max(0, s.y(Math.max(-6, F(q))) - s.y(Math.min(6, F(QB[i + 1]))))} fill={band(i, 'var(--cd)')} />
                </g>
              ))}
              {QB.slice(1, -1).map((q) => (
                <path key={q} d={`M${s.x(q)} ${s.y(-5.66)}L${s.x(q)} ${s.y(F(q))}L${s.x(-3.22)} ${s.y(F(q))}`} fill="none" stroke="var(--ink-4)" strokeWidth={0.8} />
              ))}
              <path d={pathOf(s, zs(-3.5, 3.5, 200).map((z) => [z, F(z)]))} fill="none" stroke="var(--ca)" strokeWidth={2.2} />
              <line x1={s.x(z0 - 0.6)} x2={s.x(z0 + 0.6)} y1={s.y(x0 - 0.6 * dF(z0))} y2={s.y(x0 + 0.6 * dF(z0))} stroke="var(--cc)" strokeWidth={2} strokeLinecap="round" />
              <text x={s.x(2.2)} y={s.y(F(2.2)) + 18} style={lbl('var(--ca)')}>
                f
              </text>
              <text x={s.x(-3.1)} y={s.y(5.5)} style={small}>
                x strips
              </text>
              <text x={s.x(3.4)} y={s.y(-5.35)} textAnchor="end" style={small}>
                z strips
              </text>
              <Handle s={s} x={z0} y={x0} color="var(--ca)" label="Probe point on the map" onMove={(x) => set((q) => ({ ...q, z0: Math.round(Math.max(-3, Math.min(3, x)) * 20) / 20 }))} />
            </>
          )}
        </Plot>
        <div>
          <Plot dom={[-6, 6, 0, 0.9]} aspect={1.6} maxH={260} label="Base density and transformed density" xlabel="x" grid={false}>
            {(s) => (
              <>
                {QB.slice(0, -1).map((q, i) => {
                  const seg = zs(q, QB[i + 1]).map((z) => [F(z), pxAt(z)])
                  return <path key={i} d={pathOf(s, [[F(q), 0], ...seg, [F(QB[i + 1]), 0]]) + 'Z'} fill={band(i, 'var(--cd)')} stroke="none" />
                })}
                <path d={pathOf(s, zs(-6, 6, 240).map((x) => [x, normalPdf(x)]))} fill="none" stroke="var(--ce)" strokeWidth={1.2} strokeDasharray="4 4" />
                <path d={pathOf(s, zs(-3.6, 3.6, 300).map((z) => [F(z), pxAt(z)]))} fill="none" stroke="var(--cd)" strokeWidth={2} />
                <line x1={s.x(x0)} x2={s.x(x0)} y1={s.y(0)} y2={s.y(pxAt(z0))} stroke="var(--ink-3)" strokeDasharray="3 3" />
                <circle cx={s.x(x0)} cy={s.y(Math.min(0.88, pxAt(z0)))} r={4.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
                <text x={s.x(-5.8)} y={s.y(0.8)} style={lbl('var(--cd)')}>
                  density of x
                </text>
                <text x={s.x(0.25)} y={s.y(normalPdf(0)) - 6} style={lbl('var(--ce)', 12)}>
                  density of z
                </text>
              </>
            )}
          </Plot>
          <Plot dom={[-6, 6, 0, 3]} aspect={3.6} maxH={130} label="Stretch factor dz/dx" xlabel="x" grid={false}>
            {(s) => (
              <>
                <line x1={s.x(-6)} x2={s.x(6)} y1={s.y(1)} y2={s.y(1)} stroke="var(--ink-4)" strokeDasharray="3 4" />
                <path d={pathOf(s, zs(-3.6, 3.6, 300).map((z) => [F(z), 1 / Math.abs(dF(z))]))} fill="none" stroke="var(--cc)" strokeWidth={1.8} />
                <circle cx={s.x(x0)} cy={s.y(Math.min(2.95, st0))} r={4} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.5} />
                <text x={s.x(-5.8)} y={s.y(2.55)} style={lbl('var(--cc)', 12)}>
                  |dz/dx|
                </text>
                <text x={s.x(5.9)} y={s.y(1) - 4} textAnchor="end" style={small}>
                  1: no stretch
                </text>
              </>
            )}
          </Plot>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: an affine coupling layer in the plane ---------- */
function square(c: number[], h: number) {
  const pts: number[][] = []
  const corners = [
    [c[0] - h, c[1] - h],
    [c[0] + h, c[1] - h],
    [c[0] + h, c[1] + h],
    [c[0] - h, c[1] + h],
  ]
  for (let k = 0; k < 4; k++) {
    const [a, b] = [corners[k], corners[(k + 1) % 4]]
    for (let i = 0; i < 16; i++) pts.push([a[0] + ((b[0] - a[0]) * i) / 16, a[1] + ((b[1] - a[1]) * i) / 16])
  }
  return pts
}
const ptColor = (z1: number) => `color-mix(in oklab, var(--ca) ${Math.round(Math.max(0, Math.min(1, (z1 + 2.2) / 4.4)) * 100)}%, var(--cb))`

export function CouplingFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('flows-fig2', { S: 0.8, T: 0.6, n: 1, probe: [0.6, 0.4], lam: 1 })
  const [playing, setPlaying] = useState(false)
  useLoop(
    () =>
      set((s) => {
        const l = Math.min(1, s.lam + 1 / 80)
        if (l >= 1) setPlaying(false)
        return { ...s, lam: +l.toFixed(4) }
      }),
    playing,
    40,
  )
  const S = st.S * st.lam
  const T = st.T * st.lam
  const fwd = (z: number[]) => flowFwd(S, T, st.n, z).x
  const pr = flowFwd(S, T, st.n, st.probe)
  const H = 0.25
  const sq = square(st.probe, H)
  const img = sq.map(fwd)
  const ratio = Math.abs(polyArea(img)) / (4 * H * H)
  const lpz = -Math.log(2 * Math.PI) - 0.5 * (st.probe[0] ** 2 + st.probe[1] ** 2)
  const [z1, z2] = st.probe
  const s1 = sFn(S, z1)
  const j21 = z2 * Math.exp(s1) * S * (1 - Math.tanh(z1) ** 2) + T * z1
  const lines: { pts: number[][]; axis: boolean }[] = []
  for (let u = -3; u <= 3.001; u += 0.5) {
    lines.push({ pts: zs(-3, 3, 48).map((v) => [u, v]), axis: Math.abs(u) < 1e-9 })
    lines.push({ pts: zs(-3, 3, 48).map((v) => [v, u]), axis: Math.abs(u) < 1e-9 })
  }
  const heatKey = `${S.toFixed(3)},${T.toFixed(3)},${st.n}`
  const grid = (s: Scale, map: (p: number[]) => number[]) =>
    lines.map((l, i) => <path key={i} d={pathOf(s, l.pts.map(map))} fill="none" stroke="var(--ink-3)" strokeOpacity={l.axis ? 0.6 : 0.22} strokeWidth={0.8} />)
  return (
    <Figure
      no={no}
      title="An affine coupling layer: one coordinate passes through, the other is scaled and shifted"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="S \text{ (scale strength)}" value={st.S} min={-1.5} max={1.5} step={0.05} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, S: v }))} />
          <Slider label="T \text{ (shift strength)}" value={st.T} min={-1.5} max={1.5} step={0.05} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, T: v }))} />
          {st.n === 1 && (
            <div
              className="live"
              dangerouslySetInnerHTML={{
                __html: tex(`J = \\begin{pmatrix} 1 & 0 \\\\ ${fmt(j21)} & \\cc{${fmt(Math.exp(s1), 3)}} \\end{pmatrix},\\quad \\det J = 1\\cdot\\cc{${fmt(Math.exp(s1), 3)}} - 0 = e^{s(z_1)}`, true),
              }}
            />
          )}
          <Readout
            rows={[
              ...pr.logdets.map((l, k) => [<>Log volume change, layer {k + 1} <M>{`\\log|\\det J_${k + 1}| = s_${k + 1}`}</M></>, fmt(l, 3)] as [ReactNode, ReactNode]),
              [<Key c="cc" name="Log volume change, total">{'\\textstyle\\sum_k \\log|\\det J_k|'}</Key>, fmt(pr.logdet, 3)],
              [<>Volume change, total <M>{'e^{\\sum}'}</M></>, fmt(Math.exp(pr.logdet), 3)],
              ['Measured area ratio', fmt(ratio, 3)],
            ]}
          />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\cd{\\log p_x(\\mathbf x)} = \\ce{\\log p_z(\\mathbf z)} - \\cc{\\textstyle\\sum_k s_k} = ${fmt(lpz, 3)} - ${fmt(pr.logdet, 3)} = \\cd{${fmt(lpz - pr.logdet, 3)}}`, true),
            }}
          />
        </>
      }
      foot={
        <>
          <Seg value={st.n} label="Layers" options={[1, 2, 4].map((n) => ({ v: n, l: n === 1 ? '1 layer' : `${n} layers, alternating` }))} onChange={(n) => set((s) => ({ ...s, n }))} />
          <PlayBar playing={playing} onPlay={(v) => (v && st.lam >= 1 && set((s) => ({ ...s, lam: 0 })), setPlaying(v))} onReset={() => (setPlaying(false), set((s) => ({ ...s, lam: 0 })))} counter={`flow ${Math.round(st.lam * 100)}%`} />
          <div style={{ width: 170 }}>
            <Slider label="\lambda\ \text{(progress)}" value={st.lam} min={0} max={1} step={0.01} color="var(--ce)" onChange={(l) => (setPlaying(false), set((s) => ({ ...s, lam: l })))} />
          </div>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 14, alignItems: 'center' }}>
        <div>
          <Plot dom={[-3.2, 3.2, -3.2, 3.2]} equal maxH={360} label="Base space z with samples and a probe square" xlabel="z₁" ylabel="z₂" grid={false} heat={{ key: 'base', f: (x, y) => Math.sqrt(Math.exp(-0.5 * (x * x + y * y))), colors: ['--paper', '--ce'], alpha: 0.35 }}>
            {(s) => (
              <>
                {grid(s, (p) => p)}
                {BASE2.map((p, i) => (
                  <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={2.2} fill={ptColor(p[0])} fillOpacity={0.8} />
                ))}
                <path d={pathOf(s, sq) + 'Z'} fill="color-mix(in oklab, var(--cc) 22%, transparent)" stroke="var(--cc)" strokeWidth={1.6} />
                <Handle s={s} x={st.probe[0]} y={st.probe[1]} color="var(--cc)" r={5} shape="square" label="Probe square" onMove={(x, y) => set((q) => ({ ...q, probe: [Math.round(x * 20) / 20, Math.round(y * 20) / 20] }))} />
              </>
            )}
          </Plot>
          <div className="hint" style={{ textAlign: 'center' }}>
            Before: <M>{'\\mathbf z \\sim N(0, I)'}</M>
          </div>
        </div>
        <div>
          <Plot
            dom={[-4.5, 4.5, -4.5, 4.5]}
            equal
            maxH={360}
            label="Transformed space x with the deformed grid, samples and density"
            xlabel="x₁"
            ylabel="x₂"
            grid={false}
            heat={{ key: heatKey, f: (x, y) => Math.sqrt(Math.min(1, Math.exp(logpx2(S, T, st.n, [x, y])) / 0.16)), colors: ['--paper', '--cd'], alpha: 0.42 }}
          >
            {(s) => (
              <>
                {grid(s, fwd)}
                {BASE2.map((p, i) => {
                  const x = fwd(p)
                  return <circle key={i} cx={s.x(x[0])} cy={s.y(x[1])} r={2.2} fill={ptColor(p[0])} fillOpacity={0.8} />
                })}
                <path d={pathOf(s, img) + 'Z'} fill="color-mix(in oklab, var(--cc) 22%, transparent)" stroke="var(--cc)" strokeWidth={1.6} />
              </>
            )}
          </Plot>
          <div className="hint" style={{ textAlign: 'center' }}>
            After: shading is the exact density <M>{'p_x'}</M> from the change of variables
          </div>
        </div>
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <DensityFigure />
    <CouplingFigure />
  </>
)

export default function Flows() {
  return (
    <>
      <Question>If you push a simple bell curve through a function, what shape comes out, and can you compute its exact height (the probability density) at any point?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Think of probability as a fixed amount of sand spread along a line. A function <M>f</M> moves every grain from position <M>z</M> to position <M>{'x = f(z)'}</M>. No sand is
          created or destroyed. Where <M>f</M> stretches the line, the sand spreads thin and the density drops. Where it squeezes, the sand piles up.
        </p>
        <p>
          A <em>normalizing flow</em> builds a complicated distribution exactly this way: start from a simple base density (a standard normal), push it through a chain of invertible
          maps, and keep track of how much each map stretches. That bookkeeping gives the exact likelihood of any data point, something a GAN never has and a VAE only bounds.
        </p>
      </Section>

      <Predict
        prompt="Choose the Split preset. Near the middle, the map is very steep (it stretches the line a lot). What happens to the density there?"
        answer={1}
        why="The same amount of probability is spread over a wider stretch, so it gets thinner there. What leaves the middle piles up on both sides."
        options={['It rises into a peak', 'It drops, leaving two humps', 'It stays the same']}
        reveal="Press Play to watch the flow grow from the identity map (λ = 0) to the full map (λ = 1), and follow one shaded strip."
      />
      <DensityFigure no="1" />
      <p>
        Each shaded strip contains 10% of the probability. Underneath, in violet, the strips of the base are equal-probability slices of <M>{'N(0,1)'}</M>. The map carries each slice
        to a new interval, shown in green on the left edge.
      </p>
      <p>
        Where the red curve is steep, a slice becomes wide, so its strip in the density panel must be short to keep its area. The
        gold panel shows <M>{'|dz/dx|'}</M>, which is one divided by that stretch, so it dips wherever the map is steep.
      </p>

      <Section id="math" no="§2" title="The change-of-variables formula">
        <p>
          Let <M>{'z \\sim p_z'}</M> be the base variable and <M>{'x = f(z)'}</M> with <M>f</M> invertible (every <M>x</M> comes from exactly one <M>z</M>, which we write{' '}
          <M>{'z = f^{-1}(x)'}</M>). The density of <M>x</M> is
        </p>
        <MB>{'\\cd{p_x(x)} = \\ce{p_z(z)}\\,\\cc{\\left|\\frac{dz}{dx}\\right|} = \\frac{\\ce{p_z(z)}}{\\cc{|f\'(z)|}}, \\qquad z = f^{-1}(x)'}</MB>
        <p>
          Read aloud: "the new density at <M>x</M> is the old density at the point that maps there, divided by how much the map stretches at that point". <M>{"f'(z) = dx/dz"}</M> is
          the <Term t="derivative">derivative</Term> of the map. Models work with logs, where the division becomes a subtraction:
        </p>
        <MB>{'\\log \\cd{p_x(x)} = \\log \\ce{p_z(f^{-1}(x))} - \\log \\cc{|f\'(z)|}'}</MB>
        <p>
          Our map is an affine step followed by a monotone nonlinearity: <M>{'u = \\ca{a}z + \\ca{b}'}</M>, then <M>{'x = u + \\ca{\\alpha}\\tanh(u - \\ca{c})'}</M>. With{' '}
          <M>{'\\ca{a} > 0'}</M> and <M>{'\\ca{\\alpha} > -1'}</M> it always increases, so it is invertible. Its slope, by the <Term t="chain">chain rule</Term>, is{' '}
          <M>{'f\'(z) = \\ca{a}\\,\\big(1 + \\ca{\\alpha}\\,\\mathrm{sech}^2(u - \\ca{c})\\big)'}</M>, largest near <M>{'u = c'}</M> when <M>{'\\alpha > 0'}</M>: that is the steep part
          that splits the density in two.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Choose the "Shift and scale" preset: <M>{'x = 2z + 1'}</M>. Drag the probe to <M>{'z = 0.5'}</M>.
          </p>
          <ol>
            <li>
              Where it lands: <M>{'x = 2(0.5) + 1 = 2'}</M>.
            </li>
            <li>
              Base density there: <M>{'p_z(0.5) = \\tfrac{1}{\\sqrt{2\\pi}}e^{-0.125} = 0.399 \\times 0.882 = 0.352'}</M>.
            </li>
            <li>
              Stretch: <M>{"f'(z) = 2"}</M> everywhere, so <M>{'|dz/dx| = 0.5'}</M>.
            </li>
            <li>
              New density: <M>{'p_x(2) = 0.352 \\times 0.5 = 0.176'}</M>. The whole bell is twice as wide and half as tall: it is <M>{'N(1, 2^2)'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>The live box in Figure 1 shows the same three numbers.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the formula holds">
        <p>
          Use the cumulative distribution <M>{'F(x) = P(\\text{outcome} \\le x)'}</M>, whose derivative is the density. Assume first that <M>f</M> is increasing.
        </p>
        <Steps
          rows={[
            ['F_x(x) = P(f(z) \\le x)', 'Definition of the cumulative distribution of x = f(z).'],
            ['= P(z \\le f^{-1}(x)) = F_z(f^{-1}(x))', 'An increasing f preserves order, so f(z) ≤ x exactly when z ≤ f⁻¹(x).'],
            ['p_x(x) = \\frac{d}{dx}F_z(f^{-1}(x)) = p_z(f^{-1}(x))\\,\\frac{d f^{-1}}{dx}', 'Differentiate both sides; chain rule on the right.'],
            ["\\frac{d f^{-1}}{dx} = \\frac{dz}{dx} = \\frac{1}{f'(z)}", 'Inverse-function rule: if x changes f′(z) times as fast as z, then z changes 1/f′(z) times as fast as x.'],
            ["p_x(x) = \\frac{p_z(z)}{|f'(z)|}", 'For a decreasing f the inequality in row 2 flips, giving a minus sign that the absolute value absorbs. Densities are never negative.'],
          ]}
        />
        <Deeper title="The same idea with sand: conservation in a thin strip">
          <p>
            The probability in a thin strip of width <M>{'dz'}</M> is about <M>{'p_z(z)\\,dz'}</M>. The map sends it to a strip of width <M>{'dx = |f\'(z)|\\,dz'}</M> holding the same
            probability, so <M>{'p_x(x)\\,|dx| = p_z(z)\\,|dz|'}</M>. Divide by <M>{'|dx|'}</M> and you have the formula again. The shaded strips of Figure 1 are exactly this
            argument, drawn ten times.
          </p>
        </Deeper>
      </Section>

      <Section id="coupling" no="§5" title="Two dimensions and coupling layers">
        <p>
          In <M>D</M> dimensions the stretch factor becomes the absolute <em>determinant</em> of the Jacobian <M>{'J = \\partial \\mathbf x/\\partial \\mathbf z'}</M>, the matrix of all
          partial derivatives. The determinant measures how the map scales small areas (or volumes):
        </p>
        <MB>{'\\log \\cd{p_x(\\mathbf x)} = \\log \\ce{p_z(\\mathbf z)} - \\log \\cc{|\\det J(\\mathbf z)|}'}</MB>
        <p>
          A general determinant costs about <M>{'D^3'}</M> operations, hopeless for a million-pixel image, and a general network is not invertible. The <em>affine coupling layer</em>{' '}
          avoids both problems. Split the input in two halves. Keep one half, and use it to scale and shift the other:
        </p>
        <MB>{'x_1 = z_1, \\qquad x_2 = z_2\\, e^{\\ca{s}(z_1)} + \\ca{t}(z_1)'}</MB>
        <p>
          Read aloud: "the first coordinate passes through untouched; the second is multiplied by e to the power s and shifted by t, where s and t are computed from the first". Here{' '}
          <M>{'\\ca{s}(z_1) = \\ca{S}\\tanh z_1'}</M> and <M>{'\\ca{t}(z_1) = \\ca{T}(z_1^2 - 1)/2'}</M>; in real flows <M>s</M> and <M>t</M> are neural networks.
        </p>
        <Steps
          rows={[
            ['\\frac{\\partial x_1}{\\partial z_1} = 1, \\quad \\frac{\\partial x_1}{\\partial z_2} = 0', 'x₁ is just z₁: top row of J is (1, 0).'],
            ['\\frac{\\partial x_2}{\\partial z_2} = e^{s(z_1)}', 's and t do not depend on z₂, so x₂ is a straight line in z₂ with slope e^s.'],
            ['J = \\begin{pmatrix} 1 & 0 \\\\ \\ast & e^{s(z_1)} \\end{pmatrix} \\;\\Rightarrow\\; \\det J = e^{s(z_1)}', 'Triangular matrix: the determinant is the product of the diagonal. The messy entry ∗ never matters.'],
            ['\\log|\\det J| = s(z_1)', 'The log-determinant is just the scale network\u2019s output. Free to compute.'],
            ['z_2 = \\big(x_2 - t(x_1)\\big)\\,e^{-s(x_1)}, \\quad z_1 = x_1', 'The inverse needs only s and t evaluated forward, never their inverses. Any network works.'],
          ]}
        />
        <Predict prompt="In Figure 2, move the probe square to the right (z₁ > 0) with S > 0. Will its image be bigger or smaller than the original?" answer={0} why="This layer stretches one side of the square by e to the power of a number called the log-scale. With S and z₁ both positive that number is above 0, so the stretch is more than 1." options={['Bigger', 'Smaller', 'Same size']} reveal="Compare the 'Measured area ratio' with e^Σ: the area really scales by |det J|." />
        <CouplingFigure no="2" />
        <p>
          The colours tag each sample by its original <M>{'z_1'}</M>, so you can see that vertical lines stay vertical: the layer only slides and stretches points up and down. With one
          layer, <M>{'x_1'}</M> never changes. That is why flows <em>alternate</em>: the next layer keeps <M>{'x_2'}</M> and transforms <M>{'x_1'}</M>. Choose 2 or 4 layers to see the
          shapes this composition can make.
        </p>
        <p>Composing layers multiplies Jacobians, so determinants multiply and log-determinants add:</p>
        <MB>{'\\log \\cd{p_x(\\mathbf x)} = \\log \\ce{p_z(\\mathbf z)} - \\sum_{k=1}^{K} \\cc{\\log|\\det J_k|}'}</MB>
        <p>
          Read aloud: "the log-likelihood of a data point is the base log-density of where it came from, minus the total log-stretch along the way". Training a flow is plain maximum
          likelihood: run each data point backwards to <M>{'\\mathbf z'}</M>, evaluate this sum, and do gradient ascent on it.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Exact-likelihood image models.</strong> RealNVP and Glow stack dozens of coupling layers over image pixels. They can report an exact log-density for any image and
            map images to and from a Gaussian in one pass each way.
          </p>
          <p>
            <strong>Better posteriors.</strong> A flow on top of a VAE's Gaussian encoder bends that cloud into a more realistic shape, tightening the ELBO.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Continuous flows and flow matching.</strong> Make the steps infinitesimally small and the chain of maps becomes a differential equation that moves points smoothly, like
            the λ animation. Modern image generators such as Stable Diffusion 3 are trained this way (rectified flow), and the idea sits very close to diffusion.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting the Jacobian.</strong> Writing <M>{'p_x(x) = p_z(f^{-1}(x))'}</M> gives a curve that does not integrate to 1. The stretch factor is what keeps the total
              probability fixed.
            </>,
            <>
              <strong>Multiplying where you should divide.</strong> The density is divided by <M>{"|f'(z)| = |dx/dz|"}</M>, equivalently multiplied by <M>{'|dz/dx|'}</M>. Stretching
              (large <M>{"f'"}</M>) must lower the density.
            </>,
            <>
              <strong>Using a non-invertible map.</strong> ReLU sends every negative number to 0, so many <M>z</M> share one <M>x</M> and the formula breaks. Flow layers must be one-to-one.
            </>,
            <>
              <strong>Never alternating.</strong> Stacking coupling layers that all keep the same half leaves that half untouched forever. Alternate or permute the halves between layers.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="affine3"
          prompt={
            <>
              <M>{'z \\sim N(0, 1)'}</M> and <M>{'x = 3z + 1'}</M>. What is <M>{'p_x(1)'}</M>? Three decimals.
            </>
          }
          answer={0.133}
          tol={0.01}
          hint="x = 1 comes from z = 0, where p_z = 0.399. The map stretches by 3 everywhere."
          solution={<M>{'p_x(1) = p_z(0)/3 = 0.3989/3 \\approx 0.133'}</M>}
        />
        <NumQ
          id="logp"
          prompt={
            <>
              A data point runs backwards through three coupling layers whose scale outputs are <M>{'s_1 = 0.5'}</M>, <M>{'s_2 = -0.2'}</M>, <M>{'s_3 = 0.3'}</M>, landing at a{' '}
              <M>{'\\mathbf z'}</M> with <M>{'\\log p_z(\\mathbf z) = -2.1'}</M>. What is <M>{'\\log p_x(\\mathbf x)'}</M>?
            </>
          }
          answer={-2.7}
          tol={0.001}
          hint="Each layer's log|det J| is its s. Add them, then subtract the total from log p_z."
          solution={<M>{'-2.1 - (0.5 - 0.2 + 0.3) = -2.1 - 0.6 = -2.7'}</M>}
        />
        <MCQ
          id="why-coupling"
          prompt="What makes affine coupling layers practical for high-dimensional flows?"
          choices={[
            { t: 'Their s and t networks are invertible', why: 'They need not be. The inverse only evaluates s and t forward on the untouched half.' },
            { t: 'Their Jacobian is triangular, so its determinant is cheap', ok: true, why: 'Exactly: no D³ determinant and no iterative inversion, whatever networks s and t are.' },
            { t: 'They transform every coordinate in every layer', why: 'Each layer leaves half the coordinates unchanged. That restriction is what buys the cheap determinant.' },
            { t: 'They need no training', why: 's and t are trained by maximising the exact log-likelihood.' },
          ]}
        />
        <MCQ
          id="stretch"
          prompt="In a region where the map has f′(z) = 4, how does the density of x compare with the base density at the matching z?"
          choices={[
            { t: 'Four times higher', why: 'Stretching spreads the same probability over a wider interval, so the density goes down.' },
            { t: 'Four times lower', ok: true, why: 'p_x = p_z / |f′| = p_z / 4. Wide strips must be short.' },
            { t: 'The same, since probability is conserved', why: 'Total probability is conserved; density (probability per unit length) is not.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Flows move probability with one carefully invertible map. Diffusion models move it in the opposite spirit: destroy the data with many small steps of noise, then learn to run the
        film backwards.
      </Callout>
    </>
  )
}
