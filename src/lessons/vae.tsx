import { useState, type CSSProperties } from 'react'
import { DATA, DEFAULT_ENC, TS, decode, elbo, encStep, klTerm, loss1D, recon, reconGrad, type Enc } from '../math/vae'
import { mulberry32, normalPdf, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const draw2 = (k: number) => {
  const r = mulberry32(100 + k)
  return [+randn(r).toFixed(2), +randn(r).toFixed(2)]
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
const lbl = (c: string, size = 13): CSSProperties => ({ font: `italic 600 ${size}px var(--serif)`, fill: c })
const small: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }

/** Data-space panel: the data bump (blue dots), its reconstruction (green) and a fan of other decodes. */
function SignalPlot({ x, z, fan }: { x: number[]; z: number[]; fan?: number[][] }) {
  const xh = decode(z)
  return (
    <Plot dom={[0, 1, -0.15, 1.25]} aspect={1.35} maxH={330} label="Data bump and its reconstruction" xlabel="t" grid={false}>
      {(s) => (
        <>
          {fan?.map((zz, i) => (
            <path key={i} d={pathOf(s, TS.map((t, j) => [t, decode(zz)[j]]))} fill="none" stroke="var(--cd)" strokeOpacity={0.16} strokeWidth={1} />
          ))}
          <path d={pathOf(s, TS.map((t, j) => [t, x[j]]))} fill="none" stroke="var(--cb)" strokeOpacity={0.35} strokeWidth={1} />
          {TS.map((t, j) => (
            <circle key={j} cx={s.x(t)} cy={s.y(x[j])} r={2.4} fill="var(--cb)" />
          ))}
          <path d={pathOf(s, TS.map((t, j) => [t, xh[j]]))} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
          <text x={s.x(0.03)} y={s.y(1.13)} style={lbl('var(--cb)')}>
            x (data)
          </text>
          <text x={s.x(0.03)} y={s.y(0.98)} style={lbl('var(--cd)')}>
            x̂ = g(z)
          </text>
        </>
      )}
    </Plot>
  )
}

/** ELBO as three bars growing left from zero: closer to zero is better. The green bar is the sum of the other two. */
function ElboBars({ rec, kl, beta }: { rec: number; kl: number; beta: number }) {
  const rows: [string, number, string][] = [
    ['reconstruction', rec, 'var(--cb)'],
    ['−β · KL', -beta * kl, 'var(--ce)'],
    ['ELBO', rec - beta * kl, 'var(--cd)'],
  ]
  const W = 280
  const L = 126
  const R = W - 4
  const mx = Math.max(4, Math.ceil(-(rec - beta * kl)))
  const X = (v: number) => R + ((R - L) * v) / mx
  return (
    <svg viewBox={`0 0 ${W} 98`} width="100%" role="img" aria-label={`Reconstruction ${fmt(rec)}, minus beta KL ${fmt(-beta * kl)}, ELBO ${fmt(rec - beta * kl)}`} style={{ display: 'block' }}>
      {rows.map(([name, v, c], i) => (
        <g key={i}>
          <text x={0} y={21 + i * 26} style={{ font: '11.5px var(--sans)', fill: c }}>
            {name}
          </text>
          <text x={L - 6} y={21 + i * 26} textAnchor="end" style={{ font: '11px var(--mono)', fill: 'var(--ink)' }}>
            {fmt(v, 2)}
          </text>
          <rect x={X(v)} y={10 + i * 26} width={R - X(v)} height={15} rx={2} fill={c} fillOpacity={i === 2 ? 0.85 : 0.5} style={{ transition: 'x 160ms, width 160ms' }} />
        </g>
      ))}
      <line x1={R} x2={R} y1={4} y2={86} stroke="var(--ink-3)" />
      <text x={R} y={97} textAnchor="end" style={small}>
        0 (best)
      </text>
      <text x={L} y={97} style={small}>
        −{mx}
      </text>
    </svg>
  )
}

/* ---------- Figure 1: the latent space, one cloud per data point ---------- */
export function LatentFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('vae-fig1', { sel: 0, enc: DEFAULT_ENC, beta: 1, k: 0, fan: true })
  const [playing, setPlaying] = useState(false)
  const [steps, setSteps] = useState(0)
  const q = st.enc[st.sel]
  const d = DATA[st.sel]
  const eps = draw2(st.k)
  const z = q.mu.map((m, i) => m + q.sigma[i] * eps[i])
  const zShow = useGlide(z, 0.05)
  const flat = useGlide(st.enc.flatMap((e) => [...e.mu, ...e.sigma]), 0.15)
  const shown: Enc[] = st.enc.map((_, i) => ({ mu: flat.slice(i * 4, i * 4 + 2), sigma: flat.slice(i * 4 + 2, i * 4 + 4) }))
  const E = elbo(d.x, q.mu, q.sigma, st.beta)
  const k1 = klTerm(q.mu[0], q.sigma[0])
  const k2 = klTerm(q.mu[1], q.sigma[1])
  const setQ = (f: (e: Enc) => Enc) => set((s) => ({ ...s, enc: s.enc.map((e, i) => (i === s.sel ? f(e) : e)) }))
  const step = () => {
    set((s) => ({ ...s, enc: s.enc.map((e, i) => encStep(DATA[i].x, e, s.beta, 0.05)) }))
    setSteps((n) => n + 1)
  }
  useLoop(step, playing, 20)
  const agg = (x: number, y: number) => shown.reduce((acc, e) => acc + normalPdf(x, e.mu[0], e.sigma[0]) * normalPdf(y, e.mu[1], e.sigma[1]), 0) / shown.length
  const fan = st.fan ? Array.from({ length: 10 }, (_, i) => draw2(1000 + i)).map((e) => q.mu.map((m, j) => m + q.sigma[j] * e[j])) : undefined
  return (
    <Figure
      no={no}
      title="You are the encoder: a cloud in latent space for each data point"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), setSteps(0), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\mu_1\ \text{(centre, horizontal)}" value={q.mu[0]} min={-3} max={3} step={0.05} color="var(--ca)" onChange={(v) => setQ((e) => ({ ...e, mu: [v, e.mu[1]] }))} />
          <Slider label="\mu_2\ \text{(centre, vertical)}" value={q.mu[1]} min={-3} max={3} step={0.05} color="var(--ca)" onChange={(v) => setQ((e) => ({ ...e, mu: [e.mu[0], v] }))} />
          <Slider label="\sigma_1\ \text{(width)}" value={q.sigma[0]} min={0.05} max={2} step={0.05} color="var(--ca)" onChange={(v) => setQ((e) => ({ ...e, sigma: [v, e.sigma[1]] }))} />
          <Slider label="\sigma_2\ \text{(height)}" value={q.sigma[1]} min={0.05} max={2} step={0.05} color="var(--ca)" onChange={(v) => setQ((e) => ({ ...e, sigma: [e.sigma[0], v] }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\mathrm{KL}_1 &= \\tfrac12(${fmt(q.sigma[0])}^2 + ${fmt(q.mu[0])}^2 - 1 - \\ln ${fmt(q.sigma[0])}^2) = ${fmt(k1, 3)}\\\\ \\mathrm{KL}_2 &= \\tfrac12(${fmt(q.sigma[1])}^2 + ${fmt(q.mu[1])}^2 - 1 - \\ln ${fmt(q.sigma[1])}^2) = ${fmt(k2, 3)}\\\\ \\ce{\\mathrm{KL}} &= \\ce{${fmt(k1 + k2, 3)}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <ElboBars rec={E.recon} kl={E.kl} beta={st.beta} />
          <div className="hint">Bars average 64 draws of ε, so they estimate the expectation, not just the one sample drawn on the plot.</div>
        </>
      }
      foot={
        <>
          <Seg value={st.sel} label="Data point" options={DATA.map((p, i) => ({ v: i, l: p.name }))} onChange={(sel) => set((s) => ({ ...s, sel }))} />
          <button className="btn" onClick={() => set((s) => ({ ...s, k: s.k + 1 }))}>
            <Icon name="shuffle" size={13} /> Resample ε
          </button>
          <div style={{ width: 170 }}>
            <Slider label="\beta\ \text{(KL weight)}" hint="How hard every cloud is pulled toward the standard bell at the centre." value={st.beta} min={0} max={6} step={0.05} color="var(--ce)" onChange={(beta) => set((s) => ({ ...s, beta }))} />
          </div>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (setPlaying(false), setSteps(0), set((s) => ({ ...s, enc: DEFAULT_ENC })))} counter={`fit step ${steps}`} stepLabel="Fit step" />
          <Toggle checked={st.fan} onChange={(fan) => set((s) => ({ ...s, fan }))}>
            Show 10 more decodes
          </Toggle>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(270px, 1fr))', gap: 14, alignItems: 'center' }}>
        <Plot
          dom={[-3, 3, -3, 3]}
          equal
          maxH={400}
          label="Latent plane with encoder Gaussians and the prior"
          xlabel="z₁ (where)"
          ylabel="z₂ (how wide)"
          heat={{ key: flat.map((v) => v.toFixed(3)).join(','), f: (x, y) => 1 - Math.exp(-agg(x, y) / 0.05), colors: ['--paper', '--ca'], alpha: 0.42 }}
        >
          {(s) => (
            <>
              {[1, 2].map((r) => (
                <circle key={r} cx={s.x(0)} cy={s.y(0)} r={s.x(r) - s.x(0)} fill="none" stroke="var(--ce)" strokeWidth={1} strokeDasharray="4 4" strokeOpacity={0.8} />
              ))}
              <text x={s.x(1.45)} y={s.y(1.62)} style={lbl('var(--ce)', 12)}>
                prior N(0, I)
              </text>
              {shown.map((e, i) => {
                const on = i === st.sel
                return (
                  <g key={i} role="button" tabIndex={0} aria-label={`Select data point ${DATA[i].name}`} style={{ cursor: 'pointer' }} onClick={() => set((q2) => ({ ...q2, sel: i }))} onKeyDown={(ev) => ev.key === 'Enter' && set((q2) => ({ ...q2, sel: i }))}>
                    <ellipse cx={s.x(e.mu[0])} cy={s.y(e.mu[1])} rx={s.x(e.sigma[0]) - s.x(0)} ry={s.y(0) - s.y(e.sigma[1])} fill="transparent" stroke="var(--ca)" strokeWidth={on ? 1.8 : 0.9} strokeOpacity={on ? 1 : 0.55} />
                    {on && <ellipse cx={s.x(e.mu[0])} cy={s.y(e.mu[1])} rx={2 * (s.x(e.sigma[0]) - s.x(0))} ry={2 * (s.y(0) - s.y(e.sigma[1]))} fill="none" stroke="var(--ca)" strokeWidth={0.8} strokeDasharray="3 4" />}
                    <text x={s.x(e.mu[0]) + 7} y={s.y(e.mu[1]) - 7} style={{ font: '600 11px var(--sans)', fill: on ? 'var(--ca)' : 'var(--ink-3)' }}>
                      {DATA[i].name}
                    </text>
                    {!on && <circle cx={s.x(e.mu[0])} cy={s.y(e.mu[1])} r={2.5} fill="var(--ca)" fillOpacity={0.7} />}
                  </g>
                )
              })}
              {fan?.map((zz, i) => <circle key={i} cx={s.x(zz[0])} cy={s.y(zz[1])} r={2} fill="var(--cd)" fillOpacity={0.45} />)}
              <Arrow s={s} from={q.mu} to={zShow} color="var(--ink-2)" width={1.3} head={7} dash="3 3" />
              <path d={`M${s.x(zShow[0])} ${s.y(zShow[1]) - 6}L${s.x(zShow[0]) + 6} ${s.y(zShow[1])}L${s.x(zShow[0])} ${s.y(zShow[1]) + 6}L${s.x(zShow[0]) - 6} ${s.y(zShow[1])}Z`} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
              <text x={s.x(zShow[0]) + 9} y={s.y(zShow[1]) + 14} style={lbl('var(--cd)', 13)}>
                z
              </text>
              <Handle s={s} x={q.mu[0]} y={q.mu[1]} color="var(--ca)" label={`Mean of point ${d.name}`} onMove={(x, y) => setQ((e) => ({ ...e, mu: [+clamp(x, -3, 3).toFixed(2), +clamp(y, -3, 3).toFixed(2)] }))} />
            </>
          )}
        </Plot>
        <div>
          <SignalPlot x={d.x} z={zShow} fan={fan} />
          <div className="hint" style={{ textAlign: 'center' }}>
            This draw: <M>{`\\varepsilon = (${fmt(eps[0])}, ${fmt(eps[1])}),\\; \\log p(x\\mid z) = ${fmt(recon(d.x, z), 2)}`}</M>
          </div>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: one latent dimension, the reparameterization trick and its gradients ---------- */
const X1 = decode([1.2, 0])
const ell = (z: number) => -recon(X1, [z, 0])
const dEll = (z: number) => -reconGrad(X1, [z, 0])[0]
const draw1 = (k: number) => +randn(mulberry32(300 + k)).toFixed(2)
type Run = { mu: number; sigma: number; k: number; hist: number[] }
const RUN0: Run = { mu: -0.8, sigma: 1, k: 0, hist: [loss1D(X1, -0.8, 1).loss] }

function GraphView({ mu, sigma, eps, z, g, direct }: { mu: number; sigma: number; eps: number; z: number; g: number; direct: boolean }) {
  const node = (x: number, y: number, name: string, val: string, c: string, dashed = false) => (
    <g>
      <circle cx={x} cy={y} r={19} fill="var(--sheet)" stroke={c} strokeWidth={1.4} strokeDasharray={dashed ? '3 3' : undefined} />
      <text x={x} y={y + 5} textAnchor="middle" style={lbl(c, 15)}>
        {name}
      </text>
      <text x={x} y={y + 33} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-2)' }}>
        {val}
      </text>
    </g>
  )
  const op = (x: number, y: number, sym: string) => (
    <g>
      <circle cx={x} cy={y} r={12} fill="var(--paper-2)" stroke="var(--ink-3)" />
      <text x={x} y={y + 4.5} textAnchor="middle" style={{ font: '14px var(--sans)', fill: 'var(--ink-2)' }}>
        {sym}
      </text>
    </g>
  )
  const edge = (a: number[], b: number[]) => <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="var(--ink-4)" strokeWidth={1.2} />
  /** Backward flow: a gold arrow drawn just above the edge, pointing from b back to a. */
  const back = (a: number[], b: number[], text: string, dy = -10) => {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1])
    const ux = (b[0] - a[0]) / L
    const uy = (b[1] - a[1]) / L
    const ox = uy * dy * -1
    const oy = -ux * dy * -1
    const p = (t: number) => [a[0] + ux * t + ox, a[1] + uy * t + oy]
    const [x1, y1] = p(L - 26)
    const [x2, y2] = p(26)
    return (
      <g>
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--cc)" strokeWidth={1.6} />
        <path d={`M${x2} ${y2}l${ux * 7 + uy * 4} ${uy * 7 - ux * 4}l${-uy * 8} ${ux * 8}z`} fill="var(--cc)" />
        <text x={(x1 + x2) / 2 + ox * 0.9} y={(y1 + y2) / 2 + oy * 0.9 + 4} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--cc)' }}>
          {text}
        </text>
      </g>
    )
  }
  const P = { mu: [52, 42], sg: [52, 118], ep: [52, 190], mul: [170, 150], add: [290, 84], z: [392, 84], dec: [492, 84], l: [600, 84] }
  return (
    <svg viewBox="0 0 640 236" width="100%" role="img" aria-label={direct ? 'Computation graph with a sampling node that blocks gradients' : 'Computation graph of the reparameterization trick with gradients flowing back'} style={{ display: 'block', maxWidth: 680, margin: '0 auto' }}>
      {direct ? (
        <>
          {edge(P.mu, [232, 84])}
          {edge(P.sg, [232, 84])}
          {edge([350, 84], P.z)}
          <rect x={196} y={62} width={154} height={44} rx={6} fill="var(--paper-2)" stroke="var(--ink-3)" />
          <text x={273} y={81} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--ink-2)' }}>
            draw z ~ N(μ, σ²)
          </text>
          <text x={273} y={97} textAnchor="middle" style={small}>
            a random draw
          </text>
          <path d="M357 58l12 12M369 58l-12 12" stroke="var(--neg)" strokeWidth={2.4} />
          <text x={273} y={130} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--neg)' }}>
            no derivative of a random draw: the reconstruction gradient stops here
          </text>
        </>
      ) : (
        <>
          {edge(P.sg, P.mul)}
          {edge(P.ep, P.mul)}
          {edge(P.mul, P.add)}
          {edge(P.mu, P.add)}
          {edge(P.add, P.z)}
          {op(P.mul[0], P.mul[1], '×')}
          {op(P.add[0], P.add[1], '+')}
          {back(P.mu, P.add, `× 1 → ${fmt(g, 2)}`, 12)}
          {back(P.sg, P.mul, `× ε → ${fmt(g * eps, 2)}`, -12)}
          {back(P.mul, P.add, '', -10)}
          <text x={84} y={214} style={small}>
            ε needs no gradient: nothing to learn there
          </text>
          {node(P.ep[0], P.ep[1], 'ε', fmt(eps, 2), 'var(--ink-3)', true)}
        </>
      )}
      {edge(P.z, [P.dec[0] - 34, P.dec[1]])}
      {edge([P.dec[0] + 34, P.dec[1]], P.l)}
      <rect x={P.dec[0] - 34} y={P.dec[1] - 18} width={68} height={36} rx={6} fill="var(--sheet)" stroke="var(--cd)" strokeWidth={1.4} />
      <text x={P.dec[0]} y={P.dec[1] + 5} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--cd)' }}>
        decoder g
      </text>
      {back([P.dec[0] + 34, P.dec[1]], P.l, '', -12)}
      {back(P.z, [P.dec[0] - 34, P.dec[1]], `slope ${fmt(g, 2)}`, -12)}
      {node(P.mu[0], P.mu[1], 'μ', fmt(mu, 2), 'var(--ca)')}
      {node(P.sg[0], P.sg[1], 'σ', fmt(sigma, 2), 'var(--ca)')}
      {node(P.z[0], P.z[1], 'z', fmt(z, 2), 'var(--ink)')}
      {node(P.l[0], P.l[1], 'ℓ', fmt(ell(z), 2), 'var(--cb)')}
    </svg>
  )
}

export function ReparamFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('vae-fig2', { direct: false, lr: 0.03 })
  const [run, setRun] = useState<Run>(RUN0)
  const [playing, setPlaying] = useState(false)
  const eps = draw1(run.k)
  const z = run.mu + run.sigma * eps
  const g = dEll(z)
  const gMu = (st.direct ? 0 : g) + run.mu
  const gSg = (st.direct ? 0 : g * eps) + run.sigma - 1 / run.sigma
  const zShow = useGlide([z], 0.04)[0]
  const step = () =>
    setRun((r) => {
      const e = draw1(r.k)
      const zz = r.mu + r.sigma * e
      const gg = st.direct ? 0 : dEll(zz)
      const mu = clamp(r.mu - st.lr * (gg + r.mu), -3, 3)
      const sigma = clamp(r.sigma - st.lr * (gg * e + r.sigma - 1 / r.sigma), 0.05, 2.5)
      return { mu, sigma, k: r.k + 1, hist: [...r.hist.slice(-299), loss1D(X1, mu, sigma).loss] }
    })
  useLoop(step, playing, 8)
  const L = loss1D(X1, run.mu, run.sigma)
  const hmax = Math.max(2, ...run.hist)
  return (
    <Figure
      no={no}
      title="The reparameterization trick: where the gradient flows"
      side={
        <>
          <Readout
            rows={[
              [<Key c="ca" name="Mean">{'\\mu'}</Key>, fmt(run.mu, 3)],
              [<Key c="ca" name="Spread">{'\\sigma'}</Key>, fmt(run.sigma, 3)],
              [<>Random noise <M>{'\\varepsilon'}</M></>, fmt(eps, 2)],
              [<>Sample <M>{'z = \\mu + \\sigma\\varepsilon'}</M></>, fmt(z, 3)],
              [<Key c="cc" name="Gradient arriving at z">{'\\partial \\ell/\\partial z'}</Key>, fmt(g, 3)],
            ]}
          />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                st.direct
                  ? `\\begin{aligned}\\cc{\\tfrac{\\partial L}{\\partial \\mu}} &= \\underbrace{0}_{\\text{blocked}} + \\mu = ${fmt(gMu, 3)}\\\\ \\cc{\\tfrac{\\partial L}{\\partial \\sigma}} &= \\underbrace{0}_{\\text{blocked}} + \\sigma - \\tfrac1\\sigma = ${fmt(gSg, 3)}\\end{aligned}`
                  : `\\begin{aligned}\\cc{\\tfrac{\\partial L}{\\partial \\mu}} &= \\cc{\\tfrac{\\partial \\ell}{\\partial z}}\\cdot 1 + \\mu = ${fmt(gMu, 3)}\\\\ \\cc{\\tfrac{\\partial L}{\\partial \\sigma}} &= \\cc{\\tfrac{\\partial \\ell}{\\partial z}}\\cdot\\varepsilon + \\sigma - \\tfrac1\\sigma = ${fmt(gSg, 3)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Plot dom={[0, Math.max(30, run.hist.length - 1), 0, hmax * 1.05]} aspect={1.9} maxH={140} label="Loss history" xlabel="step" ylabel="L = −ELBO">
            {(s) => <path d={pathOf(s, run.hist.map((v, i) => [i, v]))} fill="none" stroke="var(--cd)" strokeWidth={1.6} />}
          </Plot>
          <div className="hint">
            Now <M>{`L = ${fmt(L.rec, 2)} + ${fmt(L.kl, 2)} = ${fmt(L.loss, 2)}`}</M> (reconstruction plus KL, averaged over 64 draws).
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (setPlaying(false), setRun(RUN0))} counter={`step ${run.hist.length - 1}`} stepLabel="Gradient step" />
          <button className="btn" onClick={() => setRun((r) => ({ ...r, k: r.k + 1 }))} disabled={playing}>
            <Icon name="shuffle" size={13} /> Resample ε
          </button>
          <Seg value={st.direct ? 'd' : 'r'} label="Sampling" options={[{ v: 'r', l: 'z = μ + σε' }, { v: 'd', l: 'Draw z directly' }]} onChange={(v) => set((s) => ({ ...s, direct: v === 'd' }))} />
        </>
      }
    >
      <Plot dom={[-3, 3, -0.4, 6.2]} aspect={2.3} maxH={270} label="Reconstruction loss along the latent axis with the encoder distribution" xlabel="latent value z" grid={false}>
        {(s) => {
          const qs: number[][] = [[-3, 0]]
          for (let i = 0; i <= 200; i++) {
            const t = -3 + (6 * i) / 200
            qs.push([t, 3 * normalPdf(t, run.mu, run.sigma)])
          }
          qs.push([3, 0])
          const m = Math.max(-0.6, Math.min(0.6, -0.12 * gMu))
          return (
            <>
              <path d={pathOf(s, qs)} fill="color-mix(in oklab, var(--ca) 14%, transparent)" stroke="var(--ca)" strokeWidth={1.2} />
              <path d={fnPath(s, (t) => 3 * normalPdf(t))} fill="none" stroke="var(--ce)" strokeWidth={1} strokeDasharray="4 4" />
              <path d={fnPath(s, ell)} fill="none" stroke="var(--cb)" strokeWidth={1.8} />
              <text x={s.x(-2.9)} y={s.y(5.75)} style={lbl('var(--cb)')}>
                ℓ(z) = ½‖x − g(z)‖²
              </text>
              <text x={s.x(-1.05)} y={s.y(1.35)} style={lbl('var(--ce)', 12)}>
                prior
              </text>
              <text x={s.x(run.mu) + 8} y={s.y(Math.min(5.4, 3 * normalPdf(run.mu, run.mu, run.sigma)) ) - 4} style={lbl('var(--ca)', 12)}>
                q(z | x)
              </text>
              <line x1={s.x(zShow)} x2={s.x(zShow)} y1={s.y(0)} y2={s.y(ell(zShow))} stroke="var(--ink-4)" strokeDasharray="2 3" />
              <line x1={s.x(zShow - 0.4)} x2={s.x(zShow + 0.4)} y1={s.y(ell(zShow) - 0.4 * g)} y2={s.y(ell(zShow) + 0.4 * g)} stroke="var(--cc)" strokeWidth={2.2} strokeLinecap="round" />
              <circle cx={s.x(zShow)} cy={s.y(ell(zShow))} r={4.5} fill="var(--ink)" stroke="var(--sheet)" strokeWidth={1.5} />
              <Arrow s={s} from={[run.mu, 0.3]} to={[zShow, 0.3]} color="var(--ink-2)" width={1.3} head={7} />
              <text x={(s.x(run.mu) + s.x(zShow)) / 2} y={s.y(0.3) - 6} textAnchor="middle" style={lbl('var(--ink-2)', 12)}>
                σε
              </text>
              {Math.abs(m) > 0.02 && <Arrow s={s} from={[run.mu, 0.85]} to={[run.mu + m, 0.85]} color="var(--cc)" width={2} head={8} />}
              <Handle s={s} x={run.mu} y={0} color="var(--ca)" label="Encoder mean mu" onMove={(x) => setRun((r) => ({ ...r, mu: +clamp(x, -2.9, 2.9).toFixed(2) }))} />
            </>
          )
        }}
      </Plot>
      <GraphView mu={run.mu} sigma={run.sigma} eps={eps} z={z} g={g} direct={st.direct} />
    </Figure>
  )
}

/* ---------- Figure 3: generating by sampling the prior ---------- */
export function PriorFigure({ no }: { no?: string }) {
  const [zs, setZs] = useState<number[][]>([])
  const [map, setMap] = useState(true)
  const add = (n: number) => setZs((a) => [...a, ...Array.from({ length: n }, (_, i) => draw2(5000 + a.length + i))].slice(-40))
  const last = zs[zs.length - 1]
  const cells = [-2, -1, 0, 1, 2]
  return (
    <Figure
      no={no}
      title="Generating: draw z from the prior, decode it"
      foot={
        <>
          <button className="btn primary" onClick={() => add(1)}>
            <Icon name="plus" size={13} /> Sample z ~ N(0, I)
          </button>
          <button className="btn" onClick={() => add(10)}>
            Sample 10
          </button>
          <button className="btn ghost" onClick={() => setZs([])}>
            <Icon name="trash" size={13} /> Clear
          </button>
          <Toggle checked={map} onChange={setMap}>
            Show what the decoder makes everywhere
          </Toggle>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(270px, 1fr))', gap: 14, alignItems: 'center' }}>
        <Plot dom={[-3, 3, -3, 3]} equal maxH={380} label="Latent plane with decoded thumbnails and prior samples" xlabel="z₁" ylabel="z₂" grid={false}>
          {(s) => (
            <>
              {[1, 2].map((r) => (
                <circle key={r} cx={s.x(0)} cy={s.y(0)} r={s.x(r) - s.x(0)} fill="none" stroke="var(--ce)" strokeDasharray="4 4" strokeWidth={1} />
              ))}
              {map &&
                cells.flatMap((a) =>
                  cells.map((b) => {
                    const g = decode([a, b])
                    return <path key={a + ',' + b} d={pathOf(s, TS.map((t, j) => [a - 0.42 + 0.84 * t, b - 0.3 + 0.55 * g[j]]))} fill="none" stroke="var(--ink-3)" strokeWidth={1} />
                  }),
                )}
              {zs.map((z, i) => (
                <circle key={i} cx={s.x(z[0])} cy={s.y(z[1])} r={i === zs.length - 1 ? 5 : 3} fill="var(--cd)" fillOpacity={i === zs.length - 1 ? 1 : 0.45} stroke="var(--sheet)" />
              ))}
            </>
          )}
        </Plot>
        <div>
          <Plot dom={[0, 1, -0.05, 1.15]} aspect={1.35} maxH={300} label="Decoded samples" xlabel="t" grid={false}>
            {(s) => (
              <>
                {zs.slice(-8).map((z, i, arr) => (
                  <path key={zs.length - arr.length + i} d={pathOf(s, TS.map((t, j) => [t, decode(z)[j]]))} fill="none" stroke="var(--cd)" strokeWidth={i === arr.length - 1 ? 2.2 : 1} strokeOpacity={i === arr.length - 1 ? 1 : 0.3} />
                ))}
                {!last && (
                  <text x={s.x(0.5)} y={s.y(0.55)} textAnchor="middle" style={small}>
                    Press Sample to generate a new bump
                  </text>
                )}
              </>
            )}
          </Plot>
          {last && (
            <div className="hint" style={{ textAlign: 'center' }}>
              Last draw <M>{`z = (${fmt(last[0])}, ${fmt(last[1])})`}</M>: a bump at <M>{`t = ${fmt(0.5 + 0.18 * last[0])}`}</M>
            </div>
          )}
        </div>
      </div>
    </Figure>
  )
}

export const Lab = () => <LatentFigure />

export default function VAE() {
  return (
    <>
      <Question>An autoencoder can squeeze an image into a few numbers and rebuild it. Why can't it invent a new image, and what small change lets it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          An autoencoder has two halves. The <em>encoder</em> squeezes a data point <M>x</M> into a short code <M>z</M> (the <em>latent</em> code); the <em>decoder</em> <M>g</M> rebuilds{' '}
          <M>x</M> from <M>z</M>. Trained only to rebuild, it places each code as an isolated dot. Pick a code between the dots and the decoder outputs junk, because nothing ever trained it
          there.
        </p>
        <p>
          A variational autoencoder (VAE) changes two things. The encoder outputs a small <em>cloud</em> (a Gaussian) instead of a dot, and a penalty pulls every cloud toward one shared
          cloud, the <Term t="prior">prior</Term> <M>{'\\ce{N(0, I)}'}</M>. The clouds then overlap and tile the prior, so a random draw from the prior lands somewhere the decoder knows.
        </p>
        <p>
          Our toy data are six "bumps", each a curve sampled at 40 points. The decoder is fixed: <M>{'z_1'}</M> says where the bump sits and <M>{'z_2'}</M> how wide it is. You play the
          encoder, choosing each cloud's centre <M>{'\\ca{\\mu}'}</M> and spread <M>{'\\ca{\\sigma}'}</M>.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            For point A, drag <M>{'\\ca{\\sigma_1}'}</M> down toward 0.05. What happens to the two parts of the ELBO?
          </>
        }
        answer={0}
        why="A narrower cloud makes the code more exact, so rebuilding gets easier. But the cloud now looks less like the standard round one, and the KL part charges for that."
        options={['Reconstruction improves, KL penalty grows', 'Both improve', 'Both get worse']}
        reveal="Then press Play with β = 1, β = 0 and β = 4 and compare the shapes of the clouds and the shading."
      />
      <LatentFigure no="1" />
      <p>
        Three runs tell the story. With <M>{'\\ce{\\beta} = 0'}</M> the clouds shrink to dots and the plane is mostly empty: a plain autoencoder. With <M>{'\\ce{\\beta} = 1'}</M> the clouds
        are narrow along <M>{'z_1'}</M> (the decoder is very sensitive to position) and wide along <M>{'z_2'}</M>, and together they cover the prior. With <M>{'\\ce{\\beta} = 4'}</M>{' '}
        every cloud collapses onto the prior and the reconstructions blur into the same average bump.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The model says data are made in two steps: draw a code from the prior, then decode it and add noise. Here <M>{'p(z) = \\ce{N(0, I)}'}</M> and{' '}
          <M>{'p(x \\mid z) = N(\\cd{g(z)}, I)'}</M>, a Gaussian centred on the decoded bump. For that Gaussian, the log-likelihood is a squared error plus a constant we drop:
        </p>
        <MB>{'\\log p(\\cb{x} \\mid z) = -\\tfrac12\\,\\|\\cb{x} - \\cd{g(z)}\\|^2 + \\text{const}'}</MB>
        <p>
          Read aloud: "how probable the data are given the code is minus half the squared distance between the data and the decoded bump". We would like to maximise{' '}
          <M>{'\\log p(x) = \\log \\int p(x\\mid z)\\,p(z)\\,dz'}</M>, but that integral over every possible code has no closed form. Instead, the encoder proposes a cloud{' '}
          <M>{'q(z \\mid x) = N(\\ca{\\mu}, \\mathrm{diag}\\,\\ca{\\sigma}^2)'}</M> of codes that plausibly made <M>x</M>, and we maximise the evidence lower bound (ELBO):
        </p>
        <MB>{'\\cd{\\mathrm{ELBO}} = \\underbrace{\\E_{z\\sim q(z\\mid x)}\\big[\\log p(\\cb{x}\\mid z)\\big]}_{\\text{reconstruction}} \\;-\\; \\ce{\\beta}\\,\\underbrace{\\ce{\\mathrm{KL}}\\big(q(z\\mid x)\\,\\|\\,p(z)\\big)}_{\\text{stay near the prior}} \\;\\le\\; \\log p(x) \\quad (\\beta = 1)'}</MB>
        <p>
          Read aloud: "on average over codes from the cloud, rebuild the data well, but pay a price for how far the cloud is from the prior". <M>{'\\E'}</M> means average,{' '}
          <Term t="kl">KL</Term> is the Kullback-Leibler divergence (a non-negative measure of how different two distributions are), and <M>{'\\ce{\\beta}'}</M> is a knob on the
          penalty; <M>{'\\beta = 1'}</M> is the true bound, other values give the "β-VAE". For two Gaussians the KL has a closed form, derived in §4:
        </p>
        <MB>{'\\ce{\\mathrm{KL}}\\big(N(\\ca{\\mu}, \\ca{\\sigma}^2)\\,\\|\\,N(0,1)\\big) = \\tfrac12\\big(\\ca{\\sigma}^2 + \\ca{\\mu}^2 - 1 - \\ln \\ca{\\sigma}^2\\big)'}</MB>
        <p>
          Read aloud: "half of sigma squared plus mu squared, minus one, minus the log of sigma squared". The <M>{'\\mu^2'}</M> term charges for a centre away from 0. The{' '}
          <M>{'\\sigma^2 - 1 - \\ln\\sigma^2'}</M> part is zero at <M>{'\\sigma = 1'}</M> and grows on both sides, and it explodes as <M>{'\\sigma \\to 0'}</M>: a dot-like cloud is
          infinitely expensive. With several latent dimensions (and a diagonal covariance) you add one such term per dimension.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Set <M>{'\\ca{\\mu} = (1, 0.5)'}</M> and <M>{'\\ca{\\sigma} = (0.5, 1)'}</M> with the sliders of Figure 1.
          </p>
          <ol>
            <li>
              Dimension 1: <M>{'\\tfrac12(0.25 + 1 - 1 - \\ln 0.25) = \\tfrac12(0.25 + 1.386) = 0.818'}</M>.
            </li>
            <li>
              Dimension 2: <M>{'\\tfrac12(1 + 0.25 - 1 - \\ln 1) = \\tfrac12(0.25) = 0.125'}</M>, since <M>{'\\ln 1 = 0'}</M>.
            </li>
            <li>
              Total: <M>{'\\ce{\\mathrm{KL}} = 0.818 + 0.125 = 0.943'}</M>. The first dimension costs far more: 0.5 of its 0.818 comes from being off-centre (<M>{'\\mu = 1'}</M>) and 0.318 from being narrow (<M>{'\\sigma = 0.5'}</M>).
            </li>
            <li>
              A draw <M>{'\\varepsilon = (-0.8, 2)'}</M> gives <M>{'z = \\mu + \\sigma\\varepsilon = (1 - 0.4,\\; 0.5 + 2) = (0.6, 2.5)'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Check the KL box in the side panel; it shows each dimension's term with your numbers.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Deriving the KL and the bound">
        <p>
          KL is defined as an average of a log ratio: <M>{'\\mathrm{KL}(q\\|p) = \\E_{z\\sim q}[\\log q(z) - \\log p(z)]'}</M>. Plug in the two Gaussian densities, one dimension at a time.
        </p>
        <Steps
          rows={[
            ['\\log q(z) = -\\tfrac12\\ln(2\\pi\\sigma^2) - \\frac{(z-\\mu)^2}{2\\sigma^2}', 'Log of the Gaussian density with mean μ and spread σ.'],
            ['\\log p(z) = -\\tfrac12\\ln(2\\pi) - \\frac{z^2}{2}', 'The same formula with μ = 0 and σ = 1.'],
            ['\\log q - \\log p = -\\tfrac12\\ln\\sigma^2 - \\frac{(z-\\mu)^2}{2\\sigma^2} + \\frac{z^2}{2}', 'Subtract. The ln 2π pieces cancel, and ln(2πσ²) = ln 2π + ln σ².'],
            ['\\E_q\\big[(z-\\mu)^2\\big] = \\sigma^2', 'The average squared distance from the mean is the variance, by definition.'],
            ['\\E_q\\big[z^2\\big] = \\mu^2 + \\sigma^2', 'Write z = μ + (z − μ), square, and average: the cross term averages to zero.'],
            ['\\mathrm{KL} = -\\tfrac12\\ln\\sigma^2 - \\tfrac12 + \\tfrac12(\\mu^2 + \\sigma^2) = \\tfrac12\\big(\\sigma^2 + \\mu^2 - 1 - \\ln\\sigma^2\\big)', 'Average each term, substitute the two results, and collect the halves.'],
          ]}
        />
        <p>Why is the ELBO a lower bound? Multiply and divide by the encoder's density inside the integral, then use the fact that a log of an average is at least the average of the logs.</p>
        <Steps
          rows={[
            ['\\log p(x) = \\log \\int q(z\\mid x)\\,\\frac{p(x\\mid z)\\,p(z)}{q(z\\mid x)}\\,dz', 'Multiply and divide by q. Nothing has changed yet.'],
            ['= \\log \\E_q\\Big[\\frac{p(x\\mid z)\\,p(z)}{q(z\\mid x)}\\Big]', 'An integral weighted by q is an average over z drawn from q.'],
            ['\\ge \\E_q\\Big[\\log \\frac{p(x\\mid z)\\,p(z)}{q(z\\mid x)}\\Big]', 'Jensen\u2019s inequality: log is concave (curves downward), so the log of an average is at least the average of the logs.'],
            ['= \\E_q[\\log p(x\\mid z)] - \\E_q\\Big[\\log\\frac{q(z\\mid x)}{p(z)}\\Big] = \\text{reconstruction} - \\mathrm{KL}(q\\,\\|\\,p)', 'Split the log of a product into a sum; the second average is the KL by definition.'],
          ]}
        />
        <Deeper title="How loose is the bound?">
          <p>
            Redo the algebra without Jensen and you get an exact identity: <M>{'\\log p(x) = \\mathrm{ELBO} + \\mathrm{KL}\\big(q(z\\mid x)\\,\\|\\,p(z\\mid x)\\big)'}</M>. The gap is the
            KL from the encoder's cloud to the true <Term t="posterior">posterior</Term>, the exact distribution of codes given the data. Raising the ELBO therefore does two jobs at once:
            it raises the likelihood and it makes the encoder's guess closer to the true posterior. The bound is tight only if the posterior really is a Gaussian the encoder can output.
          </p>
        </Deeper>
      </Section>

      <Section id="reparam" no="§5" title="The reparameterization trick">
        <p>
          Training needs the gradient of the ELBO with respect to <M>{'\\ca{\\mu}'}</M> and <M>{'\\ca{\\sigma}'}</M>. But the reconstruction term averages over random draws of{' '}
          <M>z</M>, and a random draw has no derivative: you cannot ask how a dice roll changes if you nudge the dice. Automatic differentiation simply stops at a sampling step.
        </p>
        <p>
          The fix is to move the randomness into an input that has nothing to learn. Draw <M>{'\\varepsilon \\sim N(0,1)'}</M>, then compute <M>z</M> with ordinary arithmetic:
        </p>
        <MB>{'z = \\ca{\\mu} + \\ca{\\sigma}\\,\\varepsilon'}</MB>
        <p>
          Read aloud: "start at the centre, step <M>\varepsilon</M> standard deviations". This <M>z</M> has exactly the distribution <M>{'N(\\mu, \\sigma^2)'}</M>, but now it is a function
          of <M>\mu</M> and <M>\sigma</M>, and the <Term t="chain">chain rule</Term> applies:
        </p>
        <Steps
          rows={[
            ['\\frac{\\partial z}{\\partial \\mu} = 1, \\qquad \\frac{\\partial z}{\\partial \\sigma} = \\varepsilon', 'Differentiate z = μ + σε. ε is a fixed number once drawn.'],
            ['\\frac{\\partial \\ell}{\\partial \\mu} = \\frac{\\partial \\ell}{\\partial z}\\cdot 1', 'Chain rule. ℓ(z) = ½‖x − g(z)‖² is the reconstruction loss for this draw.'],
            ['\\frac{\\partial \\ell}{\\partial \\sigma} = \\frac{\\partial \\ell}{\\partial z}\\cdot \\varepsilon', 'The spread only matters as much as this draw used it: a draw near the centre (ε ≈ 0) says nothing about σ.'],
            ['\\frac{\\partial \\mathrm{KL}}{\\partial \\mu} = \\mu, \\qquad \\frac{\\partial \\mathrm{KL}}{\\partial \\sigma} = \\sigma - \\frac1\\sigma', 'Differentiate the closed form; no sampling needed.'],
          ]}
        />
        <Predict prompt="Switch Figure 2 to 'Draw z directly' and press Play. Where will μ and σ end up?" answer={1} options={['At the data (μ ≈ 1.2, small σ)', 'At the prior (μ ≈ 0, σ ≈ 1)', 'They will not move']} reveal="Only the KL gradient survives the sampling step, so the encoder ignores the data." />
        <ReparamFigure no="2" />
        <p>
          The blue curve is the reconstruction loss for each possible code, the gold tangent its slope at the current draw. Each Gradient step uses one draw, so the path is noisy, yet on
          average it heads to the right place. With direct sampling, the gold gradient reaches <M>z</M> and stops; the encoder only feels the KL pull and settles on the prior.
        </p>
      </Section>

      <Section id="generate" no="§6" title="Generating new data">
        <p>
          After training, throw the encoder away. To generate, draw <M>{'z \\sim \\ce{N(0, I)}'}</M> and decode it: <M>{'\\cd{\\hat x} = g(z)'}</M>. This works only because the KL term
          kept every training cloud near the prior, so the decoder was trained on codes from the same region the prior samples. In a plain autoencoder the codes could sit anywhere, and
          prior draws would land in untrained gaps.
        </p>
        <PriorFigure no="3" />
        <p>
          The grey thumbnails show the decoder's output at each grid point: moving right slides the bump, moving up widens it. A smooth, organised map like this is what the KL penalty
          buys; nearby codes decode to similar data, so the space can be explored and interpolated.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Latent diffusion.</strong> Stable Diffusion does not denoise pixels directly. It first compresses images with an autoencoder trained with a small KL penalty (a VAE with
            low <M>\beta</M>), then runs diffusion in that latent space, which is far cheaper.
          </p>
          <p>
            <strong>Disentangled factors.</strong> Raising <M>\beta</M> above 1 (the β-VAE) pushes different latent dimensions to capture different factors, like position and width
            here, at the cost of blurrier reconstructions.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Anomaly detection and science.</strong> A low ELBO suggests that an input is unlike the training data, which can help flag faults and fraud. It is a hint, not proof: such models sometimes score unfamiliar images higher than familiar ones. VAEs also generate candidate
            molecules by decoding points in a learned chemical latent space.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Sampling without the trick.</strong> Calling a plain sampler (for example <code>dist.sample()</code> rather than <code>rsample()</code> in PyTorch) detaches the
              gradient. Training still runs, but the encoder only learns from the KL term, exactly as in Figure 2's direct mode.
            </>,
            <>
              <strong>Outputting σ directly.</strong> A network output can be negative, but σ cannot. Encoders output <M>{'\\log\\sigma^2'}</M> and exponentiate, which also keeps the{' '}
              <M>{'-\\ln\\sigma^2'}</M> term of the KL well behaved.
            </>,
            <>
              <strong>Mismatched scales.</strong> The reconstruction is summed over every pixel while the KL is summed over a few latent dimensions. Averaging one and summing the other
              silently changes <M>\beta</M> by a factor of thousands.
            </>,
            <>
              <strong>Treating the ELBO as the likelihood.</strong> It is a lower bound. Two models with the same ELBO can have different likelihoods if their encoders differ in quality.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="kl-half"
          prompt={
            <>
              Compute <M>{'\\mathrm{KL}\\big(N(0, 0.5^2)\\,\\|\\,N(0,1)\\big)'}</M> to three decimals.
            </>
          }
          answer={0.3181}
          tol={0.01}
          hint="Use ½(σ² + μ² − 1 − ln σ²) with μ = 0 and σ² = 0.25. ln 0.25 ≈ −1.386."
          solution={<M>{'\\tfrac12(0.25 + 0 - 1 + 1.386) = \\tfrac12(0.636) \\approx 0.318'}</M>}
        />
        <NumQ
          id="dsigma"
          prompt={
            <>
              An encoder outputs <M>{'\\mu = 0.4'}</M>, <M>{'\\sigma = 0.5'}</M> and the draw is <M>{'\\varepsilon = -1.2'}</M>. At this <M>z</M>, the reconstruction loss has slope{' '}
              <M>{'\\partial\\ell/\\partial z = 2'}</M>. What is <M>{'\\partial\\ell/\\partial\\sigma'}</M>?
            </>
          }
          answer={-2.4}
          tol={0.001}
          hint="z = μ + σε, so ∂z/∂σ = ε. Multiply by ∂ℓ/∂z."
          solution={
            <>
              <M>{'\\partial\\ell/\\partial\\sigma = \\varepsilon\\cdot\\partial\\ell/\\partial z = (-1.2)(2) = -2.4'}</M>. Negative, so gradient descent increases σ here: this draw landed on
              the side where spreading further would help.
            </>
          }
        />
        <MCQ
          id="why-reparam"
          prompt="Why does a VAE write z = μ + σε instead of drawing z from N(μ, σ²)?"
          choices={[
            { t: 'Drawing from N(μ, σ²) directly is slower', why: 'Speed is the same. Both need one standard normal draw.' },
            { t: 'So that z is a differentiable function of μ and σ', ok: true, why: 'Exactly. The chain rule then gives ∂z/∂μ = 1 and ∂z/∂σ = ε, so the reconstruction gradient reaches the encoder.' },
            { t: 'It removes randomness from training', why: 'ε is still random; each step uses a fresh draw. Only where the randomness enters has moved.' },
            { t: 'It is what makes the KL have a closed form', why: 'The KL is closed-form because both distributions are Gaussian. That holds with or without the trick.' },
          ]}
        />
        <MCQ
          id="big-beta"
          prompt="You train with a very large β. What do you expect?"
          choices={[
            { t: 'Sharper reconstructions', why: 'A heavy KL weight pulls every cloud toward the prior, so codes carry less information and reconstructions get worse, not sharper.' },
            { t: 'Every input decodes to the same average sample', ok: true, why: 'This is posterior collapse: KL is driven to zero by ignoring the input. Figure 1 shows it at β = 4.' },
            { t: 'σ shrinks to zero', why: 'That is the β = 0 case: with no KL cost, a dot-sized cloud gives the best reconstruction.' },
            { t: 'Nothing, β only rescales the loss', why: 'β changes the balance between the two terms, not the overall scale, so the optimum moves.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        A VAE learns by maximising a bound on the likelihood. Generative adversarial networks drop likelihoods entirely: a second network, the discriminator, judges real against fake, and
        the generator learns by fooling it.
      </Callout>
    </>
  )
}
