import { useRef } from 'react'
import { bernLik, bernLogLik, bernMAP, bernMLE, bernScore, betaPdf, gaussLogLik, gaussMLE, posteriorMean, sse } from '../math/mle'
import { mulberry32, normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { useGlide } from '../ui/motion'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
/** Number as TeX, switching to a × 10^k for small values. */
function sci(x: number, d = 3) {
  if (!isFinite(x)) return fmt(x)
  if (x === 0) return '0'
  if (Math.abs(x) >= 1e-3) return String(+x.toPrecision(d))
  const e = Math.floor(Math.log10(Math.abs(x)))
  return `${(x / 10 ** e).toFixed(d - 1)}\\times 10^{${e}}`
}
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' }
/** Plain-text version of sci() for SVG labels: 2.22 × 10⁻³. */
function sciPlain(x: number) {
  if (!isFinite(x) || x === 0 || Math.abs(x) >= 1e-3) return String(+x.toPrecision(3))
  const e = Math.floor(Math.log10(Math.abs(x)))
  return `${(x / 10 ** e).toFixed(2)} × 10${[...String(e)].map((c) => SUP[c]).join('')}`
}
const LBL = { font: '12px var(--sans)' }
const MAX_FLIPS = 40

/* ---------- Figure 1: coin flips, likelihood and log-likelihood ---------- */

function FlipStrip({ flips, theta }: { flips: string; theta: number }) {
  const W = 620
  const n = flips.length
  const sp = Math.min(30, (W - 20) / Math.max(n, 1))
  const r = Math.min(9, sp * 0.38)
  const top = 34
  const h = 64
  return (
    <svg viewBox={`0 0 ${W} 112`} width="100%" role="img" aria-label={`Flips and the probability each one gets when theta is ${theta.toFixed(2)}`} style={{ display: 'block' }}>
      {n === 0 && (
        <text x={W / 2} y={60} textAnchor="middle" style={{ ...LBL, fill: 'var(--ink-3)' }}>
          No flips yet. Add heads and tails with the buttons.
        </text>
      )}
      {[...flips].map((f, i) => {
        const x = 10 + sp * (i + 0.5)
        const p = f === 'H' ? theta : 1 - theta
        return (
          <g key={i}>
            <circle cx={x} cy={15} r={r} fill={f === 'H' ? 'var(--cb)' : 'var(--sheet)'} stroke="var(--cb)" strokeWidth={1.4} />
            {sp >= 18 && (
              <text x={x} y={19} textAnchor="middle" style={{ font: '600 10.5px var(--sans)', fill: f === 'H' ? 'var(--sheet)' : 'var(--cb)' }}>
                {f}
              </text>
            )}
            <rect x={x - sp * 0.3} y={top} width={sp * 0.6} height={h} fill="none" stroke="var(--rule)" />
            <rect x={x - sp * 0.3} y={top + h * (1 - p)} width={sp * 0.6} height={h * p} fill="var(--cb)" fillOpacity={f === 'H' ? 0.75 : 0.32} />
            {sp >= 22 && (
              <text x={x} y={top + h + 13} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
                {p.toFixed(2).replace(/^0/, '')}
              </text>
            )}
          </g>
        )
      })}
    </svg>
  )
}

export function CoinFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('mle-fig1', { flips: 'HHTHHTHHTH', theta: 0.5 })
  const rng = useRef(mulberry32(7))
  const { flips, theta } = st
  const n = flips.length
  const k = [...flips].filter((f) => f === 'H').length
  const mle = bernMLE(k, n)
  const L = bernLik(k, n, theta)
  const ll = bernLogLik(k, n, theta)
  const score = bernScore(k, n, theta)
  const Lmax = n ? bernLik(k, n, mle) : 1
  const lmax = n ? bernLogLik(k, n, mle) : 0
  const add = (s: string) => set((q) => ({ ...q, flips: (q.flips + s).slice(0, MAX_FLIPS) }))
  const setTheta = (x: number) => set((q) => ({ ...q, theta: +clamp(x, 0.01, 0.99).toFixed(3) }))
  const t2 = fmt(theta, 2)
  const [gth] = useGlide([theta], 0.03)
  const gL = bernLik(k, n, gth)
  const gll = bernLogLik(k, n, gth)
  const gscore = bernScore(k, n, gth)
  return (
    <Figure
      no={no}
      title="Each flip votes for θ; the likelihood multiplies the votes"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn" disabled={n >= MAX_FLIPS} onClick={() => add('H')}>
              + Heads
            </button>
            <button className="btn" disabled={n >= MAX_FLIPS} onClick={() => add('T')}>
              + Tails
            </button>
            <button className="btn ghost" disabled={!n} onClick={() => set((q) => ({ ...q, flips: q.flips.slice(0, -1) }))}>
              Undo
            </button>
            <button className="btn ghost" disabled={!n} onClick={() => set((q) => ({ ...q, flips: '' }))}>
              <Icon name="trash" size={13} /> Clear
            </button>
            <button
              className="btn"
              disabled={n >= MAX_FLIPS}
              onClick={() => add(Array.from({ length: 10 }, () => (rng.current() < 0.7 ? 'H' : 'T')).join(''))}
            >
              <Icon name="shuffle" size={13} /> 10 flips of a 70% coin
            </button>
          </div>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}L(\\ca{\\theta}) &= \\ca{${t2}}^{\\cb{${k}}}\\,(1-\\ca{${t2}})^{\\cb{${n - k}}} = ${sci(L)}\\\\ \\ell(\\ca{\\theta}) &= \\cb{${k}}\\ln \\ca{${t2}} + \\cb{${n - k}}\\ln(1-\\ca{${t2}}) = ${fmt(ll, 3)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<Key c="cb">{'k \\text{ heads}, \\; n \\text{ flips}'}</Key>, `${k} of ${n}`],
              [<Key c="cd" name="Best estimate">{'\\hat\\theta = k/n'}</Key>, n ? fmt(mle, 3) : 'no data'],
              [<Key c="cc" name="Slope of the log-likelihood">{'d\\ell/d\\theta'}</Key>, fmt(score, 2)],
            ]}
          />
          <button className="btn" disabled={!n} onClick={() => setTheta(mle)}>
            <Icon name="target" size={13} /> Move θ to k/n
          </button>
          <div className="hint">
            {!n
              ? 'With no data every θ is equally likely: L(θ) = 1.'
              : Math.abs(theta - mle) < 0.006
                ? 'At the peak. The gold tangent on ℓ is flat: no small move of θ makes the data more probable.'
                : `The gold slope is ${score > 0 ? 'positive, so moving θ right' : 'negative, so moving θ left'} makes the data more probable.`}
          </div>
        </>
      }
    >
      <FlipStrip flips={flips} theta={gth} />
      <div style={{ fontSize: 12, color: 'var(--ink-3)', margin: '2px 0 6px' }}>
        Each bar is the probability that flip gets: <span className="c-a">θ</span> for heads, <span className="c-a">1 − θ</span> for tails. The likelihood is all bars multiplied.
      </div>
      <Plot dom={[0, 1, 0, Lmax * 1.22]} aspect={3.2} maxH={175} label="Likelihood as a function of theta" xlabel="heads probability θ" ylabel="likelihood L(θ)">
        {(s) => (
          <>
            <path d={pathOf(s, [[0, 0], ...Array.from({ length: 201 }, (_, i) => [i / 200, bernLik(k, n, i / 200)]), [1, 0]])} fill="color-mix(in oklab, var(--ink) 6%, transparent)" stroke="var(--ink-2)" strokeWidth={1.6} />
            {n > 0 && (
              <>
                <line x1={s.x(mle)} x2={s.x(mle)} y1={s.y(0)} y2={s.y(Lmax)} stroke="var(--cd)" strokeDasharray="4 4" />
                <circle cx={s.x(mle)} cy={s.y(Lmax)} r={4} fill="var(--cd)" />
                <text x={s.x(mle) + (mle > 0.8 ? -8 : 8)} y={s.y(Lmax) - 6} textAnchor={mle > 0.8 ? 'end' : 'start'} style={{ ...LBL, fill: 'var(--cd)' }}>
                  peak at k/n = {fmt(mle, 2)}
                </text>
              </>
            )}
            <line x1={s.x(gth)} x2={s.x(gth)} y1={s.y(0)} y2={s.y(gL)} stroke="var(--ca)" />
            <Handle s={s} x={theta} y={L} color="var(--ca)" label="theta" onMove={(x) => setTheta(x)} />
          </>
        )}
      </Plot>
      <Plot dom={[0, 1, lmax - 14, lmax + 2]} aspect={3.2} maxH={175} label="Log-likelihood as a function of theta" xlabel="heads probability θ" ylabel="ℓ(θ) = ln L(θ)">
        {(s) => (
          <>
            <path d={fnPath(s, (t) => (t <= 0 || t >= 1 ? NaN : bernLogLik(k, n, t)), 300)} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
            {n > 0 && <line x1={s.x(mle)} x2={s.x(mle)} y1={s.y(lmax - 14)} y2={s.y(lmax)} stroke="var(--cd)" strokeDasharray="4 4" />}
            <line x1={s.x(gth - 0.1)} x2={s.x(gth + 0.1)} y1={s.y(gll - 0.1 * gscore)} y2={s.y(gll + 0.1 * gscore)} stroke="var(--cc)" strokeWidth={2} strokeLinecap="round" />
            <Handle s={s} x={theta} y={Math.max(ll, lmax - 13.8)} color="var(--ca)" label="theta on log-likelihood" onMove={(x) => setTheta(x)} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: prior, likelihood and posterior ---------- */

const PRIOR_PRESETS: Record<string, { a: number; b: number; h: number; t: number }> = {
  'Flat prior': { a: 1, b: 1, h: 7, t: 3 },
  'Probably fair': { a: 20, b: 20, h: 7, t: 3 },
  '3 heads in 3': { a: 2, b: 2, h: 3, t: 0 },
  'Lots of data': { a: 20, b: 20, h: 140, t: 60 },
}

export function PriorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('mle-fig2', { a: 2, b: 2, h: 7, t: 3 })
  const [ga, gb, gh, gt] = useGlide([st.a, st.b, st.h, st.t], 0.6)
  const n = st.h + st.t
  const mle = bernMLE(st.h, n)
  const map = bernMAP(st.h, n, st.a, st.b)
  const pm = posteriorMean(st.h, n, st.a, st.b)
  const gmle = gh + gt > 0 ? gh / (gh + gt) : NaN
  const gmap = bernMAP(gh, gh + gt, ga, gb)
  const curves = [
    { f: (x: number) => betaPdf(x, ga, gb), c: 'var(--ce)', name: 'prior', dash: '5 4' },
    { f: (x: number) => betaPdf(x, gh + 1, gt + 1), c: 'var(--cb)', name: 'likelihood', dash: undefined },
    { f: (x: number) => betaPdf(x, ga + gh, gb + gt), c: 'var(--cd)', name: 'posterior', dash: undefined },
  ]
  const grid = Array.from({ length: 199 }, (_, i) => (i + 1) / 200)
  const peaks = curves.map((cv) => {
    let best = grid[0]
    for (const x of grid) if (cv.f(x) > cv.f(best)) best = x
    return [best, Math.min(cv.f(best), 30)]
  })
  const top = 1.18 * Math.max(1.2, ...peaks.map((p) => p[1]))
  // Pseudo-count bar: heads side (real + imagined) vs tails side.
  const parts = [
    { v: gh, c: 'var(--cb)', o: 0.8, l: `${st.h} heads` },
    { v: ga - 1, c: 'var(--ce)', o: 0.8, l: `${fmt(st.a - 1, st.a % 1 ? 1 : 0)} imagined` },
    { v: gt, c: 'var(--cb)', o: 0.3, l: `${st.t} tails` },
    { v: gb - 1, c: 'var(--ce)', o: 0.3, l: `${fmt(st.b - 1, st.b % 1 ? 1 : 0)} imagined` },
  ]
  const total = parts.reduce((s, p) => s + p.v, 0)
  const BW = 600
  let acc = 0
  return (
    <Figure
      no={no}
      title="A prior is a head start of imagined flips"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="a \text{ (prior heads + 1)}" value={st.a} min={1} max={40} step={0.5} digits={1} color="var(--ce)" onChange={(a) => set((s) => ({ ...s, a }))} />
          <Slider label="b \text{ (prior tails + 1)}" value={st.b} min={1} max={40} step={0.5} digits={1} color="var(--ce)" onChange={(b) => set((s) => ({ ...s, b }))} />
          <Slider label="k \text{ heads seen}" value={st.h} min={0} max={200} step={1} digits={0} color="var(--cb)" onChange={(h) => set((s) => ({ ...s, h: Math.round(h) }))} />
          <Slider label="n-k \text{ tails seen}" value={st.t} min={0} max={200} step={1} digits={0} color="var(--cb)" onChange={(t) => set((s) => ({ ...s, t: Math.round(t) }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\hat\\theta_{\\text{MAP}} = \\frac{\\cb{k} + \\ce{a} - 1}{\\cb{n} + \\ce{a} + \\ce{b} - 2} = \\frac{\\cb{${st.h}} + \\ce{${fmt(st.a - 1, 1)}}}{\\cb{${n}} + \\ce{${fmt(st.a + st.b - 2, 1)}}} = \\cd{${isNaN(map) ? '\\text{undefined}' : fmt(map, 3)}}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<Key c="cb">{'\\text{MLE } k/n'}</Key>, n ? fmt(mle, 3) : 'no data'],
              [<Key c="cd">{'\\text{MAP}'}</Key>, isNaN(map) ? 'undefined' : fmt(map, 3)],
              ['Posterior mean', fmt(pm, 3)],
            ]}
          />
          <div className="hint">
            {st.a === 1 && st.b === 1
              ? 'A flat prior adds no imagined flips, so MAP equals the MLE.'
              : n > 5 * (st.a + st.b)
                ? 'Real flips far outnumber imagined ones: the prior barely matters now.'
                : 'MAP sits between the prior’s favourite and k/n, pulled towards whichever side has more flips behind it.'}
          </div>
        </>
      }
      foot={<Seg value="" label="Presets" options={Object.keys(PRIOR_PRESETS).map((v) => ({ v, l: v }))} onChange={(v) => set(PRIOR_PRESETS[v])} />}
    >
      <Plot dom={[0, 1, 0, top]} aspect={2.2} maxH={300} label="Prior, likelihood and posterior densities over theta" xlabel="heads probability θ" ylabel="density">
        {(s) => (
          <>
            <path d={pathOf(s, [[0, 0], ...grid.map((x) => [x, Math.min(curves[2].f(x), top * 2)]), [1, 0]])} fill="color-mix(in oklab, var(--cd) 12%, transparent)" stroke="none" />
            {curves.map((cv, i) => (
              <g key={cv.name}>
                <path d={fnPath(s, (x) => (x <= 0 || x >= 1 ? NaN : cv.f(x)), 300)} fill="none" stroke={cv.c} strokeWidth={i === 2 ? 2 : 1.5} strokeDasharray={cv.dash} />
                <text
                  x={s.x(peaks[i][0]) + (i === 0 ? -8 : 8)}
                  y={Math.max(s.y(peaks[i][1]) - 6 - (i === 1 ? 14 : 0), 24)}
                  textAnchor={i === 0 ? 'end' : 'start'}
                  style={{ ...LBL, fill: cv.c }}
                >
                  {cv.name}
                </text>
              </g>
            ))}
            {isFinite(gmle) && <line x1={s.x(gmle)} x2={s.x(gmle)} y1={s.y(0)} y2={s.y(top)} stroke="var(--cb)" strokeDasharray="2 4" />}
            {isFinite(gmap) && <line x1={s.x(gmap)} x2={s.x(gmap)} y1={s.y(0)} y2={s.y(top)} stroke="var(--cd)" strokeWidth={1.5} />}
          </>
        )}
      </Plot>
      <svg viewBox={`0 0 ${BW} 62`} width="100%" role="img" aria-label="Real and imagined flips: MAP is the heads share" style={{ display: 'block', marginTop: 8 }}>
        {total > 0 &&
          parts.map((p, i) => {
            const x = (acc / total) * BW
            const w = (Math.max(0, p.v) / total) * BW
            acc += Math.max(0, p.v)
            return (
              <g key={i}>
                <rect x={x} y={8} width={Math.max(0, w - 1)} height={22} fill={p.c} fillOpacity={p.o} />
                {w > 64 && (
                  <text x={x + 6} y={23} style={{ font: '11px var(--sans)', fill: p.o > 0.5 ? 'var(--sheet)' : 'var(--ink)' }}>
                    {p.l}
                  </text>
                )}
              </g>
            )
          })}
        {total > 0 && isFinite(gmap) && (
          <g>
            <line x1={gmap * BW} x2={gmap * BW} y1={2} y2={36} stroke="var(--cd)" strokeWidth={2.5} />
            <text x={clamp(gmap * BW, 60, BW - 60)} y={52} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--cd)' }}>
              heads share of all flips = MAP
            </text>
          </g>
        )}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: fitting a Gaussian ---------- */

const XD: [number, number] = [-2, 8]

export function GaussFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('mle-fig3', { xs: [1, 2, 4, 5], mu: 1.5, sigma: 1.2 })
  const rng = useRef(mulberry32(3))
  const { xs, mu, sigma } = st
  const n = xs.length
  const fit = gaussMLE(xs)
  const E = sse(xs, mu)
  const ll = gaussLogLik(xs, mu, sigma)
  const llTop = gaussLogLik(xs, fit.mu, sigma)
  const sigHat = Math.sqrt(E / n)
  const peak = normalPdf(mu, mu, sigma)
  const topA = Math.max(0.32, peak * 1.22)
  const sTop = sse(xs, fit.mu) + n * 10
  const setMu = (m: number) => set((q) => ({ ...q, mu: +clamp(m, XD[0] + 0.2, XD[1] - 0.2).toFixed(2) }))
  const k = 2 * sigma * sigma
  const [gmu, gsig] = useGlide([mu, sigma], 0.12)
  const gpeak = normalPdf(gmu, gmu, gsig)
  return (
    <Figure
      no={no}
      title="The peak of the log-likelihood sits above the valley of squared error"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\mu\ \text{(guessed mean)}" value={mu} min={XD[0] + 0.2} max={XD[1] - 0.2} step={0.01} color="var(--ca)" onChange={setMu} />
          <Slider label="\sigma\ \text{(guessed spread)}" value={sigma} min={0.4} max={3} step={0.01} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, sigma: v }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\ell &= -n\\ln(\\ca{\\sigma}\\sqrt{2\\pi}) - \\frac{\\sum(\\cb{x_i}-\\ca{\\mu})^2}{2\\ca{\\sigma}^2}\\\\ &= -${n}\\ln(\\ca{${fmt(sigma)}}\\cdot 2.507) - \\frac{${fmt(E, 2)}}{${fmt(k, 2)}}\\\\ &= ${fmt(ll, 3)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<Key c="cd" name="Sample mean">{'\\bar x'}</Key>, fmt(fit.mu, 3)],
              [<>Sum of squared gaps <M>{'\\textstyle\\sum(x_i-\\mu)^2'}</M></>, fmt(E, 3)],
              [<>Likelihood <M>{'L = e^{\\ell}'}</M></>, <M>{sci(Math.exp(ll))}</M>],
              [<M>{'\\text{best } \\sigma \\text{ for this } \\mu'}</M>, fmt(sigHat, 3)],
            ]}
          />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn" onClick={() => setMu(fit.mu)}>
              <Icon name="target" size={13} /> μ to x̄
            </button>
            <button className="btn" onClick={() => set((q) => ({ ...q, sigma: +clamp(Math.sqrt(sse(q.xs, q.mu) / q.xs.length), 0.4, 3).toFixed(3) }))}>
              σ to best
            </button>
            <button className="btn ghost" disabled={n >= 10} onClick={() => set((q) => ({ ...q, xs: [...q.xs, +(fit.mu + 1.6 * (rng.current() * 2 - 1) * 1.5).toFixed(2)] }))}>
              <Icon name="plus" size={13} /> Point
            </button>
            <button className="btn ghost" disabled={n <= 2} onClick={() => set((q) => ({ ...q, xs: q.xs.slice(0, -1) }))}>
              <Icon name="trash" size={13} /> Point
            </button>
          </div>
          <div className="hint">
            {Math.abs(mu - fit.mu) < 0.02
              ? 'μ = x̄: the top of ℓ and the bottom of the squared error, at the same place. Now change σ: the peak gets sharper or flatter but never moves.'
              : 'Drag μ (or a data point) and watch the red line: as ℓ climbs, squared error falls, and they turn around at the same μ.'}
          </div>
        </>
      }
    >
      <Plot dom={[XD[0], XD[1], 0, topA]} aspect={2.7} maxH={210} label="Data points and the Gaussian; stick heights are each point's density" xlabel="x" ylabel="density">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => normalPdf(x, gmu, gsig), 300)} fill="none" stroke="var(--ca)" strokeWidth={1.8} />
            {xs.map((x, i) => {
              const p = normalPdf(x, gmu, gsig)
              return (
                <g key={i}>
                  <line x1={s.x(x)} x2={s.x(x)} y1={s.y(0)} y2={s.y(p)} stroke="var(--cb)" strokeWidth={2.4} strokeLinecap="round" />
                  <circle cx={s.x(x)} cy={s.y(p)} r={2.6} fill="var(--cb)" />
                </g>
              )
            })}
            <text x={s.x(XD[0]) + 8} y={s.y(topA) + 32} style={{ ...LBL, fill: 'var(--cb)' }}>
              L = product of the blue stick heights = {sciPlain(Math.exp(ll))}
            </text>
            {xs.map((x, i) => (
              <Handle key={i} s={s} x={x} y={topA * 0.035} r={5.5} color="var(--cb)" label={`Data point ${i + 1}`} onMove={(nx) => set((q) => ({ ...q, xs: q.xs.map((v, j) => (j === i ? +nx.toFixed(2) : v)) }))} />
            ))}
            <Handle s={s} x={mu} y={gpeak} color="var(--ca)" shape="diamond" label="mu" onMove={(m) => setMu(m)} />
          </>
        )}
      </Plot>
      <Plot dom={[XD[0], XD[1], llTop - 16, llTop + 2.5]} aspect={4.2} maxH={150} label="Log-likelihood as a function of mu" xlabel="guessed mean μ" ylabel="ℓ(μ)  log-likelihood">
        {(s) => (
          <>
            <path d={fnPath(s, (m) => gaussLogLik(xs, m, gsig), 300)} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
            <line x1={s.x(fit.mu)} x2={s.x(fit.mu)} y1={s.y(llTop - 16)} y2={s.y(llTop + 2.5)} stroke="var(--cd)" strokeDasharray="4 4" />
            <line x1={s.x(gmu)} x2={s.x(gmu)} y1={s.y(llTop - 16)} y2={s.y(llTop + 2.5)} stroke="var(--ca)" strokeOpacity={0.7} />
            <circle cx={s.x(gmu)} cy={s.y(Math.max(gaussLogLik(xs, gmu, gsig), llTop - 15.8))} r={4.5} fill="var(--ca)" />
          </>
        )}
      </Plot>
      <Plot dom={[XD[0], XD[1], 0, sTop]} aspect={4.2} maxH={150} label="Sum of squared errors as a function of mu" xlabel="guessed mean μ" ylabel="Σ(xᵢ − μ)²  squared error">
        {(s) => (
          <>
            <path d={fnPath(s, (m) => sse(xs, m), 300)} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
            <line x1={s.x(fit.mu)} x2={s.x(fit.mu)} y1={s.y(0)} y2={s.y(sTop)} stroke="var(--cd)" strokeDasharray="4 4" />
            <text x={s.x(fit.mu) + 6} y={s.y(0) - 6} style={{ ...LBL, fill: 'var(--cd)' }}>
              x̄ = {fmt(fit.mu, 2)}
            </text>
            <line x1={s.x(gmu)} x2={s.x(gmu)} y1={s.y(0)} y2={s.y(sTop)} stroke="var(--ca)" strokeOpacity={0.7} />
            <circle cx={s.x(gmu)} cy={s.y(Math.min(sse(xs, gmu), sTop * 0.99))} r={4.5} fill="var(--ca)" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <CoinFigure />
    <GaussFigure />
    <PriorFigure />
  </>
)

export default function MLE() {
  return (
    <>
      <Question>
        You flip a coin 10 times and see 7 heads. What is your best estimate of its chance of heads, and what does that have to do with the squared-error loss used to fit models?
      </Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A model with a <Term t="parameter">parameter</Term> can say how probable any dataset is. <Term t="likelihood">Likelihood</Term> turns that around: keep the data you actually saw,
          and ask of each candidate parameter value, “how probable would my data have been if this were the truth?”
        </p>
        <p>
          Maximum likelihood picks the value under which your data would have been most probable. For a coin with heads-probability <M>{'\\ca{\\theta}'}</M>, every head contributes a
          factor <M>{'\\ca{\\theta}'}</M> and every tail a factor <M>{'1-\\ca{\\theta}'}</M>. In Figure 1 those factors are the blue bars; the likelihood is all of them multiplied.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The 10 flips below contain 7 heads. Which <M>{'\\ca{\\theta}'}</M> makes the product of all the bars as large as possible?
          </>
        }
        answer={1}
        why="The best explanation of 7 heads in 10 flips is a coin that lands heads 7 times in 10. Any higher and the 3 tails become too unlikely. Any lower and the 7 heads do."
        options={['θ = 0.5, a fair coin', 'θ = 0.7', 'θ close to 1']}
        reveal="Drag θ across. Raising it lengthens 7 bars but shortens 3; watch where the trade-off balances."
      />
      <CoinFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write the data as <M>{'\\cb{D}'}</M>: <M>{'\\cb{n}'}</M> flips of which <M>{'\\cb{k}'}</M> are heads. The likelihood is the probability of the data, viewed as a function of the
          parameter:
        </p>
        <MB>{'L(\\ca{\\theta}) = P(\\cb{D}\\mid\\ca{\\theta}) = \\prod_{i=1}^{n} p(x_i\\mid\\ca{\\theta}) = \\ca{\\theta}^{\\cb{k}}\\,(1-\\ca{\\theta})^{\\cb{n-k}}'}</MB>
        <p>
          Read: “the likelihood of <M>{'\\theta'}</M> is the product, over all flips, of the probability each flip had”. <M>{'\\prod'}</M> is the multiplication version of{' '}
          <M>{'\\sum'}</M>. The flips are independent, which is why their probabilities multiply.
        </p>
        <p>
          Multiplying many numbers below 1 gives tiny results: 2000 flips of a fair coin give a value near <M>{'10^{-602}'}</M>, which a computer rounds to 0. Taking logs turns the product into a sum (
          <M>{'\\ln(ab) = \\ln a + \\ln b'}</M>):
        </p>
        <MB>{'\\ell(\\ca{\\theta}) = \\ln L(\\ca{\\theta}) = \\cb{k}\\ln\\ca{\\theta} + (\\cb{n-k})\\ln(1-\\ca{\\theta})'}</MB>
        <p>
          Read: “the log-likelihood is <M>k</M> times the log of θ plus <M>n − k</M> times the log of 1 − θ”. Because <M>{'\\ln'}</M> always increases, the peak of <M>{'\\ell'}</M> is at the
          same θ as the peak of <M>L</M>; compare the two curves in Figure 1. The maximum likelihood estimate (MLE) is that peak:
        </p>
        <MB>{'\\cd{\\hat\\theta_{\\text{MLE}}} = \\arg\\max_{\\theta}\\, \\ell(\\theta) = \\frac{\\cb{k}}{\\cb{n}}'}</MB>
        <p>
          <M>{'\\arg\\max'}</M> means “the input that gives the largest output”, and the hat on <M>{'\\hat\\theta'}</M> marks an estimate made from data.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Seven heads in ten flips (the default data in Figure 1). Compare a fair coin with θ = 0.7.</p>
          <ol>
            <li>
              <M>{'L(0.5) = 0.5^{7}\\cdot 0.5^{3} = 0.5^{10} \\approx 0.000977'}</M>.
            </li>
            <li>
              <M>{'L(0.7) = 0.7^{7}\\cdot 0.3^{3} = 0.0824 \\times 0.027 \\approx 0.00222'}</M>.
            </li>
            <li>
              Ratio: <M>{'0.00222/0.000977 \\approx 2.3'}</M>. The data are 2.3 times more probable under θ = 0.7.
            </li>
            <li>
              In logs: <M>{'\\ell(0.7) = 7\\ln 0.7 + 3\\ln 0.3 = -2.497 - 3.612 = -6.109'}</M>, versus <M>{'\\ell(0.5) = 10\\ln 0.5 = -6.931'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1, then drag θ to 0.50 and to 0.70 and read both lines of the live box.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Deriving the MLE: set the slope to zero">
        <p>
          At the top of a smooth hill the slope is zero. That is the flat gold tangent in Figure 1. So differentiate <M>{'\\ell'}</M> and solve for where the derivative vanishes.
        </p>
        <Steps
          rows={[
            ['\\ell(\\theta) = k\\ln\\theta + (n-k)\\ln(1-\\theta)', 'The log-likelihood from §2.'],
            ['\\frac{d\\ell}{d\\theta} = \\frac{k}{\\theta} - \\frac{n-k}{1-\\theta}', 'The derivative of ln θ is 1/θ. For ln(1 − θ) the chain rule adds a factor −1.'],
            ['0 = \\frac{k}{\\theta} - \\frac{n-k}{1-\\theta}', 'At the peak the slope is zero.'],
            ['k(1-\\theta) = (n-k)\\,\\theta', 'Multiply both sides by θ(1 − θ) to clear the fractions.'],
            ['k - k\\theta = n\\theta - k\\theta \\;\\Rightarrow\\; \\hat\\theta = \\frac{k}{n}', 'Expand; the −kθ terms cancel, leaving k = nθ.'],
          ]}
        />
        <p>The answer is the obvious one, the fraction of heads. The method is what matters: the same recipe works for models where the answer is not obvious.</p>
      </Section>

      <Section id="map" no="§5" title="Priors and MAP">
        <p>
          Flip 3 times, get 3 heads, and the MLE is <M>{'3/3 = 1'}</M>: it claims tails are impossible. With so little data that is overconfident. A <Term t="prior">prior</Term> states
          what you believed before the data, and Bayes’ rule combines it with the likelihood into a <Term t="posterior">posterior</Term>:
        </p>
        <MB>{'\\cd{p(\\theta\\mid D)} \\;\\propto\\; \\cb{L(\\theta)}\\;\\ce{p(\\theta)}'}</MB>
        <p>
          Read: “the posterior is proportional to likelihood times prior”. <M>{'\\propto'}</M> means “equal up to a constant that does not depend on θ”. A convenient prior for a
          probability is the Beta distribution, <M>{'\\ce{p(\\theta)} \\propto \\theta^{\\ce{a}-1}(1-\\theta)^{\\ce{b}-1}'}</M>, which has exactly the same form as the likelihood.
        </p>
        <MB>{'\\cd{p(\\theta\\mid D)} \\propto \\theta^{\\cb{k}+\\ce{a}-1}(1-\\theta)^{\\cb{n-k}+\\ce{b}-1}, \\qquad \\cd{\\hat\\theta_{\\text{MAP}}} = \\frac{\\cb{k}+\\ce{a}-1}{\\cb{n}+\\ce{a}+\\ce{b}-2}'}</MB>
        <p>
          MAP (maximum a posteriori) is the peak of the posterior. Compare it with <M>{'k/n'}</M>: the prior acts as <M>{'\\ce{a}-1'}</M> imagined heads and <M>{'\\ce{b}-1'}</M>{' '}
          imagined tails added to the real ones. The bar under Figure 2 draws exactly that.
        </p>
        <PriorFigure no="2" />
        <Deeper title="Deriving the MAP formula">
          <Steps
            rows={[
              ['\\ln p(\\theta\\mid D) = (k+a-1)\\ln\\theta + (n-k+b-1)\\ln(1-\\theta) + C', 'Log of likelihood times prior; the constant C does not depend on θ.'],
              ['\\text{same form as } \\ell \\text{ with } k \\to k+a-1,\\; n \\to n+a+b-2', 'Heads count becomes k + a − 1; total count adds (a − 1) + (b − 1).'],
              ['\\hat\\theta_{\\text{MAP}} = \\frac{k+a-1}{n+a+b-2}', 'Reuse the MLE result k/n with the new counts. No new calculus needed.'],
            ]}
          />
        </Deeper>
      </Section>

      <Section id="gauss" no="§6" title="Fitting a Gaussian: where squared error comes from">
        <p>
          Now the data are real numbers <M>{'\\cb{x_1}, \\dots, \\cb{x_n}'}</M> and the model is a Normal (bell) curve with centre <M>{'\\ca{\\mu}'}</M> and spread{' '}
          <M>{'\\ca{\\sigma}'}</M>. Each point’s “probability” is the height of the bell at that point, its density:
        </p>
        <MB>{'p(\\cb{x}\\mid\\ca{\\mu},\\ca{\\sigma}) = \\frac{1}{\\ca{\\sigma}\\sqrt{2\\pi}}\\exp\\!\\Big(-\\frac{(\\cb{x}-\\ca{\\mu})^2}{2\\ca{\\sigma}^2}\\Big)'}</MB>
        <p>
          The likelihood is the product of these heights: the blue sticks in Figure 3. Take logs and the exponential disappears, because <M>{'\\ln e^{u} = u'}</M>:
        </p>
        <MB>{'\\ell(\\ca{\\mu},\\ca{\\sigma}) = -n\\ln(\\ca{\\sigma}\\sqrt{2\\pi}) \\;-\\; \\frac{1}{2\\ca{\\sigma}^2}\\sum_{i=1}^{n}(\\cb{x_i}-\\ca{\\mu})^2'}</MB>
        <p>
          Read it term by term. The first term does not involve <M>{'\\mu'}</M>. The second is the sum of squared errors, multiplied by a negative constant. So, for any fixed{' '}
          <M>{'\\sigma'}</M>, <strong>making ℓ as large as possible is the same as making the squared error as small as possible</strong>. Figure 3 stacks the two curves on one axis.
        </p>
        <GaussFigure no="3" />
        <Worked title="Worked example: four points">
          <p style={{ margin: 0 }}>
            Data <M>{'1, 2, 4, 5'}</M> (the default in Figure 3).
          </p>
          <ol>
            <li>
              Mean: <M>{'\\bar x = (1+2+4+5)/4 = 3'}</M>.
            </li>
            <li>
              Squared error at <M>{'\\mu = 3'}</M>: <M>{'4 + 1 + 1 + 4 = 10'}</M>. At <M>{'\\mu = 2'}</M> it is <M>{'1 + 0 + 4 + 9 = 14'}</M>, larger.
            </li>
            <li>
              Best spread: <M>{'\\hat\\sigma = \\sqrt{10/4} = \\sqrt{2.5} \\approx 1.581'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press “μ to x̄” and then “σ to best”: the readouts show 3.000, 10.000 and 1.581.</p>
        </Worked>
        <Steps
          rows={[
            ['\\frac{\\partial \\ell}{\\partial \\mu} = \\frac{1}{\\sigma^2}\\sum_i (x_i - \\mu)', 'Differentiate (x_i − μ)²: chain rule gives −2(x_i − μ); the −1/(2σ²) in front turns it into +1/σ².'],
            ['0 = \\sum_i x_i - n\\mu \\;\\Rightarrow\\; \\hat\\mu = \\frac{1}{n}\\sum_i x_i = \\bar x', 'Set the slope to zero and multiply by σ²: the MLE of μ is the sample mean.'],
            ['\\frac{\\partial \\ell}{\\partial \\sigma} = -\\frac{n}{\\sigma} + \\frac{1}{\\sigma^3}\\sum_i (x_i-\\hat\\mu)^2', 'Derivative of −n ln σ is −n/σ; derivative of −S/(2σ²) is +S/σ³.'],
            ['0 = -n\\sigma^2 + \\sum_i (x_i-\\hat\\mu)^2 \\;\\Rightarrow\\; \\hat\\sigma^2 = \\frac{1}{n}\\sum_i (x_i-\\hat\\mu)^2', 'Multiply by σ³: the best variance is the average squared error.'],
          ]}
        />
        <Deeper title="Why σ̂ divides by n, and the n − 1 you may have seen">
          <p style={{ margin: 0 }}>
            The MLE <M>{'\\hat\\sigma^2'}</M> measures spread around <M>{'\\bar x'}</M>, which was chosen to be as close to the data as possible, so it slightly underestimates the true spread
            on average. Dividing by <M>{'n-1'}</M> instead (Bessel’s correction) removes that bias. With large <M>n</M> the difference is negligible; with 4 points the MLE variance (10/4 = 2.5) is 25% smaller than the n − 1 version (10/3 ≈ 3.33).
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Mean squared error is Gaussian maximum likelihood.</strong> Suppose the targets in a linear regression follow <M>{'y = \\vw\\cdot\\vx + b + \\text{noise}'}</M>, with Normal noise of the same spread for every point. By §6,
            maximizing the likelihood of the targets is exactly minimizing <Term t="mse">MSE</Term>.
          </p>
          <p>
            <strong>Cross-entropy is coin-flip maximum likelihood.</strong> A classifier outputs <M>{'\\theta = P(y=1\\mid\\vx)'}</M>. The negative log-likelihood of a label,{' '}
            <M>{'-[y\\ln\\theta + (1-y)\\ln(1-\\theta)]'}</M>, is the binary <Term t="ce">cross-entropy</Term> loss. Language models are trained the same way on next-token probabilities.
          </p>
          <p style={{ margin: 0 }}>
            <strong>L2 regularization is MAP.</strong> A Normal prior on the weights adds <M>{'-\\lambda\\|\\vw\\|^2'}</M> to the log-posterior, which is the L2 penalty. (Under plain gradient descent this is the same as weight decay; under Adam it is not.) A Laplace prior gives
            L1 instead. Regularization is a prior in disguise.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading L(θ) as the probability of θ.</strong> Likelihood is the probability of the <em>data</em> for each θ. Its curve need not have area 1; in Figure 1 its peak is
              around 0.002. A probability over θ needs a prior and Bayes’ rule.
            </>,
            <>
              <strong>Trusting the MLE on tiny data.</strong> Three heads in three flips gives θ̂ = 1. A prior (MAP) or more data fixes this.
            </>,
            <>
              <strong>Thinking the log changes the answer.</strong> Because <M>{'\\ln'}</M> is increasing, <M>{'L'}</M> and <M>{'\\ell'}</M> peak at the same θ. Logs change the numbers and
              make the arithmetic stable, not the winner.
            </>,
            <>
              <strong>Treating MAP as the whole posterior.</strong> MAP is one point, the peak. Two posteriors with the same peak can have very different widths, that is, very different
              uncertainty.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="mle-coin"
          prompt="A coin lands heads 13 times in 20 flips. What is the maximum likelihood estimate of θ?"
          answer={0.65}
          tol={0.001}
          hint="The MLE for a coin is the fraction of heads, k/n."
          solution={<M>{'13/20 = 0.65'}</M>}
        />
        <NumQ
          id="map-coin"
          prompt={
            <>
              Same 7 heads in 10 flips, but with a <M>{'\\text{Beta}(3, 3)'}</M> prior. What is the MAP estimate? Give three decimals.
            </>
          }
          answer={9 / 14}
          tol={0.002}
          hint="MAP = (k + a − 1)/(n + a + b − 2). The prior adds 2 imagined heads and 2 imagined tails."
          solution={
            <>
              <M>{'(7 + 2)/(10 + 4) = 9/14 \\approx 0.643'}</M>, pulled from 0.7 towards 0.5. Check it in Figure 2 with a = b = 3.
            </>
          }
        />
        <MCQ
          id="noise"
          prompt="Training a regression model by minimizing mean squared error is maximum likelihood under which assumption about the noise?"
          choices={[
            { t: 'Normal (Gaussian) noise with constant σ', ok: true, why: 'The Gaussian log-likelihood is a constant minus squared error over 2σ², so maximizing it minimizes squared error.' },
            { t: 'Coin-flip (Bernoulli) noise', why: 'Bernoulli likelihood gives the cross-entropy loss, used for binary classification.' },
            { t: 'No assumption at all', why: 'You can minimize squared error without any assumption, but to call it maximum likelihood you need a noise model, and the one that gives squared error is Gaussian. That is also why it is sensitive to outliers: Gaussians have thin tails.' },
          ]}
        />
        <MCQ
          id="log"
          prompt="Why do we maximize the log-likelihood rather than the likelihood?"
          choices={[
            { t: 'It gives a different, better estimate', why: 'ln is increasing, so both peak at the same parameter.' },
            { t: 'Sums are easier to handle and do not underflow', ok: true, why: 'Logs turn the product over data points into a sum, which is easy to differentiate and stays in a sensible numeric range.' },
            { t: 'The likelihood has no maximum', why: 'It has the same maximum as the log-likelihood, just at a value that may be too small to store.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        MAP gives one best value. Often we want the whole posterior instead, and for real models it has no neat formula. That is what Markov chains are for: a random walk (MCMC) that draws samples
        from any distribution you can evaluate up to a constant.
      </Callout>
    </>
  )
}
