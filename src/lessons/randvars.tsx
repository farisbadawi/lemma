import { useMemo, useRef, useState } from 'react'
import { usePersistent } from '../lib/store'
import { mulberry32 } from '../math/prob'
import { densityHist, freq, intervalProb, makeDist, sampleStats, type Dist, type DistId, type Params } from '../math/randvars'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

const SEED = 2024
const MAX_N = 20000
const DISTS: { v: DistId; l: string }[] = [
  { v: 'bernoulli', l: 'Bernoulli' },
  { v: 'binomial', l: 'Binomial' },
  { v: 'poisson', l: 'Poisson' },
  { v: 'uniform', l: 'Uniform' },
  { v: 'gaussian', l: 'Gaussian' },
  { v: 'exponential', l: 'Exponential' },
]
/** Mean and variance of each family, in symbols. */
const MOMENTS: Record<DistId, [string, string]> = {
  bernoulli: ['\\ca{p}', '\\ca{p}(1-\\ca{p})'],
  binomial: ['\\ca{n}\\ca{p}', '\\ca{n}\\ca{p}(1-\\ca{p})'],
  poisson: ['\\ca{\\lambda}', '\\ca{\\lambda}'],
  uniform: ['\\tfrac{\\ca{a}+\\ca{b}}{2}', '\\tfrac{(\\ca{b}-\\ca{a})^2}{12}'],
  gaussian: ['\\ca{\\mu}', '\\ca{\\sigma}^2'],
  exponential: ['1/\\ca{\\lambda}', '1/\\ca{\\lambda}^2'],
}
const INIT = { id: 'binomial' as DistId, p: 0.3, n: 10, lam: 3, a: -1, b: 2, mu: 0, sigma: 1, rate: 1, cdf: false, q: 3 }

/** Plot window and histogram bins for each family. Continuous windows are fixed so narrowing a curve visibly makes it taller. */
function view(id: DistId, P: Params, d: Dist) {
  if (d.discrete) {
    const hi = id === 'bernoulli' ? 1 : id === 'binomial' ? Math.round(P.n) : Math.max(8, Math.ceil(P.lam + 4 * Math.sqrt(P.lam) + 2))
    let m = 0
    for (let k = 0; k <= hi; k++) m = Math.max(m, d.f(k))
    return { x0: -0.8, x1: hi + 0.8, ymax: Math.min(1.08, Math.ceil((m * 1.3) / 0.05) * 0.05), lo: 0, w: 1, bins: hi + 1, hi }
  }
  if (id === 'uniform') return { x0: -4, x1: 4, ymax: 2.2, lo: -4, w: 0.2, bins: 40, hi: 0 }
  if (id === 'gaussian') return { x0: -6, x1: 6, ymax: 1.45, lo: -6, w: 0.3, bins: 40, hi: 0 }
  return { x0: -0.5, x1: 8, ymax: 3.2, lo: 0, w: 0.2, bins: 40, hi: 0 }
}

/** The PMF or PDF with the current parameter values substituted. */
function formula(id: DistId, P: Params): string {
  const p = `\\ca{${fmt(P.p)}}`
  if (id === 'bernoulli') return `P(X=1) &= ${p},\\quad P(X=0) = ${fmt(1 - P.p)}`
  if (id === 'binomial') return `P(X=k) &= \\tbinom{\\ca{${Math.round(P.n)}}}{k}\\,${p}^{k}\\,(${fmt(1 - P.p)})^{\\ca{${Math.round(P.n)}}-k}`
  if (id === 'poisson') return `P(X=k) &= \\dfrac{\\ca{${fmt(P.lam, 1)}}^{k}\\,e^{-\\ca{${fmt(P.lam, 1)}}}}{k!}`
  if (id === 'uniform') return `f(x) &= \\dfrac{1}{\\ca{${fmt(P.b, 1)}}-(\\ca{${fmt(P.a, 1)}})} = ${fmt(1 / (P.b - P.a), 3)}\\ \\text{on } [\\ca{${fmt(P.a, 1)}}, \\ca{${fmt(P.b, 1)}}]`
  if (id === 'gaussian') return `f(x) &= \\dfrac{1}{\\ca{${fmt(P.sigma)}}\\sqrt{2\\pi}}\\,e^{-(x-\\ca{${fmt(P.mu)}})^2/(2\\cdot\\ca{${fmt(P.sigma)}}^2)}`
  return `f(x) &= \\ca{${fmt(P.rate)}}\\,e^{-\\ca{${fmt(P.rate)}}\\,x}\\quad (x \\ge 0)`
}

export function ExplorerFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('randvars', INIT)
  const d = makeDist(st.id, st)
  const v = view(st.id, st, d)
  // The drawn curve glides to new parameters on jumps (Reset, typed values); readouts always use the exact values.
  const gp = useGlide([st.p, st.n, st.lam, st.a, st.b, st.mu, st.sigma, st.rate], 0.6)
  const dv = makeDist(st.id, { p: gp[0], n: gp[1], lam: gp[2], a: gp[3], b: gp[4], mu: gp[5], sigma: gp[6], rate: gp[7] })
  const key = `${st.id}|${st.p}|${st.n}|${st.lam}|${st.a}|${st.b}|${st.mu}|${st.sigma}|${st.rate}`
  // Samples live in a ref (many draws per frame while playing); `bump` re-renders. A new distribution starts a fresh seeded stream.
  const pool = useRef({ key: '', xs: [] as number[], r: mulberry32(SEED) })
  if (pool.current.key !== key) pool.current = { key, xs: [], r: mulberry32(SEED) }
  const [, bump] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(12)
  const xs = pool.current.xs
  const N = xs.length
  const draw = (m: number) => {
    const P = pool.current
    for (let i = 0; i < m && P.xs.length < MAX_N; i++) P.xs.push(d.sample(P.r))
    bump((c) => c + 1)
  }
  const clear = () => {
    pool.current = { key, xs: [], r: mulberry32(SEED) }
    setPlaying(false)
    bump((c) => c + 1)
  }
  useLoop(() => (pool.current.xs.length >= MAX_N ? setPlaying(false) : draw(Math.max(1, Math.floor(pool.current.xs.length / 40)))), playing, speed)
  const stats = useMemo(() => sampleStats(xs), [key, N]) // eslint-disable-line react-hooks/exhaustive-deps
  const hist = useMemo(() => (d.discrete ? freq(xs, d.kmax) : densityHist(xs, v.lo, v.w, v.bins)), [key, N]) // eslint-disable-line react-hooks/exhaustive-deps
  const q = d.discrete ? Math.max(0, Math.min(v.hi, Math.round(st.q))) : Math.max(v.x0, Math.min(v.x1, st.q))
  const sd = Math.sqrt(d.variance)
  const yTop = st.cdf ? 1.1 : v.ymax
  const peak = d.discrete ? 0 : d.f(st.id === 'exponential' ? 0 : d.mean)
  const sorted = useMemo(() => (st.cdf && !d.discrete ? [...xs].sort((p, q) => p - q) : []), [key, N, st.cdf]) // eslint-disable-line react-hooks/exhaustive-deps
  // Empirical CDF: the share of samples at or below x (binary search in the sorted samples).
  const ecdf = (x: number) => {
    if (!N) return 0
    if (d.discrete) return hist.slice(0, Math.floor(x) + 1).reduce((s, h) => s + h, 0)
    let lo = 0
    let hi = sorted.length
    while (lo < hi) {
      const m = (lo + hi) >> 1
      if (sorted[m] <= x) lo = m + 1
      else hi = m
    }
    return lo / N
  }
  const set1 = (k: keyof Params, val: number) => set((s) => ({ ...s, [k]: val }))
  return (
    <Figure
      no={no}
      title="A distribution, and samples drawn from it"
      actions={
        <button className="btn ghost" onClick={() => (reset(), clear())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.id} label="Distribution" options={DISTS} onChange={(id) => set((s) => ({ ...s, id, q: id === 'bernoulli' ? 1 : id === 'exponential' ? 1 : s.q }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${formula(st.id, st)}\\\\ \\E[X] &= ${MOMENTS[st.id][0]} = \\cd{${fmt(d.mean, 3)}}\\\\ \\mathrm{Var}(X) &= ${MOMENTS[st.id][1]} = \\cd{${fmt(d.variance, 3)}}\\end{aligned}`, true) }} />
          {(st.id === 'bernoulli' || st.id === 'binomial') && <Slider label="p\ \text{(chance of success)}" value={st.p} min={0} max={1} color="var(--ca)" onChange={(x) => set1('p', x)} />}
          {st.id === 'binomial' && <Slider label="n\ \text{(number of trials)}" value={st.n} min={1} max={30} step={1} digits={0} color="var(--ca)" onChange={(x) => set1('n', x)} />}
          {st.id === 'poisson' && <Slider label="\lambda\ \text{(average count)}" value={st.lam} min={0.2} max={12} step={0.1} digits={1} color="var(--ca)" onChange={(x) => set1('lam', x)} />}
          {st.id === 'uniform' && (
            <>
              <Slider label="a\ \text{(lowest value)}" value={st.a} min={-3.5} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(x) => set1('a', Math.min(x, +(st.b - 0.5).toFixed(1)))} />
              <Slider label="b\ \text{(highest value)}" value={st.b} min={-3} max={3.5} step={0.1} digits={1} color="var(--ca)" onChange={(x) => set1('b', Math.max(x, +(st.a + 0.5).toFixed(1)))} />
            </>
          )}
          {st.id === 'gaussian' && (
            <>
              <Slider label="\mu\ \text{(mean, the centre)}" value={st.mu} min={-3} max={3} step={0.05} color="var(--ca)" onChange={(x) => set1('mu', x)} />
              <Slider label="\sigma\ \text{(spread)}" value={st.sigma} min={0.3} max={2.5} step={0.05} color="var(--ca)" onChange={(x) => set1('sigma', x)} />
            </>
          )}
          {st.id === 'exponential' && <Slider label="\lambda\ \text{(rate)}" value={st.rate} min={0.4} max={3} step={0.05} color="var(--ca)" onChange={(x) => set1('rate', x)} />}
          <Readout
            rows={[
              [<>Mean: <span className="c-d">theory</span> vs <span className="c-b">samples</span></>, <><span className="c-d">{fmt(d.mean, 3)}</span> vs <span className="c-b">{N ? fmt(stats.mean, 3) : '…'}</span></>],
              [<>Variance: <span className="c-d">theory</span> vs <span className="c-b">samples</span></>, <><span className="c-d">{fmt(d.variance, 3)}</span> vs <span className="c-b">{N ? fmt(stats.variance, 3) : '…'}</span></>],
              [<Key c="ce" name={d.discrete ? 'Chance of exactly this value' : 'Density at this value'}>{d.discrete ? `P(X=${q})` : `f(${fmt(q, 2)})`}</Key>, fmt(d.f(q), 4)],
              [<Key c="ce" name="Chance of this value or less">{`F(${d.discrete ? q : fmt(q, 2)}) = P(X\\le ${d.discrete ? q : fmt(q, 2)})`}</Key>, fmt(d.F(q), 4)],
            ]}
          />
          <div className="hint">
            {d.discrete
              ? 'Discrete: each bar height is a probability, and the bars add up to 1.'
              : `Continuous: the curve is a density. Area under it is probability; its peak here is ${fmt(peak, 2)}${peak > 1 ? ', above 1, which is allowed' : ''}.`}{' '}
            Green is the true mean and ±1 standard deviation; blue is what your samples say.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(b) => setPlaying(b && N < MAX_N)} onStep={() => draw(1)} stepLabel="Sample" onReset={clear} speed={speed} onSpeed={setSpeed} counter={`N = ${N.toLocaleString()}`} />
          <button className="btn" onClick={() => draw(1000)} disabled={N >= MAX_N}>
            <Icon name="plus" size={13} /> 1,000
          </button>
          <Toggle checked={st.cdf} onChange={(cdf) => set((s) => ({ ...s, cdf }))}>
            Show the CDF instead
          </Toggle>
        </>
      }
    >
      <Plot dom={[v.x0, v.x1, -0.06 * yTop, yTop]} aspect={1.7} maxH={420} label="Distribution with a histogram of samples" xlabel="x" ylabel={st.cdf ? 'F(x)' : d.discrete ? 'P(X = x)' : 'density f(x)'}>
        {(s) => {
          const px = (u: number) => s.x(u) - s.x(0)
          const stepPts = (F: (x: number) => number) => {
            const pts: number[][] = [[v.x0, 0]]
            for (let k = 0; k <= v.hi; k++) pts.push([k, F(k - 1)], [k, F(k)])
            pts.push([v.x1, F(v.hi)])
            return pts
          }
          const fine = Array.from({ length: 241 }, (_, i) => v.x0 + ((v.x1 - v.x0) * i) / 240)
          const last = N ? xs[N - 1] : null
          return (
            <>
              <style>{'@keyframes rvdrop{from{transform:translateY(var(--dy));opacity:.2}to{transform:none;opacity:1}}.rv-drop{animation:rvdrop .5s cubic-bezier(.4,0,.9,.6)}.rv-drop.fast{animation-duration:.18s}@media (prefers-reduced-motion:reduce){.rv-drop{animation:none}}'}</style>
              {!st.cdf && d.discrete && hist.slice(0, v.hi + 1).map((h, k) => <rect key={k} x={s.x(k - 0.28)} y={s.y(h)} width={px(0.56)} height={Math.max(0, s.y(0) - s.y(h))} fill="var(--cb)" fillOpacity={0.6} />)}
              {!st.cdf && !d.discrete && hist.map((h, i) => <rect key={i} x={s.x(v.lo + i * v.w) + 0.5} y={s.y(h)} width={px(v.w) - 1} height={Math.max(0, s.y(0) - s.y(h))} fill="var(--cb)" fillOpacity={0.35} />)}
              {!st.cdf && d.discrete && Array.from({ length: v.hi + 1 }, (_, k) => <rect key={k} x={s.x(k - 0.4)} y={s.y(dv.f(k))} width={px(0.8)} height={Math.max(0, s.y(0) - s.y(dv.f(k)))} fill="none" stroke="var(--ink)" strokeWidth={1.4} />)}
              {!st.cdf && !d.discrete && (
                <>
                  <path d={pathOf(s, [[v.x0, 0], ...fine.map((x) => [x, dv.f(x)]), [v.x1, 0]]) + 'Z'} fill="var(--ink)" fillOpacity={0.05} />
                  <path d={fnPath(s, dv.f, 480)} fill="none" stroke="var(--ink)" strokeWidth={1.8} />
                </>
              )}
              {st.cdf && N > 0 && <path d={pathOf(s, d.discrete ? stepPts(ecdf) : fine.map((x) => [x, ecdf(x)]))} fill="none" stroke="var(--cb)" strokeWidth={2} />}
              {st.cdf && <path d={d.discrete ? pathOf(s, stepPts(dv.F)) : fnPath(s, dv.F, 480)} fill="none" stroke="var(--ink)" strokeWidth={1.8} strokeDasharray={N ? '6 4' : undefined} />}
              <line x1={s.x(d.mean)} x2={s.x(d.mean)} y1={s.y(0)} y2={s.y(yTop * 0.94)} stroke="var(--cd)" strokeWidth={1.6} />
              <path d={`M${s.x(d.mean - sd)} ${s.y(yTop * 0.9) - 5}v10M${s.x(d.mean - sd)} ${s.y(yTop * 0.9)}H${s.x(d.mean + sd)}M${s.x(d.mean + sd)} ${s.y(yTop * 0.9) - 5}v10`} stroke="var(--cd)" strokeWidth={1.6} fill="none" />
              <text x={s.x(d.mean) + 5} y={s.y(yTop * 0.94) + 2} style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cd)' }}>μ ± σ</text>
              {N > 0 && (
                <g>
                  <line x1={s.x(stats.mean)} x2={s.x(stats.mean)} y1={s.y(0)} y2={s.y(yTop * 0.8)} stroke="var(--cb)" strokeWidth={1.4} strokeDasharray="5 4" />
                  <text x={s.x(stats.mean) - 5} y={s.y(yTop * 0.8) + 4} textAnchor="end" style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cb)' }}>x̄</text>
                </g>
              )}
              {last !== null && (
                <g key={N} className={N <= 60 && !playing ? 'rv-drop' : N <= 60 ? 'rv-drop fast' : undefined} style={{ ['--dy' as string]: `${s.pad.t - s.y(0)}px` }}>
                  <circle cx={s.x(last)} cy={s.y(0)} r={6} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={2} />
                  <text x={s.x(last)} y={s.y(0) - 12} textAnchor="middle" style={{ font: '500 11.5px var(--mono)', fill: 'var(--cb)' }}>
                    {d.discrete ? last : fmt(last, 2)}
                  </text>
                </g>
              )}
              <line x1={s.x(q)} x2={s.x(q)} y1={s.y(0)} y2={s.y(st.cdf ? d.F(q) : d.f(q))} stroke="var(--ce)" strokeWidth={1.4} strokeDasharray="3 3" />
              <circle cx={s.x(q)} cy={s.y(st.cdf ? d.F(q) : d.f(q))} r={4} fill="var(--ce)" />
              <Handle s={s} x={q} y={0} color="var(--ce)" shape="diamond" r={6} label="Query value x" onMove={(x) => set((p) => ({ ...p, q: d.discrete ? Math.round(x) : +x.toFixed(2) }))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

export function AreaFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('randvars-area', { cont: false, p: 0.5, sigma: 1, da: 3, db: 6, ca: -1, cb: 1 })
  const d = st.cont ? makeDist('gaussian', { ...INIT, mu: 0, sigma: st.sigma }) : makeDist('binomial', { ...INIT, n: 10, p: st.p })
  const [a0, b0] = st.cont ? [st.ca, st.cb] : [st.da, st.db]
  const a = Math.min(a0, b0)
  const b = Math.max(a0, b0)
  const P = intervalProb(d, a, b)
  const dom: [number, number, number, number] = st.cont ? [-4, 4, -0.12, 2.1] : [-0.8, 10.8, -0.04, 0.66]
  const ks = Array.from({ length: 11 }, (_, k) => k).filter((k) => k >= a - 1e-9 && k <= b + 1e-9)
  const terms = ks.length > 5 ? [...ks.slice(0, 2).map((k) => fmt(d.f(k), 3)), '\\cdots', fmt(d.f(ks[ks.length - 1]), 3)] : ks.map((k) => fmt(d.f(k), 3))
  const eq = st.cont
    ? `P(\\ca{${fmt(a)}}\\le X\\le\\ca{${fmt(b)}}) &= F(\\ca{${fmt(b)}}) - F(\\ca{${fmt(a)}})\\\\ &= ${fmt(d.F(b), 3)} - ${fmt(d.F(a), 3)} = \\cd{${fmt(P, 3)}}`
    : `P(\\ca{${fmt(a, 1)}}\\le X\\le\\ca{${fmt(b, 1)}}) &= ${ks.length ? ks.map((k) => `p(${k})`).slice(0, 3).join('+') + (ks.length > 3 ? '+\\cdots' : '') : '0'}\\\\ &= ${terms.length ? terms.join('+') : '0'} = \\cd{${fmt(P, 3)}}`
  const which = (k: 'a' | 'b') => (st.cont ? (k === 'a' ? 'ca' : 'cb') : k === 'a' ? 'da' : 'db')
  return (
    <Figure
      no={no}
      title="Probability: bar height for discrete, area for continuous"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${eq}\\end{aligned}`, true) }} />
          {st.cont ? (
            <Slider label="\sigma\ \text{(spread)}" value={st.sigma} min={0.2} max={2} step={0.05} color="var(--ca)" onChange={(sigma) => set((s) => ({ ...s, sigma }))} />
          ) : (
            <Slider label="p\ \text{(chance of success)}" value={st.p} min={0.05} max={0.95} color="var(--ca)" onChange={(p) => set((s) => ({ ...s, p }))} />
          )}
          <Readout
            rows={
              st.cont
                ? [
                    ['Width b − a', fmt(b - a, 2)],
                    [<M>{'\\text{height } f\\big(\\tfrac{a+b}{2}\\big)'}</M>, fmt(d.f((a + b) / 2), 3)],
                    ['height × width', fmt(d.f((a + b) / 2) * (b - a), 3)],
                    [<M>{'\\text{peak } f(0)'}</M>, fmt(d.f(0), 3)],
                  ]
                : [
                    ['Bars inside [a, b]', String(ks.length)],
                    ['Sum of all 11 bars', fmt(intervalProb(d, 0, 10), 3)],
                  ]
            }
          />
          <div className="hint">
            {st.cont
              ? 'Drag b onto a. The width goes to 0, so the area does too, while the curve stays above 0. For a continuous variable every single value has probability 0. Shrink σ and the peak passes 1: density is not probability.'
              : 'Each bar is a probability on its own. Drag b across a whole number and the total jumps by one full bar.'}
          </div>
        </>
      }
      foot={
        <Seg
          value={st.cont ? 'c' : 'd'}
          label="Variable type"
          options={[
            { v: 'd', l: 'Discrete: binomial, n = 10' },
            { v: 'c', l: 'Continuous: Gaussian, μ = 0' },
          ]}
          onChange={(k) => set((s) => ({ ...s, cont: k === 'c' }))}
        />
      }
    >
      <Plot dom={dom} aspect={1.8} maxH={380} label="Probability of an interval" xlabel="x" ylabel={st.cont ? 'density f(x)' : 'P(X = x)'}>
        {(s) => (
          <>
            <rect x={s.x(a)} y={s.y(dom[3])} width={s.x(b) - s.x(a)} height={s.y(0) - s.y(dom[3])} fill="var(--ca)" fillOpacity={0.05} />
            {st.cont ? (
              <>
                <path d={pathOf(s, [[a, 0], ...Array.from({ length: 161 }, (_, i) => a + ((b - a) * i) / 160).map((x) => [x, d.f(x)]), [b, 0]]) + 'Z'} fill="var(--cd)" fillOpacity={0.4} />
                <path d={fnPath(s, d.f, 400)} fill="none" stroke="var(--ink)" strokeWidth={2.2} />
              </>
            ) : (
              Array.from({ length: 11 }, (_, k) => {
                const on = ks.includes(k)
                return <rect key={k} x={s.x(k - 0.38)} y={s.y(d.f(k))} width={s.x(0.76) - s.x(0)} height={Math.max(0, s.y(0) - s.y(d.f(k)))} fill={on ? 'var(--cd)' : 'none'} fillOpacity={0.7} stroke={on ? 'var(--cd)' : 'var(--ink)'} strokeWidth={1.4} />
              })
            )}
            {[a, b].map((x, i) => <line key={i} x1={s.x(x)} x2={s.x(x)} y1={s.y(0)} y2={s.y(dom[3])} stroke="var(--ca)" strokeDasharray="4 4" />)}
            <Handle s={s} x={a0} y={0} color="var(--ca)" shape="diamond" r={6} label="Interval end a" onMove={(x) => set((q) => ({ ...q, [which('a')]: +x.toFixed(2) }))} />
            <Handle s={s} x={b0} y={0} color="var(--ca)" shape="diamond" r={6} label="Interval end b" onMove={(x) => set((q) => ({ ...q, [which('b')]: +x.toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ExplorerFigure />
    <AreaFigure />
  </>
)

export default function RandVars() {
  return (
    <>
      <Question>A spam filter says “spam, with probability 0.83”. What exactly is it predicting, and how do you describe a quantity you cannot predict exactly?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <b>random variable</b> is a number whose value is decided by chance: the number of heads in 10 flips, tomorrow’s rainfall, whether an email is spam (1) or not (0). Before the
          chance event happens you cannot know the value, but you can say which values are possible and how likely each one is. That list of possibilities with their likelihoods is the
          variable’s <b>distribution</b>.
        </p>
        <p>
          There are two kinds. A <b>discrete</b> variable takes separate values you can count (0, 1, 2, …), and each value gets a probability you can draw as a bar. A <b>continuous</b>{' '}
          variable can land anywhere in a range (like 1.7302…), and its distribution is a smooth curve where probability is <em>area</em>, not height.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The default is a binomial: count the successes in <M>{'n = 10'}</M> tries, each succeeding with chance <M>{'p = 0.3'}</M>. Press Play and let a few thousand samples pile up. Where
            will the tallest blue bar end up?
          </>
        }
        answer={0}
        options={['At 3', 'At 5, the middle', 'At 10']}
        reveal="With 30% success, 10 tries give about 3 successes on average. The histogram converges to the outlined PMF, which peaks at 3."
      />
      <ExplorerFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write a random variable as a capital letter <M>X</M> and a particular value it might take as lowercase <M>x</M>. For a discrete variable the <b>probability mass function</b> (PMF)
          gives each value’s probability, and these must add to 1:
        </p>
        <MB>{'p(x) = P(X = x), \\qquad \\sum_{x} p(x) = 1'}</MB>
        <p>
          Read: “little <M>p</M> of <M>x</M> is the probability that <M>X</M> equals <M>x</M>, and summing over every possible <M>x</M> gives 1.” These are the outlined bars in Figure 1.
        </p>
        <p>
          A continuous variable has a <b>probability density function</b> (PDF) <M>f(x)</M>. Probability is the area under it between two points, written with an integral sign{' '}
          <M>{'\\int'}</M> (a stretched S for “sum of thin slices”):
        </p>
        <MB>{'P(\\ca{a} \\le X \\le \\ca{b}) = \\int_{\\ca{a}}^{\\ca{b}} f(x)\\,dx, \\qquad \\int_{-\\infty}^{\\infty} f(x)\\,dx = 1'}</MB>
        <p>
          Read: “the chance <M>X</M> lands between <M>a</M> and <M>b</M> is the area under <M>f</M> between them, and the total area is 1.” Both kinds share the <b>cumulative distribution
          function</b> (CDF) <M>{'F(x) = P(X \\le x)'}</M>, the probability of landing at or below <M>x</M>. It climbs from 0 to 1; toggle it on in Figure 1.
        </p>
        <p>Two numbers summarize a distribution. The mean is the probability-weighted average value; the variance is the average squared distance from that mean:</p>
        <MB>{'\\cd{\\mu} = \\E[X] = \\sum_x x\\,p(x), \\qquad \\cd{\\sigma^2} = \\mathrm{Var}(X) = \\sum_x (x - \\mu)^2\\,p(x)'}</MB>
        <p>
          (For continuous variables replace <M>{'\\sum'}</M> by <M>{'\\int'}</M> and <M>{'p(x)'}</M> by <M>{'f(x)\\,dx'}</M>.) The square root <M>{'\\sigma'}</M> is the{' '}
          <b>standard deviation</b>, the typical distance from the mean, drawn as the green bracket.
        </p>
      </Section>

      <Predict
        prompt={<>In Figure 2, switch to the Gaussian and drag the two diamonds together until they meet. What happens to the probability?</>}
        answer={0}
        options={['It shrinks to 0', 'It becomes the curve height there', 'It stays the same']}
        reveal="Probability is area, and a strip of zero width has zero area, however tall the curve is."
      />
      <AreaFigure no="2" />

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Ten tries, each succeeding with chance 0.3 (Figure 1’s default). What is <M>{'P(X = 3)'}</M>?
          </p>
          <ol>
            <li>
              Ways to place 3 successes among 10 tries: <M>{'\\binom{10}{3} = \\frac{10\\cdot 9\\cdot 8}{3\\cdot 2\\cdot 1} = 120'}</M>.
            </li>
            <li>
              Chance of any one such arrangement: <M>{'0.3^3 \\times 0.7^7 = 0.027 \\times 0.0823543 = 0.00222'}</M>.
            </li>
            <li>
              Multiply: <M>{'120 \\times 0.00222 \\approx 0.267'}</M>. Mean <M>{'np = 3'}</M>, variance <M>{'np(1-p) = 2.1'}</M>, so <M>{'\\sigma \\approx 1.45'}</M>.
            </li>
            <li>
              Continuous check: for a standard Gaussian (<M>{'\\mu = 0, \\sigma = 1'}</M>), <M>{'P(-1 \\le X \\le 1) = F(1) - F(-1) = 0.841 - 0.159 = 0.683'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Reset Figure 1 and drag the violet diamond to 3: the readout shows 0.2668. Reset Figure 2, switch to the Gaussian, and the green area reads 0.683.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Deriving a mean and a variance">
        <p>
          The simplest variable is a Bernoulli: 1 with probability <M>p</M>, 0 otherwise (one coin flip, one email being spam). Apply the definitions directly:
        </p>
        <Steps
          rows={[
            ['\\E[X] = 0\\cdot(1-p) + 1\\cdot p = p', 'Mean: each value times its probability, added. Only two values exist.'],
            ['\\mathrm{Var}(X) = (0-p)^2(1-p) + (1-p)^2\\,p', 'Variance: each squared distance from the mean p, times its probability.'],
            ['= p(1-p)\\,\\big[\\,p + (1-p)\\,\\big]', 'Both terms contain p(1 − p); pull it out front.'],
            ['= p(1-p)', 'The bracket is 1. Spread is largest at p = 0.5 and zero at p = 0 or 1 (no uncertainty).'],
          ]}
        />
        <p>
          A binomial count is <M>n</M> independent Bernoulli flips added up. Means add, and for independent flips variances add too (the
          expectation lesson shows why), giving <M>{'np'}</M> and <M>{'np(1-p)'}</M>.
        </p>
        <Deeper title="Where the binomial formula comes from">
          <Steps
            rows={[
              ['P(\\text{one particular sequence}) = p^k(1-p)^{n-k}', 'Independent tries multiply: k factors of p for the successes, n − k factors of 1 − p for the failures.'],
              ['\\#\\text{sequences with } k \\text{ successes} = \\binom{n}{k} = \\frac{n!}{k!\\,(n-k)!}', 'Choose which k of the n positions hold the successes.'],
              ['P(X=k) = \\binom{n}{k}\\,p^k(1-p)^{n-k}', 'Different sequences cannot happen together, so their probabilities add: count × each one’s probability.'],
            ]}
          />
        </Deeper>
        <Deeper title="The Poisson as many rare chances">
          <p>
            Split an hour into <M>n</M> tiny slots, each with a small chance <M>{'\\lambda/n'}</M> of an event (a click, a server request). The count is binomial with mean <M>{'\\lambda'}</M>. As{' '}
            <M>n</M> grows the binomial PMF approaches the Poisson PMF <M>{'\\lambda^k e^{-\\lambda}/k!'}</M>. Try it: Binomial with <M>{'n = 30, p = 0.1'}</M>, then Poisson with{' '}
            <M>{'\\lambda = 3'}</M>. The bars nearly match, and the waiting time between such events is exponential.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>A classifier outputs a distribution’s parameter.</strong> Logistic regression’s <Term t="sigmoid">sigmoid</Term> output is the <M>p</M> of a Bernoulli; a softmax
            outputs the probabilities of a categorical (Bernoulli with more than two outcomes). Binary cross-entropy is just <M>{'-\\log p(y)'}</M> under that Bernoulli.
          </p>
          <p>
            <strong>Losses encode a noise distribution.</strong> Mean squared error is what you get by assuming Gaussian noise around the prediction; Poisson regression models counts such
            as clicks per hour.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Sampling is everywhere.</strong> Weights are initialized from Gaussian or uniform draws, dropout flips a Bernoulli coin per unit, and diffusion models generate images
            starting from Gaussian noise.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading density as probability.</strong> <M>{'f(x) = 1.6'}</M> is fine for a narrow Gaussian. Probabilities come from areas, which never exceed 1.
            </>,
            <>
              <strong>Asking for an exact value of a continuous variable.</strong> <M>{'P(X = 2) = 0'}</M> for a continuous <M>X</M>. Ask for an interval such as{' '}
              <M>{'P(1.95 \\le X \\le 2.05)'}</M>.
            </>,
            <>
              <strong>Expecting a small sample to match the curve.</strong> With 20 draws the histogram is ragged. Sampling noise shrinks slowly, roughly like <M>{'1/\\sqrt N'}</M>.
            </>,
            <>
              <strong>Mixing up σ and σ².</strong> <M>{'\\mathcal N(\\mu, \\sigma^2)'}</M> lists the variance, but most code (for example a <code>scale</code> argument) wants the standard
              deviation σ.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="binom"
          prompt={
            <>
              Four fair coin flips. What is the probability of exactly 2 heads?
            </>
          }
          answer={0.375}
          tol={0.001}
          hint="Count the arrangements of 2 heads among 4 flips (4 choose 2), then multiply by the probability of any one sequence, 0.5⁴."
          solution={<M>{'\\binom{4}{2}\\,0.5^4 = 6/16 = 0.375'}</M>}
        />
        <NumQ
          id="unif"
          prompt={
            <>
              <M>X</M> is uniform on <M>{'[0, 0.5]'}</M>. What is the height of its density <M>{'f(x)'}</M> inside the interval?
            </>
          }
          answer={2}
          tol={0.001}
          hint="The density is a flat rectangle of width 0.5. Its area must be 1."
          solution={
            <>
              <M>{'\\text{height} \\times 0.5 = 1'}</M>, so the height is 2. A density above 1 is fine; set Uniform with a narrow interval in Figure 1 to see it.
            </>
          }
        />
        <MCQ
          id="point"
          prompt={
            <>
              <M>X</M> is Gaussian with <M>{'\\mu = 0, \\sigma = 1'}</M>. What is <M>{'P(X = 0.7)'}</M>?
            </>
          }
          choices={[
            { t: <M>{'f(0.7) \\approx 0.31'}</M>, why: 'That is the density height, not a probability. Probability needs a width to make an area.' },
            { t: '0', ok: true, why: 'A single point is an interval of width 0, so its area is 0. Only intervals carry probability for continuous variables.' },
            { t: <M>{'F(0.7) \\approx 0.76'}</M>, why: 'That is P(X ≤ 0.7), the probability of everything at or below 0.7.' },
          ]}
        />
        <MCQ
          id="noise"
          prompt={<>You draw 30 samples from a binomial with n = 10, p = 0.5, and the tallest histogram bar is at 4 instead of 5. What does this tell you?</>}
          choices={[
            { t: 'The sampler is broken', why: 'Thirty samples are too few to expect the histogram to match the PMF bar by bar.' },
            { t: 'The true mean is about 4', why: 'The mean is np = 5 by definition of the distribution you sampled from; the sample is what fluctuates.' },
            { t: 'Nothing worrying: small samples are noisy', ok: true, why: 'P(4) = 0.205 and P(5) = 0.246 are close, so with 30 draws either can win. Press Play in Figure 1 and watch the bars settle.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        One random variable at a time is rarely enough: weather and umbrellas, pixels and labels. The lesson on joint distributions puts two variables in one table and asks how knowing one changes the other.
      </Callout>
    </>
  )
}
