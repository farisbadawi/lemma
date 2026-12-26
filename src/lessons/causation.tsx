import { useMemo, useRef, useState } from 'react'
import { KIDNEY, TEMP, bands, confounded, drawIntervals, fit, overallRate, partialCorr, pearson, tQuantile, withinCorr, zQuantile, type CI } from '../math/causation'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { REDUCED, useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`
const tempColor = (u: number) => `color-mix(in oklab, var(--ca) ${Math.round(u * 100)}%, var(--cb))`
const N_DAYS = 150

/* ---------- Figure 1: a confounder ---------- */

function Dag({ beta }: { beta: number }) {
  const ar = (x1: number, y1: number, x2: number, y2: number, col: string, w: number, dash?: string) => {
    const L = Math.hypot(x2 - x1, y2 - y1)
    const ux = (x2 - x1) / L
    const uy = (y2 - y1) / L
    return (
      <g>
        <line x1={x1} y1={y1} x2={x2 - ux * 6} y2={y2 - uy * 6} stroke={col} strokeWidth={w} strokeDasharray={dash} />
        <path d={`M${x2} ${y2}L${x2 - ux * 9 - uy * 4.5} ${y2 - uy * 9 + ux * 4.5}L${x2 - ux * 9 + uy * 4.5} ${y2 - uy * 9 - ux * 4.5}Z`} fill={col} />
      </g>
    )
  }
  const txt = { font: '600 11.5px var(--sans)' }
  return (
    <svg viewBox="0 0 250 118" width="100%" role="img" aria-label="Causal diagram: temperature causes ice cream sales and drownings" style={{ display: 'block' }}>
      <defs>
        <linearGradient id="dag-temp" x1="0" x2="1">
          <stop offset="0" stopColor="var(--cb)" />
          <stop offset="1" stopColor="var(--ca)" />
        </linearGradient>
      </defs>
      {ar(110, 30, 52, 82, 'var(--ink-3)', 1.4)}
      {ar(140, 30, 198, 82, 'var(--ink-3)', 1.4)}
      {ar(88, 98, 160, 98, beta > 0 ? 'var(--cc)' : 'var(--ink-4)', 0.8 + beta * 9, beta > 0 ? undefined : '3 4')}
      <rect x={78} y={6} width={94} height={24} rx={12} fill="url(#dag-temp)" opacity={0.9} />
      <text x={125} y={22} textAnchor="middle" style={{ ...txt, fill: 'var(--sheet)' }}>
        Temperature
      </text>
      <text x={42} y={102} textAnchor="middle" style={{ ...txt, fill: 'var(--ink)' }}>
        Ice cream
      </text>
      <text x={206} y={102} textAnchor="middle" style={{ ...txt, fill: 'var(--ink)' }}>
        Drownings
      </text>
      <text x={124} y={90} textAnchor="middle" style={{ font: 'italic 12px var(--serif)', fill: beta > 0 ? 'var(--cc)' : 'var(--ink-3)' }}>
        β = {beta.toFixed(2)}
      </text>
    </svg>
  )
}

export function ConfounderFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('causation-fig1', { strat: false, k: 5, beta: 0 })
  const { T, ice, drown } = useMemo(() => confounded(N_DAYS, st.beta), [st.beta])
  const k = st.k
  const g = useMemo(() => bands(T, k, ...TEMP), [T, k])
  const all = fit(ice, drown)
  const rAll = pearson(ice, drown)
  const rWithin = withinCorr(ice, drown, g)
  const rPartial = partialCorr(ice, drown, T)
  // One segment per band. Unsplit, every segment lies on the overall line; split, each tilts to its own band's fit.
  const segs = Array.from({ length: k }, (_, j) => {
    const idx = g.map((v, i) => (v === j ? i : -1)).filter((i) => i >= 0)
    if (idx.length < 2) return [NaN, NaN, NaN, NaN]
    const xs = idx.map((i) => ice[i])
    const f = st.strat ? fit(xs, idx.map((i) => drown[i])) : all
    const x0 = Math.min(...xs)
    const x1 = Math.max(...xs)
    return [x0, f.a + f.b * x0, x1, f.a + f.b * x1]
  })
  const shown = useGlide(segs.flat(), 0.02, 520)
  const yTop = Math.max(...drown) + 0.6
  const yBot = Math.min(0, Math.min(...drown) - 0.3)
  const w = (TEMP[1] - TEMP[0]) / k
  return (
    <Figure
      no={no}
      title="Ice cream and drownings: a link that disappears when temperature is held fixed"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Dag beta={st.beta} />
          <Toggle checked={st.strat} onChange={(b) => set((s) => ({ ...s, strat: b }))}>
            Split days by temperature
          </Toggle>
          <Slider label="\text{temperature bands}" value={k} min={1} max={8} step={1} digits={0} onChange={(v) => set((s) => ({ ...s, k: Math.round(v) }))} />
          <Slider label="\cc{\beta}\text{ (true effect of ice cream)}" value={st.beta} min={0} max={0.4} step={0.01} color="var(--cc)" onChange={(v) => set((s) => ({ ...s, beta: v }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}r_{\\text{all days}} &= ${fmt(rAll, 2)}\\\\ r_{\\text{within ${k} band${k > 1 ? 's' : ''}}} &= \\cd{${fmt(rWithin, 2)}}\\end{aligned}`, true),
            }}
          />
          <Readout rows={[['Adjusted for temperature (partial r)', fmt(rPartial, 2)], ['Days', N_DAYS], ['Band width', `${fmt(w, 1)} °C`]]} />
          <div className="hint">
            {!st.strat
              ? 'All 150 days together: strong positive correlation. Now split the days by temperature.'
              : st.beta === 0
                ? k === 1
                  ? 'One band is the same as no split. Add bands so each holds days of similar temperature.'
                  : `Within each band the lines are nearly flat (r = ${fmt(rWithin, 2)}). Once temperature is held roughly fixed, ice cream tells you nothing about drownings.`
                : `With a real effect (β > 0) the lines stay tilted inside every band (r = ${fmt(rWithin, 2)}): this link is not explained by temperature.`}
          </div>
        </>
      }
    >
      <Plot dom={[2, 15, yBot, yTop]} aspect={1.45} maxH={440} label="Scatter of ice cream sales against drownings, one dot per day" xlabel="ice cream sales" ylabel="drownings">
        {(s) => (
          <>
            {ice.map((x, i) => (
              <circle
                key={i}
                cx={s.x(x)}
                cy={s.y(drown[i])}
                r={3.6}
                fill={st.strat ? tempColor((g[i] + 0.5) / k) : 'var(--ink-3)'}
                fillOpacity={0.72}
                style={{ transition: REDUCED ? undefined : 'fill 450ms ease-out' }}
              />
            ))}
            {Array.from({ length: k }, (_, j) => {
              const [x0, y0, x1, y1] = shown.slice(j * 4, j * 4 + 4)
              if (!isFinite(x0)) return null
              return (
                <line
                  key={j}
                  x1={s.x(x0)}
                  y1={s.y(y0)}
                  x2={s.x(x1)}
                  y2={s.y(y1)}
                  stroke={st.strat ? tempColor((j + 0.5) / k) : 'var(--ink)'}
                  strokeWidth={2.2}
                  strokeLinecap="round"
                  style={{ transition: REDUCED ? undefined : 'stroke 450ms ease-out' }}
                />
              )
            })}
            {st.strat &&
              Array.from({ length: k }, (_, j) => {
                const x1 = shown[j * 4 + 2]
                const y1 = shown[j * 4 + 3]
                return isFinite(x1) && k <= 6 ? (
                  <text key={'t' + j} x={s.x(x1) + 6} y={s.y(y1) + 4} style={{ font: '500 10.5px var(--mono)', fill: tempColor((j + 0.5) / k) }}>
                    {Math.round(TEMP[0] + j * w)} to {Math.round(TEMP[0] + (j + 1) * w)}°
                  </text>
                ) : null
              })}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: Simpson's paradox as two weighted averages ---------- */

const SIMPSON_PRESETS: Record<string, { a: number; b: number }> = {
  'Real study': { a: KIDNEY.A.hardShare, b: KIDNEY.B.hardShare },
  'Same mix': { a: 0.5, b: 0.5 },
  'Swapped mix': { a: KIDNEY.B.hardShare, b: KIDNEY.A.hardShare },
}

export function SimpsonFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('causation-fig2', SIMPSON_PRESETS['Real study'])
  const A = KIDNEY.A
  const B = KIDNEY.B
  const ra = overallRate(A.easy, A.hard, st.a)
  const rb = overallRate(B.easy, B.hard, st.b)
  const [ga, gb] = useGlide([st.a, st.b], 0.02)
  const gra = overallRate(A.easy, A.hard, ga)
  const grb = overallRate(B.easy, B.hard, gb)
  const winner = Math.abs(ra - rb) < 0.002 ? 'tie' : ra > rb ? 'A' : 'B'
  const rows = [
    { name: 'A', c: 'var(--cb)', share: st.a, t: A },
    { name: 'B', c: 'var(--ce)', share: st.b, t: B },
  ].map((r) => {
    const hard = Math.round(r.share * 350)
    const easy = 350 - hard
    const se = Math.round(easy * r.t.easy)
    const sh = Math.round(hard * r.t.hard)
    return { ...r, easy, hard, se, sh }
  })
  const cell = { padding: '5px 8px', borderBottom: '1px solid var(--rule-2)', fontFamily: 'var(--mono)', fontSize: 12.5, textAlign: 'right' as const }
  return (
    <Figure
      no={no}
      title="Better in every group, worse overall"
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
              __html: tex(
                `\\begin{aligned}\\cb{\\text{A}} &= (1-\\ca{${fmt(st.a, 2)}})(0.93) + \\ca{${fmt(st.a, 2)}}(0.73) = \\cb{${pct(ra, 1).replace('%', '\\%')}}\\\\ \\ce{\\text{B}} &= (1-\\ca{${fmt(st.b, 2)}})(0.87) + \\ca{${fmt(st.b, 2)}}(0.69) = \\ce{${pct(rb, 1).replace('%', '\\%')}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              ['Better on easy cases', 'A'],
              ['Better on hard cases', 'A'],
              ['Better overall', winner === 'tie' ? 'tie' : winner],
            ]}
          />
          <div className="hint">
            {winner === 'B'
              ? 'The paradox: A gave mostly hard cases, so its average is dragged towards the low right end of its line. B mostly treated easy cases.'
              : winner === 'A'
                ? 'With comparable case mixes, the overall comparison agrees with every group: A is better.'
                : 'At these mixes the two overall rates are equal.'}
          </div>
        </>
      }
      foot={<Seg value="" label="Presets" options={Object.keys(SIMPSON_PRESETS).map((v) => ({ v, l: v }))} onChange={(v) => set(SIMPSON_PRESETS[v])} />}
    >
      <Plot dom={[0, 1, 0.6, 1]} aspect={1.6} maxH={380} label="Success rate against share of hard cases, one line per treatment" xlabel="share of hard cases" ylabel="success rate">
        {(s) => (
          <>
            <text x={s.x(0) + 6} y={s.y(0.6) - 24} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              all easy cases
            </text>
            <text x={s.x(1) - 6} y={s.y(0.6) - 24} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              all hard cases
            </text>
            {[
              { t: A, c: 'var(--cb)', n: 'A', g: ga, r: gra, set: (x: number) => set((q) => ({ ...q, a: x })) },
              { t: B, c: 'var(--ce)', n: 'B', g: gb, r: grb, set: (x: number) => set((q) => ({ ...q, b: x })) },
            ].map((L, i) => (
              <g key={L.n}>
                <line x1={s.x(0)} y1={s.y(L.t.easy)} x2={s.x(1)} y2={s.y(L.t.hard)} stroke={L.c} strokeWidth={1.6} />
                <circle cx={s.x(0)} cy={s.y(L.t.easy)} r={4} fill={L.c} />
                <circle cx={s.x(1)} cy={s.y(L.t.hard)} r={4} fill={L.c} />
                <text x={s.x(0) + 8} y={s.y(L.t.easy) - 9} style={{ font: '12px var(--sans)', fill: L.c }}>
                  {L.n} {pct(L.t.easy)}
                </text>
                <text x={s.x(1) - 8} y={s.y(L.t.hard) + (i === 0 ? -9 : 17)} textAnchor="end" style={{ font: '12px var(--sans)', fill: L.c }}>
                  {L.n} {pct(L.t.hard)}
                </text>
                <line x1={s.x(0)} x2={s.x(L.g)} y1={s.y(L.r)} y2={s.y(L.r)} stroke={L.c} strokeDasharray="4 4" strokeOpacity={0.8} />
                <line x1={s.x(L.g)} x2={s.x(L.g)} y1={s.y(0.6)} y2={s.y(L.r)} stroke={L.c} strokeDasharray="2 4" strokeOpacity={0.5} />
                <text x={s.x(0) + 6} y={s.y(L.r) + (L.r > (i === 0 ? grb : gra) ? -6 : 15)} style={{ font: '600 12px var(--sans)', fill: L.c }}>
                  {L.n} overall {pct(L.r, 1)}
                </text>
                <Handle s={s} x={st[i === 0 ? 'a' : 'b']} y={overallRate(L.t.easy, L.t.hard, st[i === 0 ? 'a' : 'b'])} color={L.c} shape="diamond" label={`Share of hard cases given treatment ${L.n}`} onMove={(x) => L.set(+Math.max(0, Math.min(1, x)).toFixed(3))} />
              </g>
            ))}
          </>
        )}
      </Plot>
      <table style={{ width: '100%', borderCollapse: 'collapse', marginTop: 10, background: 'var(--sheet)' }}>
        <thead>
          <tr style={{ fontSize: 12, color: 'var(--ink-3)' }}>
            <th style={{ ...cell, textAlign: 'left', fontFamily: 'var(--sans)' }}>350 patients each</th>
            <th style={{ ...cell, fontFamily: 'var(--sans)' }}>Easy cases</th>
            <th style={{ ...cell, fontFamily: 'var(--sans)' }}>Hard cases</th>
            <th style={{ ...cell, fontFamily: 'var(--sans)' }}>Overall</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <td style={{ ...cell, textAlign: 'left', color: r.c, fontFamily: 'var(--sans)', fontWeight: 600 }}>Treatment {r.name}</td>
              <td style={cell}>
                {r.se}/{r.easy}
              </td>
              <td style={cell}>
                {r.sh}/{r.hard}
              </td>
              <td style={{ ...cell, color: r.c, fontWeight: 600 }}>
                {r.se + r.sh}/350 = {pct((r.se + r.sh) / 350, 1)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Figure>
  )
}

/* ---------- Figure 3: confidence intervals ---------- */

const MU = 10
const SIGMA = 3
const BATCH = 50
const CI_CSS = '@keyframes ci-in{from{transform:scaleX(0);opacity:0}to{transform:none;opacity:1}}'
const LEVELS = [
  { v: 0.8, l: '80%' },
  { v: 0.9, l: '90%' },
  { v: 0.95, l: '95%' },
  { v: 0.99, l: '99%' },
]

export function CIFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('causation-fig3', { n: 10, level: 0.95, useT: true })
  const rng = useRef(mulberry32(1))
  const fresh = (n = st.n, level = st.level, useT = st.useT) => {
    rng.current = mulberry32(1)
    return drawIntervals(BATCH, n, level, useT, MU, SIGMA, rng.current)
  }
  const [ivs, setIvs] = useState<CI[]>(() => fresh())
  const [batch, setBatch] = useState(1)
  const [tot, setTot] = useState(() => ({ cov: ivs.filter((c) => c.covers).length, all: BATCH }))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const restart = (patch: Partial<typeof st>) => {
    const next = { ...st, ...patch }
    set(next)
    setPlaying(false)
    const v = fresh(next.n, next.level, next.useT)
    setIvs(v)
    setBatch((b) => b + 1)
    setTot({ cov: v.filter((c) => c.covers).length, all: BATCH })
  }
  const draw = () => {
    const v = drawIntervals(BATCH, st.n, st.level, st.useT, MU, SIGMA, rng.current)
    setIvs(v)
    setBatch((b) => b + 1)
    setTot((t) => ({ cov: t.cov + v.filter((c) => c.covers).length, all: t.all + BATCH }))
  }
  useLoop(draw, playing, speed)
  const crit = useMemo(() => (st.useT ? tQuantile(1 - (1 - st.level) / 2, st.n - 1) : zQuantile(1 - (1 - st.level) / 2)), [st.n, st.level, st.useT])
  const covered = ivs.filter((c) => c.covers).length
  const first = ivs[0]
  const sym = st.useT ? 't^*' : 'z^*'
  const animate = !REDUCED && (!playing || speed <= 3)
  return (
    <Figure
      no={no}
      title="Fifty samples, fifty intervals: how many catch the true mean?"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart({ n: 10, level: 0.95, useT: true }))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{sample size } n" value={st.n} min={2} max={100} step={1} digits={0} color="var(--ca)" onChange={(v) => restart({ n: Math.max(2, Math.round(v)) })} />
          <Seg value={st.level} label="Confidence level" options={LEVELS} onChange={(v) => restart({ level: v })} />
          <Toggle checked={st.useT} onChange={(b) => restart({ useT: b })}>
            Use t (correct when σ is estimated)
          </Toggle>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}&\\bar x \\pm ${sym}\\,\\frac{s}{\\sqrt{\\ca{n}}}\\\\ &= ${fmt(first.mean, 2)} \\pm ${fmt(crit, 3)}\\cdot\\frac{${fmt(first.s, 2)}}{\\sqrt{\\ca{${st.n}}}}\\\\ &= [${fmt(first.lo, 2)},\\ ${fmt(first.hi, 2)}]\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<>Critical value <M>{`${sym}\\ (\\text{${st.useT ? `df = ${st.n - 1}` : 'normal'}})`}</M></>, fmt(crit, 3)],
              [<Key c="cd">{'\\text{this batch covers } \\mu'}</Key>, `${covered} of ${BATCH}`],
              ['All batches', `${pct(tot.cov / tot.all, 1)} of ${tot.all}`],
              ['Target', pct(st.level)],
            ]}
          />
          <div className="hint">
            {!st.useT && st.n < 15
              ? `With small n, z* = ${fmt(crit, 2)} ignores that s is itself a noisy guess of σ. Play for a while: coverage falls short of ${pct(st.level)}.`
              : `The live box shows sample 1 (the bottom row). About ${pct(st.level)} of intervals should cover μ; any single interval either does or does not.`}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={draw} stepLabel="Draw 50 new" onReset={() => restart({})} speed={speed} onSpeed={setSpeed} counter={`${tot.all} intervals`} />}
    >
      <style>{CI_CSS}</style>
      <Plot dom={[2, 18, 0, BATCH + 1.5]} aspect={1.25} maxH={470} label="Fifty confidence intervals stacked vertically, with the true mean as a vertical line" xlabel="value" ylabel="sample">
        {(s) => (
          <>
            <line x1={s.x(MU)} x2={s.x(MU)} y1={s.y(0)} y2={s.y(BATCH + 1.5)} stroke="var(--ink)" strokeDasharray="5 4" />
            <text x={s.x(MU) + 6} y={s.y(BATCH + 1.5) + 13} style={{ font: 'italic 13px var(--serif)', fill: 'var(--ink)' }}>
              true μ = {MU}
            </text>
            <g key={batch}>
              {ivs.map((c, i) => {
                const col = c.covers ? 'var(--cd)' : 'var(--neg)'
                const y = s.y(i + 1)
                return (
                  <g key={i} style={animate ? { transformBox: 'fill-box', transformOrigin: 'center', animation: `ci-in 360ms cubic-bezier(.2,.7,.2,1) ${Math.round(i * (playing ? 2 : 8))}ms both` } : undefined}>
                    <line x1={s.x(c.lo)} x2={s.x(c.hi)} y1={y} y2={y} stroke={col} strokeWidth={c.covers ? 1.8 : 2.4} strokeLinecap="round" />
                    <circle cx={s.x(c.mean)} cy={y} r={2.4} fill={col} />
                  </g>
                )
              })}
            </g>
            {first && <circle cx={s.x(first.mean)} cy={s.y(1)} r={6} fill="none" stroke="var(--ink-2)" strokeWidth={1.2} />}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ConfounderFigure />
    <SimpsonFigure />
    <CIFigure />
  </>
)

export default function Causation() {
  return (
    <>
      <Question>Days with high ice cream sales also have more drownings. Does ice cream cause drowning? What can data alone tell you, and how sure can you be of any number you estimate from it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Correlation asks whether two quantities move together. Causation asks whether changing one would change the other. These are different questions, and data collected by watching
          (rather than experimenting) can only answer the first directly.
        </p>
        <p>
          The usual culprit is a <strong>confounder</strong>: a third factor that drives both. Hot weather sells ice cream and sends people swimming. Compare only days of similar
          temperature and, if temperature is the whole story, the link between ice cream and drownings disappears.
        </p>
      </Section>

      <Predict
        prompt="Figure 1 shows 150 days. If you look only at days within the same narrow temperature band, what happens to the correlation between ice cream sales and drownings?"
        answer={1}
        why="Heat drives both. Once you compare only days with about the same temperature, the thing that linked ice cream and drownings is gone, so almost no link is left."
        options={['Stays strongly positive', 'Drops to about zero', 'Becomes strongly negative']}
        reveal="Turn on “Split days by temperature” and add bands. Then give ice cream a real effect with β and split again."
      />
      <ConfounderFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of correlation">
        <p>
          For paired data <M>{'(x_i, y_i)'}</M>, centre each variable by subtracting its mean. The Pearson correlation is the cosine of the angle between the two centred lists, treated
          as vectors:
        </p>
        <MB>{'r = \\frac{\\sum_i (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum_i (x_i-\\bar x)^2}\\,\\sqrt{\\sum_i (y_i-\\bar y)^2}}'}</MB>
        <p>
          Read: “add up how far each <M>x</M> and <M>y</M> sit above or below their means, multiplied together, then divide by their sizes”. When both tend to be above average on the same
          days, the products are positive and <M>r</M> is near 1. Unrelated variables give <M>r</M> near 0. It is always between −1 and 1, and it only detects straight-line relationships.
        </p>
        <p>
          The model behind Figure 1 makes the confounding explicit. With temperature <M>T</M>, ice cream <M>I</M>, drownings <M>D</M>, and independent noise <M>{'\\varepsilon'}</M>:
        </p>
        <MB>{'I = a + b\\,T + \\varepsilon_1, \\qquad D = c + d\\,T + \\cc{\\beta}\\,I + \\varepsilon_2'}</MB>
        <p>
          Read: “ice cream sales rise by <M>b</M> per degree; drownings rise by <M>d</M> per degree, plus <M>{'\\cc{\\beta}'}</M> per unit of ice cream”. The slider sets{' '}
          <M>{'\\cc{\\beta}'}</M>; at 0, ice cream has no effect at all, yet the correlation is about 0.7.
        </p>
        <Steps
          rows={[
            ['\\operatorname{Cov}(I, D) = \\operatorname{Cov}(a + bT + \\varepsilon_1,\\; c + dT + \\varepsilon_2)', 'Take β = 0 and plug in the two equations. Covariance is the numerator of r, before dividing by sizes.'],
            ['= bd\\,\\operatorname{Cov}(T, T) + b\\operatorname{Cov}(T, \\varepsilon_2) + d\\operatorname{Cov}(\\varepsilon_1, T) + \\operatorname{Cov}(\\varepsilon_1, \\varepsilon_2)', 'Covariance is linear in each argument; constants contribute nothing.'],
            ['= bd\\,\\operatorname{Var}(T)', 'The noise terms are independent of T and of each other, so their covariances are 0. Cov(T, T) is Var(T).'],
            ['\\operatorname{Var}(T) \\to 0 \\;\\Rightarrow\\; \\operatorname{Cov}(I, D) \\to 0', 'Holding temperature (nearly) fixed inside a band kills the only source of covariance. That is what splitting does.'],
          ]}
        />
        <p>
          The “partial r” readout does the same job without bands: it removes from both variables the part a straight line in <M>T</M> can explain, then correlates what is left.
        </p>
      </Section>

      <Section id="simpson" no="§3" title="Simpson’s paradox">
        <p>
          Confounding can even flip a conclusion. In a 1986 study of kidney-stone treatments, treatment A had a higher success rate than B for small stones <em>and</em> for large stones,
          yet a lower success rate overall. Nothing is miscounted. A was given to far more of the hard (large-stone) cases.
        </p>
        <p>
          An overall rate is a weighted average of the group rates, weighted by the share of each group. Each treatment’s overall rate therefore lies on the line joining its two group
          rates in Figure 2, at the position of its case mix.
        </p>
        <MB>{'\\text{overall} = (1-\\ca{h})\\cdot\\text{rate}_{\\text{easy}} + \\ca{h}\\cdot\\text{rate}_{\\text{hard}}'}</MB>
        <p>
          Read: “overall success is the easy-case rate and the hard-case rate, mixed in proportion to the share <M>{'\\ca{h}'}</M> of hard cases”. Drag the diamonds to change each
          treatment’s mix.
        </p>
        <SimpsonFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>The real counts, the default in Figure 2:</p>
          <ol>
            <li>
              A: easy <M>{'81/87 = 93\\%'}</M>, hard <M>{'192/263 = 73\\%'}</M>. Overall <M>{'(81+192)/350 = 273/350 = 78.0\\%'}</M>.
            </li>
            <li>
              B: easy <M>{'234/270 = 87\\%'}</M>, hard <M>{'55/80 = 69\\%'}</M>. Overall <M>{'(234+55)/350 = 289/350 = 82.6\\%'}</M>.
            </li>
            <li>
              Same answer as a weighted average for A: hard share <M>{'h = 263/350 = 0.75'}</M>, so <M>{'0.25(0.93) + 0.75(0.73) = 0.78'}</M>.
            </li>
            <li>
              Fair comparison: give both the same mix, say <M>{'h = 0.5'}</M>. A scores <M>{'0.5(0.93)+0.5(0.73) = 83\\%'}</M>, B scores <M>{'0.5(0.87)+0.5(0.69) = 78\\%'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press the “Same mix” preset to see the overall verdict flip back to A.</p>
        </Worked>
        <p>
          Which comparison is right? Here, case severity influenced which treatment doctors chose and also affects success, so it is a confounder: compare within groups. If instead the
          grouping variable were caused by the treatment, splitting by it could mislead. Data alone cannot tell you which situation you are in; you need to know how the data arose.
        </p>
      </Section>

      <Section id="ci" no="§4" title="How sure are we? Confidence intervals">
        <p>
          Every estimate from data, a correlation, a success rate, a mean, would come out differently with a different sample. A confidence interval reports a range instead of a single
          number. For a mean from <M>{'\\ca{n}'}</M> observations with sample standard deviation <M>s</M>:
        </p>
        <MB>{'\\bar x \\;\\pm\\; t^{*}\\,\\frac{s}{\\sqrt{\\ca{n}}}'}</MB>
        <p>
          Read: “the sample mean, plus or minus a critical number <M>{'t^*'}</M> times the standard error”. For 95% and large <M>n</M>, <M>{'t^* \\approx 1.96'}</M>. The guarantee is about
          the <em>method</em>: if you repeated the whole study many times, 95% of the intervals it produces would contain the true mean <M>{'\\mu'}</M>. Figure 3 repeats it 50 times at once.
        </p>
        <CIFigure no="3" />
        <Steps
          rows={[
            ['\\frac{\\bar x - \\mu}{\\sigma/\\sqrt n} \\approx \\mathcal N(0, 1)', 'The central limit theorem: the standardized sample mean is close to a standard Normal.'],
            ['P\\Big(-1.96 \\le \\frac{\\bar x - \\mu}{\\sigma/\\sqrt n} \\le 1.96\\Big) = 0.95', '95% of a standard Normal lies within ±1.96.'],
            ['P\\Big(\\bar x - 1.96\\tfrac{\\sigma}{\\sqrt n} \\le \\mu \\le \\bar x + 1.96\\tfrac{\\sigma}{\\sqrt n}\\Big) = 0.95', 'Rearrange both inequalities to isolate μ. The random quantity is now the interval; μ is fixed.'],
            ['\\sigma \\to s,\\;\\; 1.96 \\to t^*_{n-1}', 'σ is unknown, so use the sample s. That adds noise, so the critical value comes from the wider t distribution with n − 1 degrees of freedom (exact when the data are Normal, approximate otherwise).'],
          ]}
        />
        <Deeper title="Why t is wider than z for small samples">
          <p style={{ margin: 0 }}>
            With 3 observations, <M>s</M> is a rough guess at <M>{'\\sigma'}</M>, and sometimes far too small. Intervals built with 1.96 then come out too narrow and cover only about 81% of
            the time instead of 95% (for Normal data, as in Figure 3). The t distribution has fatter tails to compensate: <M>{'t^*_{2} = 4.30'}</M>, <M>{'t^*_{9} = 2.26'}</M>, <M>{'t^*_{29} = 2.05'}</M>, approaching 1.96 as{' '}
            <M>n</M> grows. Turn t off in Figure 3 with <M>{'n = 3'}</M> and play to watch the shortfall.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Shortcut learning.</strong> A pneumonia model trained on chest X-rays from several hospitals learned to recognize which hospital an image came from (from
            metal markers in the picture and other traces of where it was taken), and the hospitals had very different pneumonia rates. Hospital is a confounder: it predicts the label in training data but says nothing about a new
            patient elsewhere.
          </p>
          <p>
            <strong>A/B tests.</strong> Randomly assigning users to versions breaks every arrow into the treatment, so no confounder can drive both treatment and outcome. That is why
            randomized experiments can measure causal effects and logged data usually cannot.
          </p>
          <p>
            <strong>Feature importance is not causal effect.</strong> A large weight or SHAP value means the model leans on a feature to predict, not that changing the feature would change
            the outcome.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Error bars on results.</strong> Benchmark scores are estimates from a finite test set. Report intervals, and to compare two models, give an interval for the gap between them.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading correlation as causation.</strong> <M>{'r = 0.7'}</M> between ice cream and drownings appears in Figure 1 with <M>{'\\beta = 0'}</M>: no causal effect at
              all.
            </>,
            <>
              <strong>Saying “95% chance μ is in this interval”.</strong> For one computed interval, μ is either inside or not. The 95% describes how often the method succeeds over repeated
              samples: the green fraction in Figure 3.
            </>,
            <>
              <strong>Comparing overall rates across different mixes.</strong> When groups differ in difficulty, overall averages mostly measure the mix. Compare within groups or
              standardize the mix.
            </>,
            <>
              <strong>Taking r ≈ 0 as “no relationship”.</strong> Pearson r only sees straight-line trends. A perfect U-shape can have <M>{'r = 0'}</M>.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="mix"
          prompt="A treatment works for 90% of 100 easy cases and 60% of 300 hard cases. What is its overall success rate, as a decimal?"
          answer={0.675}
          tol={0.002}
          hint="Count successes in each group, add them, and divide by all 400 patients. Or weight the rates by the shares 0.25 and 0.75."
          solution={
            <>
              <M>{'(90 + 180)/400 = 270/400 = 0.675'}</M>, the same as <M>{'0.25(0.9) + 0.75(0.6)'}</M>.
            </>
          }
        />
        <NumQ
          id="ci-up"
          prompt={
            <>
              A sample of <M>{'n = 100'}</M> has <M>{'\\bar x = 72'}</M> and <M>{'s = 15'}</M>. Using <M>{'t^* \\approx 1.98'}</M>, what is the upper end of the 95% interval?
            </>
          }
          answer={74.97}
          tol={0.001}
          hint="Standard error = s/√n = 15/10. Multiply by 1.98 and add to the mean."
          solution={
            <>
              <M>{'72 + 1.98 \\times 1.5 = 72 + 2.97 = 74.97'}</M>.
            </>
          }
        />
        <MCQ
          id="strat"
          prompt="Within each temperature band, ice cream sales and drownings show r ≈ 0, although across all days r = 0.7. What is the best conclusion?"
          choices={[
            { t: 'Ice cream causes drowning only on hot days', why: 'Within the hot band the correlation is also about 0, so there is no sign of an effect there either.' },
            { t: 'Temperature explains the association', ok: true, why: 'Holding the confounder fixed removes the link, as the covariance derivation predicts when β = 0.' },
            { t: 'Splitting the data destroyed the real signal', why: 'If ice cream had a real effect (β > 0), it would show up inside the bands too, as the β slider demonstrates.' },
          ]}
        />
        <MCQ
          id="ci-meaning"
          prompt="A study reports a 95% confidence interval of [8.1, 11.9] for a mean. Which statement is correct?"
          choices={[
            { t: 'There is a 95% probability that the true mean is between 8.1 and 11.9', why: 'The true mean is a fixed number; this particular interval either contains it or not. Probability statements about μ itself need a Bayesian posterior.' },
            { t: '95% of the data lie between 8.1 and 11.9', why: 'The interval is about the mean, and it is much narrower than the spread of the data.' },
            { t: 'The procedure that produced it captures the true mean in 95% of repeated studies', ok: true, why: 'That is the guarantee Figure 3 checks: about 95% of intervals cover μ in the long run.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        That is the core of the probability toolkit: sampling, likelihood, random walks and the limits of observational data. (Hypothesis tests and the bootstrap build on it.) The optimization lessons build on it too, starting with gradient descent, the method
        that actually finds the maximum-likelihood parameters of large models.
      </Callout>
    </>
  )
}
