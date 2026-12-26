import { useMemo, useState } from 'react'
import { covariance, eigSym2 } from '../math/linalg'
import { VOCAB, classCorrelation, fitGNB, fromLogOdds, gnbLogOdds, spamLogOdds, type CPt } from '../math/naive-bayes'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { contours, segPath } from '../ui/contour'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const small = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const mono = { font: '500 10.5px var(--mono)' }
const sgn = (v: number) => (v === Infinity ? '+\\infty' : v === -Infinity ? '-\\infty' : (v >= 0 ? '+' : '-') + fmt(Math.abs(v), 2))
const plain = (v: number) => (v === Infinity ? '+∞' : v === -Infinity ? '−∞' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2))
const evCol = (v: number) => (v >= 0 ? 'var(--ca)' : 'var(--cb)')
const PROBS = [0.01, 0.1, 0.5, 0.9, 0.99]

/* ---------- The log-odds waterfall: each term is a floating bar, the last bar is the running total ---------- */
type Item = { label: string; v: number; color: string }
function Waterfall({ items, shown = items.length, height = 230, totalLabel = 'total' }: { items: Item[]; shown?: number; height?: number; totalLabel?: string }) {
  const W = 600
  const H = height
  const pad = { l: 44, r: 40, t: 14, b: 28 }
  const cum = [0]
  for (const it of items) cum.push(cum[cum.length - 1] + it.v)
  const fin = cum.filter(Number.isFinite).map(Math.abs)
  const total = cum[Math.min(shown, items.length)]
  const [lim] = useGlide([Math.max(3, ...fin) + 0.8], 0.3)
  const g = useGlide([...cum.map((c) => (Number.isFinite(c) ? c : Math.sign(c) * 1e3)), Number.isFinite(total) ? total : Math.sign(total) * 1e3], 0.05)
  const y = (z: number) => pad.t + ((lim - Math.max(-lim, Math.min(lim, z))) / (2 * lim)) * (H - pad.t - pad.b)
  const n = items.length + 1
  const cw = Math.min(92, (W - pad.l - pad.r) / n)
  const x0 = (i: number) => pad.l + i * cw
  const tg = g[g.length - 1]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Log-odds waterfall, total ${plain(total)}`} style={{ display: 'block' }}>
      <line x1={pad.l} x2={W - pad.r} y1={y(0)} y2={y(0)} stroke="var(--ink-3)" strokeWidth={1} />
      <text x={pad.l - 6} y={y(0) + 3.5} textAnchor="end" style={small}>
        50/50
      </text>
      <text x={pad.l - 6} y={pad.t + 8} textAnchor="end" style={{ ...small, fill: 'var(--ca)' }}>
        spam
      </text>
      <text x={pad.l - 6} y={H - pad.b} textAnchor="end" style={{ ...small, fill: 'var(--cb)' }}>
        ham
      </text>
      {PROBS.map((p) => {
        const z = Math.log(p / (1 - p))
        return Math.abs(z) < lim ? (
          <g key={p}>
            <line x1={W - pad.r} x2={W - pad.r + 4} y1={y(z)} y2={y(z)} stroke="var(--ink-4)" />
            <text x={W - pad.r + 7} y={y(z) + 3.5} style={{ ...small, font: '10px var(--mono)' }}>
              {p}
            </text>
          </g>
        ) : null
      })}
      {items.map((it, i) => {
        const a = g[i]
        const b = g[i + 1]
        const vis = i < shown
        const inf = !Number.isFinite(it.v)
        return (
          <g key={i} style={{ opacity: vis ? 1 : 0.12, transition: 'opacity 260ms' }}>
            <rect x={x0(i) + cw * 0.18} y={Math.min(y(a), y(b))} width={cw * 0.64} height={Math.max(1.5, Math.abs(y(b) - y(a)))} rx={2} fill={it.color} fillOpacity={0.85} />
            <line x1={x0(i) + cw * 0.82} x2={x0(i + 1) + cw * 0.18} y1={y(b)} y2={y(b)} stroke="var(--ink-4)" strokeDasharray="2 3" />
            <text x={x0(i) + cw / 2} y={(it.v >= 0 ? Math.min(y(a), y(b)) - 4 : Math.max(y(a), y(b)) + 12)} textAnchor="middle" style={{ ...mono, fill: it.color }}>
              {plain(it.v)}
            </text>
            {inf && (
              <text x={x0(i) + cw / 2} y={H / 2} textAnchor="middle" style={{ ...small, fill: it.color }}>
                veto
              </text>
            )}
            <text x={x0(i) + cw / 2} y={H - 9} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
              {it.label}
            </text>
          </g>
        )
      })}
      <rect x={x0(n - 1) + cw * 0.14} y={Math.min(y(0), y(tg))} width={cw * 0.72} height={Math.max(1.5, Math.abs(y(tg) - y(0)))} rx={2} fill="var(--cd)" />
      <text x={x0(n - 1) + cw / 2} y={tg >= 0 ? y(tg) - 4 : y(tg) + 12} textAnchor="middle" style={{ ...mono, fill: 'var(--cd)' }}>
        {Number.isNaN(total) ? 'undefined' : plain(total)}
      </text>
      <text x={x0(n - 1) + cw / 2} y={H - 9} textAnchor="middle" style={{ font: '600 11px var(--sans)', fill: 'var(--cd)' }}>
        {totalLabel}
      </text>
    </svg>
  )
}

/* ---------- Per-class word probabilities as paired bars ---------- */
function Likelihoods({ ps, ph, on, toggle }: { ps: number[]; ph: number[]; on: boolean[]; toggle: (i: number) => void }) {
  const W = 600
  const H = 175
  const pad = { l: 34, r: 8, t: 26, b: 24 }
  const top = 0.3
  const g = useGlide([...ps, ...ph], 0.02)
  const gw = (W - pad.l - pad.r) / VOCAB.length
  const y = (v: number) => pad.t + (1 - Math.min(v, top) / top) * (H - pad.t - pad.b)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Probability of each word in spam and in ham" style={{ display: 'block' }}>
      {[0, 0.1, 0.2, 0.3].map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
          <text x={pad.l - 5} y={y(t) + 3.5} textAnchor="end" style={{ ...small, font: '10px var(--mono)' }}>
            {t}
          </text>
        </g>
      ))}
      <line x1={pad.l} x2={W - pad.r} y1={y(1 / 9)} y2={y(1 / 9)} stroke="var(--ce)" strokeDasharray="4 4" />
      <text x={W - pad.r} y={y(1 / 9) - 4} textAnchor="end" style={{ ...small, fill: 'var(--ce)' }}>
        uniform 1/V
      </text>
      {VOCAB.map((w, i) => {
        const cx = pad.l + (i + 0.5) * gw
        const e = Math.log(ps[i] / ph[i])
        return (
          <g key={w} onClick={() => toggle(i)} style={{ cursor: 'pointer' }}>
            <rect x={cx - gw / 2} y={pad.t - 20} width={gw} height={H - pad.t + 20} fill="transparent" />
            <rect x={cx - 15} y={y(g[i])} width={14} height={y(0) - y(g[i])} rx={1.5} fill="var(--ca)" fillOpacity={on[i] ? 0.9 : 0.35} />
            <rect x={cx + 1} y={y(g[9 + i])} width={14} height={y(0) - y(g[9 + i])} rx={1.5} fill="var(--cb)" fillOpacity={on[i] ? 0.9 : 0.35} />
            <text x={cx} y={pad.t - 9} textAnchor="middle" style={{ ...mono, fill: evCol(e), opacity: on[i] ? 1 : 0.5 }}>
              {plain(e)}
            </text>
            <text x={cx} y={H - 7} textAnchor="middle" style={{ font: `${on[i] ? 600 : 400} 11.5px var(--sans)`, fill: on[i] ? 'var(--ink)' : 'var(--ink-3)' }}>
              {w}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

const EMAILS: Record<string, { l: string; w: string[] }> = {
  worked: { l: 'Worked example', w: ['free', 'money', 'meeting'] },
  spam: { l: 'Obvious spam', w: ['free', 'winner', 'click', 'unsubscribe'] },
  work: { l: 'Work email', w: ['thanks', 'project', 'meeting'] },
  lunch: { l: 'Free lunch', w: ['free', 'winner', 'money', 'lunch'] },
}
const asMask = (w: string[]) => VOCAB.map((v) => w.includes(v))

export function SpamFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('naive-bayes-spam', { on: asMask(EMAILS.worked.w), alpha: 1 })
  const [shown, setShown] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const r = spamLogOdds(st.on, st.alpha)
  const n = r.terms.length
  const k = shown ?? n
  const part = r.cum[k]
  const pShown = k === n ? r.posterior : fromLogOdds(part)
  const toggle = (i: number) => (setShown(null), setPlaying(false), set((s) => ({ ...s, on: s.on.map((b, j) => (j === i ? !b : b)) })))
  useLoop(() => (k >= n ? (setPlaying(false), setShown(null)) : setShown(k + 1)), playing, 1.3)
  const items: Item[] = [{ label: 'prior', v: r.prior, color: 'var(--ink-3)' }, ...r.terms.map((t) => ({ label: VOCAB[t.i], v: t.e, color: Number.isFinite(t.e) ? evCol(t.e) : t.e > 0 ? 'var(--ca)' : 'var(--cb)' }))]
  const eq = `\\ln\\frac{P(\\ca{\\text{spam}}\\mid\\text{email})}{P(\\cb{\\text{ham}}\\mid\\text{email})} = \\underbrace{${fmt(r.prior, 2)}}_{\\text{prior}}${r.terms
    .slice(0, k)
    .map((t) => ` \\underbrace{${sgn(t.e)}}_{\\text{${VOCAB[t.i]}}}`)
    .join('')} = \\cd{${Number.isNaN(part) ? '\\text{undefined}' : fmt(part, 2)}}`
  const gp = useGlide([Number.isFinite(pShown) ? pShown : 0.5], 0.01)[0]
  return (
    <Figure
      no={no}
      title="A spam filter adds up evidence, one word at a time"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setShown(null), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div style={{ font: '500 12px var(--sans)', color: 'var(--ink-3)' }}>
            <M>{'P(\\text{spam}\\mid\\text{email})'}</M>
          </div>
          <div style={{ font: '600 30px/1.1 var(--mono)', color: 'var(--cd)' }}>{Number.isNaN(pShown) ? 'undefined' : `${(gp * 100).toFixed(1)}%`}</div>
          <svg viewBox="0 0 260 30" width="100%" aria-hidden="true" style={{ display: 'block' }}>
            <rect x={0} y={6} width={260} height={10} rx={3} fill="var(--paper-2)" />
            <rect x={0} y={6} width={260 * gp} height={10} rx={3} fill="var(--cd)" />
            <line x1={260 * 0.4} x2={260 * 0.4} y1={2} y2={20} stroke="var(--ink)" />
            <text x={260 * 0.4} y={29} textAnchor="middle" style={small}>
              prior 0.4
            </text>
          </svg>
          <Slider label="\alpha \text{ (smoothing)}" value={st.alpha} min={0} max={10} step={0.1} digits={1} color="var(--ce)" onChange={(alpha) => (setShown(null), set((s) => ({ ...s, alpha })))} />
          <Readout
            rows={[
              ['Words in email', n],
              ['Prior P(spam)', '40 / 100 = 0.40'],
              ['Log-odds so far', Number.isNaN(part) ? 'undefined' : plain(part)],
              ['Odds so far', Number.isFinite(part) ? `${fmt(Math.exp(part), 3)} : 1` : Number.isNaN(part) ? 'undefined' : plain(part)],
            ]}
          />
          <div className="hint">
            Click a word (in the chips or the bar chart) to put it in or take it out of the email. Red bars push toward spam, blue toward ham. The right-hand scale of the waterfall converts log-odds to probability.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(p) => (p && (shown === null || shown >= n) && setShown(0), setPlaying(p))}
            onStep={() => setShown(k >= n ? 0 : k + 1)}
            stepLabel="Next word"
            onReset={() => (setPlaying(false), setShown(null))}
            counter={`${k} of ${n} words read`}
          />
          <Seg value="" label="Example emails" options={Object.keys(EMAILS).map((v) => ({ v, l: EMAILS[v].l }))} onChange={(v) => (setShown(null), setPlaying(false), set((s) => ({ ...s, on: asMask(EMAILS[v].w), alpha: v === 'lunch' ? 0 : s.alpha })))} />
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, padding: '4px 2px 10px' }} role="group" aria-label="Words in the email">
        {VOCAB.map((w, i) => {
          const e = Math.log(r.ps[i] / r.ph[i])
          const c = Number.isFinite(e) ? evCol(e) : e > 0 ? 'var(--ca)' : 'var(--cb)'
          return (
            <button
              key={w}
              type="button"
              className="btn"
              aria-pressed={st.on[i]}
              onClick={() => toggle(i)}
              style={st.on[i] ? { borderColor: c, color: c, background: `color-mix(in oklab, ${c} 10%, var(--sheet))`, fontWeight: 600 } : { color: 'var(--ink-3)', borderStyle: 'dashed' }}
            >
              {w}
            </button>
          )
        })}
      </div>
      <div style={{ fontSize: 12.5, color: 'var(--ink-3)', margin: '2px 0 0' }}>
        Word probabilities <M>{'\\theta_{w,c}'}</M> learned from 40 <span className="c-a">spam</span> and 60 <span className="c-b">ham</span> emails, with each word’s evidence <M>{'\\ln(\\theta_{w,\\text{spam}}/\\theta_{w,\\text{ham}})'}</M> on top
      </div>
      <Likelihoods ps={r.ps} ph={r.ph} on={st.on} toggle={toggle} />
      <div className="live" style={{ margin: '10px 0' }} dangerouslySetInnerHTML={{ __html: tex(eq, true) }} />
      <Waterfall items={items} shown={k + 1} />
    </Figure>
  )
}

/* ---------- Gaussian naive Bayes ---------- */
const GPRE = { separate: 'Two blobs', spread: 'Different spreads', tilted: 'Tilted classes' } as const
type GP = keyof typeof GPRE
const cl = (v: number) => +Math.max(-3.3, Math.min(3.3, v)).toFixed(2)
function gData(p: GP, seed: number): CPt[] {
  const r = mulberry32(seed)
  const blob = (n: number, mx: number, my: number, sx: number, sy: number, c: 0 | 1) => Array.from({ length: n }, () => ({ x: cl(mx + sx * randn(r)), y: cl(my + sy * randn(r)), c }))
  if (p === 'separate') return [...blob(18, -1.2, -0.7, 0.7, 0.6, 0), ...blob(18, 1.2, 0.8, 0.6, 0.75, 1)]
  if (p === 'spread') return [...blob(18, 0, 0, 0.45, 0.45, 0), ...blob(22, 0.2, 0.2, 1.5, 1.4, 1)]
  const tilt = (n: number, o: number, c: 0 | 1) =>
    Array.from({ length: n }, () => {
      const t = 1.1 * randn(r)
      return { x: cl(t + o + 0.22 * randn(r)), y: cl(t - o + 0.22 * randn(r)), c }
    })
  return [...tilt(20, -0.75, 0), ...tilt(20, 0.75, 1)]
}

function covEllipse(s: Scale, pts: CPt[], c: 0 | 1, k: number) {
  const X = pts.filter((p) => p.c === c).map((p) => [p.x, p.y])
  if (X.length < 3) return ''
  const C = covariance(X).map((row) => row.map((v) => (v * (X.length - 1)) / X.length))
  const { values, vectors } = eigSym2(C)
  const mx = X.reduce((a, p) => a + p[0], 0) / X.length
  const my = X.reduce((a, p) => a + p[1], 0) / X.length
  const a = k * Math.sqrt(Math.max(0, values[0]))
  const b = k * Math.sqrt(Math.max(0, values[1]))
  return pathOf(
    s,
    Array.from({ length: 73 }, (_, i) => {
      const t = (i / 72) * 2 * Math.PI
      return [mx + a * Math.cos(t) * vectors[0][0] + b * Math.sin(t) * vectors[1][0], my + a * Math.cos(t) * vectors[0][1] + b * Math.sin(t) * vectors[1][1]]
    }),
  )
}

export function GaussianFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('naive-bayes-gauss', { preset: 'spread' as GP, seed: 5, pts: gData('spread', 5), cls: 1 as 0 | 1, probe: [1.4, 0.9], full: false })
  const pts = st.pts
  const model = fitGNB(pts)
  const key = pts.map((p) => `${p.x},${p.y},${p.c}`).join(';')
  const dom: [number, number, number, number] = [-3.5, 3.5, -3.5, 3.5]
  const boundary = useMemo(() => contours((x, y) => gnbLogOdds(model, x, y).total, dom, [0], 80)[0].segs, [key]) // eslint-disable-line react-hooks/exhaustive-deps
  const L = gnbLogOdds(model, st.probe[0], st.probe[1])
  const pr = fromLogOdds(L.total)
  const gl = useGlide(model.flatMap((m) => [...m.mu, Math.sqrt(m.v[0]), Math.sqrt(m.v[1])]), 0.15)
  const COL = ['var(--cb)', 'var(--ca)']
  const ok = model[0].n > 0 && model[1].n > 0
  const peak = Math.max(...model.flatMap((m) => m.v.map((v) => 1 / Math.sqrt(2 * Math.PI * v))))
  const pdf = (x: number, mu: number, sd: number) => Math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
  const BH = 54
  const regen = (p: GP, seed: number) => set((s) => ({ ...s, preset: p, seed, pts: gData(p, seed) }))
  return (
    <Figure
      no={no}
      title="Gaussian naive Bayes: one bell curve per feature per class"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          {ok && (
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ln\\frac{P(\\ca{\\text{red}}\\mid\\vx)}{P(\\cb{\\text{blue}}\\mid\\vx)} = \\underbrace{${fmt(L.prior, 2)}}_{\\text{prior}} \\underbrace{${sgn(L.f1)}}_{x_1} \\underbrace{${sgn(L.f2)}}_{x_2}`, true) }} />
          )}
          {ok && <Waterfall items={[{ label: 'prior', v: L.prior, color: 'var(--ink-3)' }, { label: 'x₁', v: L.f1, color: evCol(L.f1) }, { label: 'x₂', v: L.f2, color: evCol(L.f2) }]} height={190} totalLabel="sum" />}
          <Readout
            rows={[
              [<M key="p">{'P(\\text{red}\\mid\\vx)'}</M>, ok ? fmt(pr, 3) : 'need both classes'],
              [<span key="b" className="c-b">Blue tilt ρ ignored</span>, fmt(classCorrelation(pts, 0), 2)],
              [<span key="r" className="c-a">Red tilt ρ ignored</span>, fmt(classCorrelation(pts, 1), 2)],
            ]}
          />
          <Toggle checked={st.full} onChange={(full) => set((s) => ({ ...s, full }))}>
            Show the true (tilted) spread
          </Toggle>
          <div className="hint">
            Drag the black probe. The two dashed guides drop onto the bell curves on the edges: those four heights are all the model uses. ρ is the correlation inside a class; naive Bayes treats it as 0.
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.preset} label="Data" options={(Object.keys(GPRE) as GP[]).map((v) => ({ v, l: GPRE[v] }))} onChange={(p) => regen(p, st.seed)} />
          <button className="btn ghost" onClick={() => regen(st.preset, st.seed + 1)}>
            <Icon name="shuffle" size={13} /> New sample
          </button>
          <span>Click adds</span>
          <Seg value={st.cls} label="Class to add" options={[{ v: 0 as 0 | 1, l: 'Blue' }, { v: 1 as 0 | 1, l: 'Red' }]} onChange={(cls) => set((s) => ({ ...s, cls }))} />
        </>
      }
    >
      <Plot
        dom={dom}
        equal
        maxH={480}
        label="Two classes with per-class axis-aligned Gaussian ellipses, marginal bell curves and the decision boundary"
        xlabel="x₁"
        ylabel="x₂"
        heat={ok ? { key, f: (x, y) => fromLogOdds(gnbLogOdds(model, x, y).total), colors: ['--cb', '--ca', '--paper'], alpha: 0.26 } : undefined}
        onBackground={(x, y) => pts.length < 120 && set((s) => ({ ...s, pts: [...s.pts, { x: cl(x), y: cl(y), c: s.cls }] }))}
      >
        {(s) => (
          <>
            {ok &&
              [0, 1].map((c) => {
                const [mx, my, sx, sy] = gl.slice(c * 4, c * 4 + 4)
                const bottom = pathOf(s, Array.from({ length: 141 }, (_, i) => -3.5 + i * 0.05).map((x) => [x, s.iy(s.y(-3.5) - (BH * pdf(x, mx, sx)) / peak)]))
                const left = pathOf(s, Array.from({ length: 141 }, (_, i) => -3.5 + i * 0.05).map((y) => [s.ix(s.x(-3.5) + (BH * pdf(y, my, sy)) / peak), y]))
                return (
                  <g key={c}>
                    {[1, 2].map((kk) => (
                      <ellipse key={kk} cx={s.x(mx)} cy={s.y(my)} rx={s.x(kk * sx) - s.x(0)} ry={s.x(kk * sy) - s.x(0)} fill={COL[c]} fillOpacity={kk === 1 ? 0.08 : 0.03} stroke={COL[c]} strokeWidth={kk === 1 ? 1.4 : 0.9} strokeOpacity={kk === 1 ? 0.9 : 0.5} />
                    ))}
                    {st.full && <path d={covEllipse(s, pts, c as 0 | 1, 2)} fill="none" stroke={COL[c]} strokeDasharray="5 4" strokeWidth={1.2} />}
                    <path d={bottom + `L${s.x(3.5)} ${s.y(-3.5)}L${s.x(-3.5)} ${s.y(-3.5)}Z`} fill={COL[c]} fillOpacity={0.1} stroke={COL[c]} strokeWidth={1.2} />
                    <path d={left + `L${s.x(-3.5)} ${s.y(3.5)}L${s.x(-3.5)} ${s.y(-3.5)}Z`} fill={COL[c]} fillOpacity={0.1} stroke={COL[c]} strokeWidth={1.2} />
                    <circle cx={s.x(st.probe[0])} cy={s.y(-3.5) - (BH * pdf(st.probe[0], mx, sx)) / peak} r={3.5} fill={COL[c]} />
                    <circle cx={s.x(-3.5) + (BH * pdf(st.probe[1], my, sy)) / peak} cy={s.y(st.probe[1])} r={3.5} fill={COL[c]} />
                  </g>
                )
              })}
            <text x={s.x(3.5) - 6} y={s.y(-3.5) - 6} textAnchor="end" style={small}>
              p(x₁ | class)
            </text>
            <text x={s.x(-3.5) + 6} y={s.y(3.5) + 14} style={small}>
              p(x₂ | class)
            </text>
            <path d={segPath(s, boundary)} fill="none" stroke="var(--ink)" strokeWidth={1.4} />
            <line x1={s.x(st.probe[0])} x2={s.x(st.probe[0])} y1={s.y(st.probe[1])} y2={s.y(-3.5)} stroke="var(--ink-3)" strokeDasharray="3 4" />
            <line x1={s.x(st.probe[0])} x2={s.x(-3.5)} y1={s.y(st.probe[1])} y2={s.y(st.probe[1])} stroke="var(--ink-3)" strokeDasharray="3 4" />
            {pts.map((p, i) => (
              <Handle key={i} s={s} x={p.x} y={p.y} r={4} color={COL[p.c]} shape={p.c ? 'circle' : 'square'} label={`Point ${i + 1}, ${p.c ? 'red' : 'blue'}`} onMove={(x, y) => set((o) => ({ ...o, pts: o.pts.map((q, j) => (j === i ? { ...q, x: cl(x), y: cl(y) } : q)) }))} />
            ))}
            <Handle s={s} x={st.probe[0]} y={st.probe[1]} shape="diamond" color="var(--ink)" label="Probe point x" onMove={(x, y) => set((o) => ({ ...o, probe: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SpamFigure />
    <GaussianFigure />
  </>
)

export default function NaiveBayes() {
  return (
    <>
      <Question>How can a spam filter weigh dozens of clues at once without needing an example of every possible combination of words?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Bayes’ theorem turns “how often does content like this appear in spam?” into the <Term t="posterior">posterior</Term> “how likely is this email to be spam?”. The hard part is the first question.
          With 10,000 words in the dictionary, almost every email is a combination nobody has seen before, so its probability cannot be counted directly.
        </p>
        <p>
          Naive Bayes makes one bold simplification: <strong>once you know the class, each word appears independently of the others</strong>. Then an email’s probability is a product of
          per-word probabilities, and after taking logs, every word simply <em>adds</em> its own fixed vote to a running score. The figure below shows that score as a waterfall.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The email reads “free money meeting”. Two words lean spam, one leans ham. Before the email, 40% of mail is spam. What will the filter conclude?
          </>
        }
        answer={1}
        options={['Spam, clearly (over 90%)', 'Leaning spam (between 50% and 90%)', 'Leaning ham (under 50%)']}
        reveal="Press Play to read it word by word. 'meeting' pulls hard toward ham, but not quite hard enough: the answer is exactly 2 in 3."
      />
      <SpamFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write <M>{'\\ca{S}'}</M> for spam, <M>{'\\cb{H}'}</M> for ham (normal mail) and <M>{'w_1, \\dots, w_m'}</M> for the words in the email. Each class has a table of word probabilities
          <M>{'\\;\\theta_{w,c}'}</M>: the chance that a randomly picked word from a class <M>c</M> email is <M>w</M>. The naive assumption says
        </p>
        <MB>{'P(\\text{email}\\mid c) = \\theta_{w_1,c}\\,\\theta_{w_2,c}\\cdots\\theta_{w_m,c}'}</MB>
        <p>In words: the probability of the whole email is the product of the probabilities of its words, as if each word were drawn separately. Comparing the two classes as a ratio gives the decision rule:</p>
        <MB>{'\\underbrace{\\ln\\frac{P(\\ca{S}\\mid\\text{email})}{P(\\cb{H}\\mid\\text{email})}}_{\\text{log-odds}} = \\underbrace{\\ln\\frac{P(\\ca{S})}{P(\\cb{H})}}_{\\text{prior}} + \\sum_{j=1}^{m} \\underbrace{\\ln\\frac{\\theta_{w_j,\\ca{S}}}{\\theta_{w_j,\\cb{H}}}}_{\\text{evidence of word } j}'}</MB>
        <p>
          Read it as: start at the prior, then let each word push the score up (spammy word) or down (hammy word) by a fixed amount. A score of 0 is 50/50. The probability itself comes back
          through the <Term t="sigmoid">sigmoid</Term>, <M>{'P(S\\mid\\text{email}) = 1/(1 + e^{-\\text{log-odds}})'}</M>, which is what the right-hand scale of the waterfall shows.
        </p>
        <p>The word probabilities are counts with a small correction, called Laplace smoothing:</p>
        <MB>{'\\theta_{w,c} = \\frac{n_{w,c} + \\ce{\\alpha}}{N_c + \\ce{\\alpha} V}'}</MB>
        <p>
          Here <M>{'n_{w,c}'}</M> is how many times word <M>w</M> appeared in class <M>c</M>’s training emails, <M>{'N_c'}</M> is the total word count for that class and <M>V</M> is the vocabulary size
          (9 here). The smoothing strength <M>{'\\ce{\\alpha}'}</M> pretends every word was seen <M>{'\\alpha'}</M> extra times in every class. Drag the <M>{'\\alpha'}</M> slider and watch the bars
          shrink toward the violet uniform line.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            The training set has 40 spam and 60 ham emails, with 91 spam words and 191 ham words in total. With <M>{'\\alpha = 1'}</M> and <M>{'V = 9'}</M> the denominators are{' '}
            <M>{'91 + 9 = 100'}</M> and <M>{'191 + 9 = 200'}</M>. Classify “free money meeting” (press <b>Worked example</b>).
          </p>
          <ol>
            <li>
              Prior: <M>{'\\ln(40/60) = \\ln(2/3) \\approx -0.41'}</M>.
            </li>
            <li>
              free: spam count 24, ham count 5, so <M>{'\\ln\\frac{25/100}{6/200} = \\ln\\frac{0.25}{0.03} \\approx +2.12'}</M>.
            </li>
            <li>
              money: <M>{'\\ln\\frac{18/100}{10/200} = \\ln\\frac{0.18}{0.05} = \\ln 3.6 \\approx +1.28'}</M>.
            </li>
            <li>
              meeting: <M>{'\\ln\\frac{2/100}{40/200} = \\ln\\frac{0.02}{0.20} = \\ln 0.1 \\approx -2.30'}</M>.
            </li>
            <li>
              Sum: <M>{'-0.41 + 2.12 + 1.28 - 2.30 = 0.69 = \\ln 2'}</M>. The odds are 2 to 1, so <M>{'P(S\\mid\\text{email}) = 2/3 \\approx 0.667'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Without logs the same thing is a product: <M>{'\\tfrac23 \\times \\tfrac{25}{3} \\times 3.6 \\times 0.1 = 2'}</M>. Step through the figure with <b>Next word</b> and match each bar.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="From Bayes’ theorem to a sum of votes">
        <Steps
          rows={[
            ['P(S\\mid x) = \\dfrac{P(x\\mid S)\\,P(S)}{P(x)}', 'Bayes’ theorem, with x standing for the whole email.'],
            ['\\dfrac{P(S\\mid x)}{P(H\\mid x)} = \\dfrac{P(x\\mid S)\\,P(S)}{P(x\\mid H)\\,P(H)}', 'Write the same theorem for ham and divide. P(x), the hard-to-know probability of the email itself, cancels.'],
            ['P(x\\mid S) = \\prod_{j=1}^{m} \\theta_{w_j,S}', 'The naive assumption: given the class, words are independent, so their probabilities multiply. ∏ means “multiply over j”.'],
            ['\\ln\\dfrac{P(S\\mid x)}{P(H\\mid x)} = \\ln\\dfrac{P(S)}{P(H)} + \\sum_{j=1}^{m}\\ln\\dfrac{\\theta_{w_j,S}}{\\theta_{w_j,H}}', 'Take logs: the log of a product is the sum of the logs, and the log of a ratio is a difference.'],
            ['P(S\\mid x) = \\dfrac{e^{z}}{1 + e^{z}} = \\dfrac{1}{1 + e^{-z}}', 'Call the log-odds z. The odds are p/(1 − p) = e^z; solve for p using P(H|x) = 1 − P(S|x).'],
          ]}
        />
        <p>
          Two practical wins fall out. Adding logs avoids multiplying hundreds of tiny numbers, which would underflow to exactly 0 on a computer. And the decision rule is a weighted sum of word
          counts, the same shape as logistic regression; naive Bayes just sets the weights by counting instead of by gradient descent.
        </p>
        <Deeper title="Why smoothing matters: the free lunch">
          <p>
            “lunch” never appears in the spam training emails. With <M>{'\\alpha = 0'}</M> its spam probability is exactly 0, its evidence is <M>{'\\ln 0 = -\\infty'}</M>, and one word vetoes the
            whole email no matter how spammy the rest is. Press <b>Free lunch</b> in Figure 1 to see it, then nudge <M>{'\\alpha'}</M> up to 0.1.
          </p>
          <p>
            Large <M>{'\\alpha'}</M> goes too far the other way: every <M>{'\\theta'}</M> approaches <M>{'1/V'}</M> in both classes, every word’s evidence approaches 0, and the filter just returns
            the prior. The default <M>{'\\alpha = 1'}</M> (“add-one”) is the usual compromise; in practice it is tuned on held-out data like any <Term t="hyper">hyperparameter</Term>.
          </p>
        </Deeper>
      </Section>

      <Section id="gaussian" no="§5" title="Continuous features: Gaussian naive Bayes">
        <p>
          Words are things you count. For measurements like height or petal length, replace each word table with a bell curve per feature per class, with its own mean <M>{'\\mu_{c,j}'}</M> and variance{' '}
          <M>{'\\sigma^2_{c,j}'}</M> (the squared spread), both estimated from that class’s points:
        </p>
        <MB>{'p(x_j\\mid c) = \\frac{1}{\\sqrt{2\\pi\\sigma_{c,j}^2}}\\exp\\!\\left(-\\frac{(x_j - \\mu_{c,j})^2}{2\\sigma_{c,j}^2}\\right)'}</MB>
        <p>
          The log-odds is still prior plus one term per feature. In Figure 2 the bells sit on the edges of the plot: the bottom ones for <M>{'x_1'}</M>, the left ones for <M>{'x_2'}</M>. A point’s
          evidence from <M>{'x_1'}</M> is the log of the ratio of the two bottom bell heights above it.
        </p>
        <GaussianFigure no="2" />
        <p>
          Multiplying one bell along <M>{'x_1'}</M> by one along <M>{'x_2'}</M> gives an oval whose axes line up with the plot axes. That is the “naive” part made visible: the ovals cannot tilt.
          Choose <b>Tilted classes</b> and switch on the true spread: the data lean diagonally, but the model only sees the horizontal and vertical shadows. The boundary bends when the classes
          have different spreads, because each feature term is quadratic in <M>{'x_j'}</M>.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Spam and text filters.</strong> Bayesian spam filtering made naive Bayes famous in the early 2000s. It is still a standard first baseline for text classification (topic,
            sentiment, language) because training is a single counting pass and it copes well with little data.
          </p>
          <p>
            <strong>Generative versus discriminative.</strong> Naive Bayes models how each class generates data, then applies Bayes’ theorem. Logistic regression models the class probability
            directly. With word counts as features, both end in a sigmoid of a weighted sum; they differ in how the weights are found.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The independence trick everywhere.</strong> Assuming features are independent given a hidden cause also underlies many mixture models and topic models, because it turns one
            impossible joint table into many small ones.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Skipping smoothing.</strong> A single word never seen in one class gives probability 0 and a veto of <M>{'-\\infty'}</M>.
            </>,
            <>
              <strong>Multiplying raw probabilities.</strong> The product of a few hundred numbers below 0.01 underflows to 0 in floating point. Add log-probabilities instead.
            </>,
            <>
              <strong>Trusting the probabilities too much.</strong> Correlated words (“click” and “unsubscribe” tend to come together) are counted as separate evidence, so the score is
              overconfident. The ranking of emails is usually fine; the percentages are not calibrated.
            </>,
            <>
              <strong>Dropping the prior.</strong> When one class is rare, the prior term is large and negative. Ignoring it inflates false alarms, exactly the base-rate trap from Bayes’ theorem.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="winner"
          prompt={
            <>
              With <M>{'\\alpha = 1'}</M>, “winner” has <M>{'\\theta_{S} = 0.12'}</M> and <M>{'\\theta_{H} = 0.01'}</M>. What is its evidence <M>{'\\ln(\\theta_S/\\theta_H)'}</M>?
            </>
          }
          answer={2.4849}
          tol={0.01}
          hint="Divide first (0.12 / 0.01), then take the natural log."
          solution={<M>{'\\ln 12 \\approx 2.48'}</M>}
        />
        <NumQ
          id="work"
          prompt={
            <>
              With <M>{'\\alpha = 1'}</M>, what is <M>{'P(\\text{spam}\\mid\\text{“thanks project”})'}</M>? Use <M>{'\\theta'}</M> values thanks 0.06 vs 0.25 and project 0.03 vs 0.16. Give three
              decimals.
            </>
          }
          answer={0.0291}
          tol={0.03}
          hint="Multiply the prior odds 2/3 by each ratio to get the posterior odds, then convert odds o to probability o / (1 + o)."
          solution={
            <>
              Odds <M>{'\\tfrac23 \\times \\tfrac{0.06}{0.25} \\times \\tfrac{0.03}{0.16} = \\tfrac23 \\times 0.24 \\times 0.1875 = 0.03'}</M>, so <M>{'P = 0.03/1.03 \\approx 0.029'}</M>. Check
              with the <b>Work email</b> preset after removing “meeting”.
            </>
          }
        />
        <MCQ
          id="naive"
          prompt="What exactly does the “naive” assumption say?"
          choices={[
            { t: 'Words are independent of each other in all emails', why: 'Overall, words are strongly related: “free” and “winner” rise together because both are common in spam. The assumption only holds once the class is fixed.' },
            { t: 'Words are independent of each other once the class is known', ok: true, why: 'Conditional independence given the class. That is what lets P(email | class) split into a product of per-word probabilities.' },
            { t: 'Every word is equally informative', why: 'Each word gets its own evidence ln(θ_S/θ_H), which differs a lot from word to word.' },
            { t: 'Spam and ham are equally likely in advance', why: 'The prior P(S)/P(H) is estimated from the data (40 vs 60 here) and enters as its own term.' },
          ]}
        />
        <MCQ
          id="alpha"
          prompt="You set the smoothing α to a huge value. What does the filter output for any email?"
          choices={[
            { t: 'Always 50%', why: 'The word evidence vanishes, but the prior term ln(0.4/0.6) remains.' },
            { t: 'The prior, 40%', ok: true, why: 'Every θ tends to 1/V in both classes, so every word’s evidence tends to ln 1 = 0 and only the prior is left.' },
            { t: 'Always 100% spam', why: 'Smoothing pulls both classes toward the same uniform table; it does not favour either class.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Naive Bayes lets every feature vote at once. Decision trees do the opposite: they ask one question at a time, choosing each question by how much it reduces uncertainty.
      </Callout>
    </>
  )
}
