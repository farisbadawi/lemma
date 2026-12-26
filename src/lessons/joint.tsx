import { useMemo, useRef, useState } from 'react'
import { usePersistent } from '../lib/store'
import { biNormalPdf, condGaussian, condRow, correlate, independenceGap, marginals, mosaic, normalizeTable, productOfMarginals, seasonTables } from '../math/joint'
import { mulberry32, normalPdf, randn } from '../math/prob'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const ROWS = ['Sun', 'Cloud', 'Rain']
const COLS = ['No umbrella', 'Umbrella']
const WEATHER = [
  [40, 5],
  [20, 10],
  [5, 20],
]
const INDEP = [
  [30, 20],
  [18, 12],
  [12, 8],
]
const TXT = { font: '500 12px var(--mono)', fill: 'var(--ink)' }
const LBL = { font: '500 12.5px var(--sans)', fill: 'var(--ink-2)' }
const CSS =
  '@keyframes jstretch{from{transform:scaleX(var(--s0))}to{transform:none}}@keyframes jfade{from{opacity:0}to{opacity:1}}' +
  '.j-stretch{transform-box:view-box;animation:jstretch .9s cubic-bezier(.2,.7,.2,1) .2s both}.j-fade{animation:jfade .35s ease 1.05s both}' +
  '@media (prefers-reduced-motion:reduce){.j-stretch,.j-fade{animation:none}}'

/* Geometry of Figure 1 (SVG user units). */
const X0 = 92, Y0 = 40, GW = 300, GH = 210, RB = X0 + GW + 12, BB = Y0 + GH + 12, CY = BB + 104

/** Every rectangle of Figure 1 for one view: 6 cells, 3 row-total bars, 2 column-total bars. Mosaic mode turns all of them into areas. */
function layout(J: number[][], mos: boolean) {
  const { row, col } = marginals(J)
  const cells = mos
    ? mosaic(J).map(([x, y, w, h]) => [X0 + x * GW + 1, Y0 + y * GH + 1, Math.max(0, w * GW - 2), Math.max(0, h * GH - 2)])
    : J.flatMap((r, i) => r.map((_, j) => [X0 + (j * GW) / 2 + 2, Y0 + (i * GH) / 3 + 2, GW / 2 - 4, GH / 3 - 4]))
  let cy = 0
  const rows = row.map((p, i) => {
    const r = mos ? [RB, Y0 + cy * GH + 1, 14, Math.max(0, p * GH - 2)] : [RB, Y0 + ((i + 0.5) * GH) / 3 - 13, p * 170, 26]
    cy += p
    return r
  })
  let cx = 0
  const cols = col.map((p, j) => {
    const r = mos ? [X0 + cx * GW + 1, BB, Math.max(0, p * GW - 2), 14] : [X0 + ((j + 0.5) * GW) / 2 - 22, BB, 44, p * 72]
    cx += p
    return r
  })
  return [...cells, ...rows, ...cols]
}

export function TableFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('joint', { W: WEATHER, sel: 2, mos: false })
  const [replay, setReplay] = useState(0)
  const J = normalizeTable(st.W)
  const { row, col } = marginals(J)
  const P = productOfMarginals(J)
  const gap = independenceGap(J)
  const indep = gap < 0.005
  const i = st.sel
  const c = condRow(J, i)
  const days = st.W.flat().reduce((s, v) => s + v, 0)
  const flat = useGlide(layout(J, st.mos).flat(), 30)
  const R = Array.from({ length: flat.length / 4 }, (_, k) => flat.slice(4 * k, 4 * k + 4))
  const cellMax = Math.max(...J.flat())
  const drag = useRef<{ i: number; j: number; y: number; v: number; moved: boolean } | null>(null)
  const setCell = (a: number, b: number, v: number) => set((s) => ({ ...s, W: s.W.map((r, ri) => r.map((x, cj) => (ri === a && cj === b ? Math.max(0, Math.min(99, Math.round(v))) : x))) }))
  const select = (r: number) => (set((s) => ({ ...s, sel: r })), setReplay((n) => n + 1))
  const rowBox = [R[2 * i][0], R[2 * i][1], R[2 * i + 1][0] + R[2 * i + 1][2] - R[2 * i][0], R[2 * i][3]]
  const name = ROWS[i].toLowerCase()
  return (
    <Figure
      no={no}
      title="A joint table, its margins, and one conditional slice"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setReplay((n) => n + 1))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`P(\\text{umbrella}\\mid \\text{${name}}) = \\frac{\\cb{P(\\text{${name}}, \\text{umbrella})}}{\\ce{P(\\text{${name}})}} = \\frac{\\cb{${fmt(J[i][1], 3)}}}{\\ce{${fmt(row[i], 3)}}} = \\cd{${fmt(c[1], 3)}}`, true) }} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\cb{P(\\text{${name}},\\text{umb.})} &= ${fmt(J[i][1], 3)}\\\\ \\ce{P(\\text{${name}})\\,P(\\text{umb.})} &= ${fmt(row[i], 2)}\\times${fmt(col[1], 2)} = ${fmt(P[i][1], 3)}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              [<Key c="ce">{'P(\\text{umbrella})'}</Key>, fmt(col[1], 3)],
              [<Key c="cd">{`P(\\text{umbrella}\\mid\\text{${name}})`}</Key>, fmt(c[1], 3)],
              [<>Largest gap from independence <M>{'\\max |P(x,y) - P(x)P(y)|'}</M></>, fmt(gap, 3)],
              ['Days in the table', String(days)],
            ]}
          />
          <span className={'badge ' + (indep ? 'ok' : 'warn')}>{indep ? 'Independent: every cell equals P(x)P(y)' : 'Dependent: weather changes the umbrella odds'}</span>
          <div className="hint">Drag a cell up or down to change how many days it holds. Click a row or its name to condition on it.</div>
        </>
      }
      foot={
        <>
          <Seg value={st.mos ? 'm' : 't'} label="View" options={[{ v: 't', l: 'Table (colour = probability)' }, { v: 'm', l: 'Mosaic (area = probability)' }]} onChange={(v) => set((s) => ({ ...s, mos: v === 'm' }))} />
          <button className="btn" onClick={() => set((s) => ({ ...s, W: INDEP }))}>Independent example</button>
          <button className="btn" onClick={() => set((s) => ({ ...s, W: productOfMarginals(normalizeTable(s.W)).map((r) => r.map((v) => +(v * 100).toFixed(1))) }))}>
            Keep the margins, remove the link
          </button>
        </>
      }
    >
      <svg viewBox={`0 0 ${RB + 210} ${CY + 58}`} width="100%" role="img" aria-label="Joint probability table of weather and umbrella" style={{ display: 'block', touchAction: 'none', userSelect: 'none' }}>
        <style>{CSS}</style>
        {R.slice(0, 6).map(([x, y, w, h], k) => {
          const [a, b] = [Math.floor(k / 2), k % 2]
          const v = J[a][b]
          const fill = st.mos ? `color-mix(in oklab, var(--cb) ${b ? 52 : 20}%, var(--sheet))` : `color-mix(in oklab, var(--cb) ${Math.round(6 + (64 * v) / cellMax)}%, var(--sheet))`
          return (
            <g
              key={k}
              tabIndex={0}
              role="slider"
              aria-label={`${ROWS[a]}, ${COLS[b]}: ${st.W[a][b]} days`}
              aria-valuenow={st.W[a][b]}
              style={{ cursor: 'ns-resize', outline: 'none' }}
              onPointerDown={(e) => {
                ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
                drag.current = { i: a, j: b, y: e.clientY, v: st.W[a][b], moved: false }
              }}
              onPointerMove={(e) => {
                const d = drag.current
                if (!d) return
                if (Math.abs(d.y - e.clientY) > 3) d.moved = true
                if (d.moved) setCell(d.i, d.j, d.v + (d.y - e.clientY) * 0.3)
              }}
              onPointerUp={() => {
                const d = drag.current
                drag.current = null
                if (d && !d.moved) select(d.i)
              }}
              onKeyDown={(e) => {
                const dv = e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0
                if (dv) (e.preventDefault(), setCell(a, b, st.W[a][b] + dv))
                if (e.key === 'Enter' || e.key === ' ') (e.preventDefault(), select(a))
              }}
            >
              <rect x={x} y={y} width={w} height={h} rx={3} style={{ fill, transition: 'fill .4s' }} />
              {w > 40 && h > 22 && (
                <text x={x + w / 2} y={y + h / 2 + (st.mos ? 4 : 0)} textAnchor="middle" style={{ ...TXT, fill: (st.mos ? b === 1 : v > cellMax * 0.6) ? 'var(--sheet)' : 'var(--ink)' }}>
                  {fmt(v, 2)}
                </text>
              )}
              {!st.mos && (
                <text x={x + w / 2} y={y + h / 2 + 16} textAnchor="middle" style={{ ...LBL, fontSize: 11, fill: v > cellMax * 0.6 ? 'var(--sheet)' : 'var(--ink-3)' }}>
                  {st.W[a][b]} days
                </text>
              )}
            </g>
          )
        })}
        <rect x={rowBox[0] - 2} y={rowBox[1] - 2} width={rowBox[2] + 4} height={rowBox[3] + 4} rx={4} fill="none" stroke="var(--ca)" strokeWidth={2} pointerEvents="none" />
        {ROWS.map((r, k) => (
          <text key={r} x={X0 - 10} y={R[2 * k][1] + R[2 * k][3] / 2 + 4} textAnchor="end" onClick={() => select(k)} style={{ ...LBL, cursor: 'pointer', fontWeight: k === i ? 700 : 500, fill: k === i ? 'var(--ca)' : 'var(--ink-2)' }}>
            {r}
          </text>
        ))}
        {COLS.map((cn, k) => (
          <text key={cn} x={R[k][0] + R[k][2] / 2} y={Y0 - 10} textAnchor="middle" style={LBL}>
            {cn}
          </text>
        ))}
        <g style={{ opacity: st.mos ? 1 : 0, transition: 'opacity .4s' }} pointerEvents="none">
          <line x1={X0 + col[0] * GW} x2={X0 + col[0] * GW} y1={Y0 - 4} y2={Y0 + GH + 4} stroke="var(--ce)" strokeWidth={1.5} strokeDasharray="5 4" />
          <text x={X0 + col[0] * GW + 5} y={Y0 + GH - 6} style={{ ...LBL, fontSize: 11, fill: 'var(--ce)' }}>
            where every split sits if independent
          </text>
        </g>
        {R.slice(6, 9).map(([x, y, w, h], k) => (
          <g key={k}>
            <rect x={x} y={y} width={w} height={h} rx={2} fill="var(--ce)" fillOpacity={0.55} />
            <text x={x + w + 6} y={y + h / 2 + 4} style={{ ...TXT, fill: 'var(--ce)' }}>{fmt(row[k], 2)}</text>
          </g>
        ))}
        <text x={RB} y={Y0 - 10} style={{ ...LBL, fill: 'var(--ce)' }}>P(weather)</text>
        {R.slice(9, 11).map(([x, y, w, h], k) => (
          <g key={k}>
            <rect x={x} y={y} width={w} height={h} rx={2} fill="var(--ce)" fillOpacity={k ? 0.75 : 0.4} />
            <text x={x + w / 2} y={y + h + 14} textAnchor="middle" style={{ ...TXT, fill: 'var(--ce)' }}>{fmt(col[k], 2)}</text>
          </g>
        ))}
        <text x={X0 - 10} y={BB + 11} textAnchor="end" style={{ ...LBL, fill: 'var(--ce)' }}>P(umbrella?)</text>
        <text x={X0} y={CY - 12} style={{ ...LBL, fill: 'var(--cd)' }}>
          P(umbrella? | {name}): the {name} row stretched by 1/{fmt(row[i], 2)} so it totals 1
        </text>
        <rect x={X0} y={CY} width={GW} height={26} rx={3} fill="none" stroke="var(--ink-4)" strokeDasharray="3 3" />
        <rect x={X0} y={CY} width={row[i] * GW} height={26} rx={3} fill="none" stroke="var(--cb)" strokeDasharray="2 3" />
        <g key={`${i}-${replay}`}>
          <g className="j-stretch" style={{ ['--s0' as string]: String(Math.max(0.02, row[i])), transformOrigin: `${X0}px 0` }}>
            <rect x={X0} y={CY} width={c[0] * GW} height={26} fill="var(--cd)" fillOpacity={0.3} />
            <rect x={X0 + c[0] * GW} y={CY} width={c[1] * GW} height={26} fill="var(--cd)" fillOpacity={0.75} />
          </g>
          <g className="j-fade">
            {c[0] * GW > 70 && <text x={X0 + 6} y={CY + 17} style={TXT}>no {fmt(c[0], 2)}</text>}
            {c[1] * GW > 70 && <text x={X0 + GW - 6} y={CY + 17} textAnchor="end" style={{ ...TXT, fill: 'var(--sheet)' }}>umbrella {fmt(c[1], 2)}</text>}
          </g>
        </g>
        <text x={X0 + GW + 8} y={CY + 17} style={{ ...TXT, fill: 'var(--ink-3)' }}>total 1</text>
      </svg>
    </Figure>
  )
}

export function GaussFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('joint-gauss', { rho: 0.7, x0: 1.2, pts: true })
  const Z = useMemo(() => {
    const r = mulberry32(11)
    return Array.from({ length: 300 }, () => [randn(r), randn(r)])
  }, [])
  const [rho, x0] = useGlide([st.rho, st.x0], 0.2)
  const cg = condGaussian(x0, rho)
  const pts = Z.map(([a, b]) => correlate(a, b, rho))
  const near = pts.filter(([x]) => Math.abs(x - x0) < 0.25)
  const nearMean = near.reduce((s, p) => s + p[1], 0) / Math.max(1, near.length)
  const K = 1.4 // x-units per unit of density for the sideways curves
  const ys = Array.from({ length: 181 }, (_, k) => -3.6 + (7.2 * k) / 180)
  const peak = biNormalPdf(0, 0, rho)
  const ell = (r: number) => Array.from({ length: 121 }, (_, k) => {
    const t = (k / 120) * 2 * Math.PI
    const [a, b] = [r * Math.sqrt(1 + rho) * Math.cos(t), r * Math.sqrt(1 - rho) * Math.sin(t)]
    return [(a + b) / Math.SQRT2, (a - b) / Math.SQRT2]
  })
  return (
    <Figure
      no={no}
      title="A continuous joint: slicing a bivariate Gaussian"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}Y \\mid X{=}\\ca{${fmt(st.x0)}} &\\sim \\mathcal N\\big(\\ca{${fmt(st.rho)}}\\cdot\\ca{${fmt(st.x0)}},\\ 1-\\ca{${fmt(st.rho)}}^2\\big)\\\\ &= \\mathcal N(\\cd{${fmt(st.rho * st.x0)}},\\ \\cd{${fmt(1 - st.rho ** 2)}})\\end{aligned}`, true) }} />
          <Slider label="\rho \text{ (correlation)}" value={st.rho} min={-0.95} max={0.95} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, rho: v }))} />
          <Slider label="x_0 \text{ (where we slice)}" value={st.x0} min={-2.5} max={2.5} step={0.05} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, x0: v }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Average of Y on the slice">{'\\E[Y\\mid X=x_0]'}</Key>, fmt(cg.mean, 2)],
              [<Key c="cb">{'\\text{avg } y \\text{ of nearby points}'}</Key>, near.length ? `${fmt(nearMean, 2)} (${near.length} pts)` : '…'],
              ['Spread of Y on the slice', fmt(cg.sd, 2)],
              [<Key c="ce">{'\\text{sd of } Y \\text{ alone}'}</Key>, '1.00'],
            ]}
          />
          <div className="hint">The green curve is the joint density read along the slice, rescaled to area 1. Its centre rides the green line ρx; at ρ = 0 it matches the violet marginal exactly.</div>
        </>
      }
      foot={
        <>
          <Seg value={String(st.rho)} label="Correlation presets" options={[{ v: '0', l: 'ρ = 0' }, { v: '0.8', l: 'ρ = 0.8' }, { v: '-0.8', l: 'ρ = −0.8' }]} onChange={(v) => set((s) => ({ ...s, rho: +v }))} />
          <Toggle checked={st.pts} onChange={(b) => set((s) => ({ ...s, pts: b }))}>
            Show 300 samples
          </Toggle>
        </>
      }
    >
      <Plot dom={[-3.6, 3.6, -3.6, 3.6]} equal maxH={460} label="Bivariate Gaussian with a conditional slice" xlabel="x" ylabel="y" heat={{ key: `bn${rho.toFixed(3)}`, f: (x, y) => biNormalPdf(x, y, rho) / peak, colors: ['--sheet', '--cb'], alpha: 0.45 }}>
        {(s) => (
          <>
            {[1, 2].map((r) => <path key={r} d={pathOf(s, ell(r))} fill="none" stroke="var(--cb)" strokeOpacity={0.45} strokeWidth={1} />)}
            <line x1={s.x(-3.6)} y1={s.y(-3.6 * rho)} x2={s.x(3.6)} y2={s.y(3.6 * rho)} stroke="var(--cd)" strokeWidth={1.2} strokeDasharray="6 5" />
            <text x={s.x(3.4)} y={s.y(3.4 * rho) + (rho > 0 ? 16 : -8)} textAnchor="end" style={{ font: 'italic 13px var(--serif)', fill: 'var(--cd)' }}>E[Y | X = x] = ρx</text>
            <rect x={s.x(x0 - 0.25)} y={s.y(3.6)} width={s.x(0.5) - s.x(0)} height={s.y(-3.6) - s.y(3.6)} fill="var(--ca)" fillOpacity={0.07} />
            {st.pts && pts.map(([x, y], k) => {
              const on = Math.abs(x - x0) < 0.25
              return <circle key={k} cx={s.x(x)} cy={s.y(y)} r={on ? 3.2 : 2} fill={on ? 'var(--cd)' : 'var(--cb)'} fillOpacity={on ? 0.95 : 0.35} />
            })}
            <path d={pathOf(s, ys.map((y) => [x0 + K * normalPdf(y, 0, 1), y]))} fill="none" stroke="var(--ce)" strokeWidth={1.3} strokeDasharray="4 4" />
            <path d={pathOf(s, [[x0, -3.6], ...ys.map((y) => [x0 + K * normalPdf(y, cg.mean, cg.sd), y]), [x0, 3.6]])} fill="var(--cd)" fillOpacity={0.16} stroke="var(--cd)" strokeWidth={1.8} />
            <line x1={s.x(x0)} x2={s.x(x0)} y1={s.y(-3.6)} y2={s.y(3.6)} stroke="var(--ca)" strokeWidth={1.2} />
            <circle cx={s.x(x0)} cy={s.y(cg.mean)} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
            <Handle s={s} x={x0} y={-3.25} color="var(--ca)" shape="diamond" r={6} label="Slice position x0" onMove={(x) => set((q) => ({ ...q, x0: +Math.max(-2.5, Math.min(2.5, x)).toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export function SeasonFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('joint-ci', { k: 0.8, scope: 'all' as 'all' | 'summer' | 'winter' })
  const T = seasonTables(0.5, [0.4 + 0.35 * st.k, 0.4 - 0.35 * st.k], [0.2 + 0.18 * st.k, 0.2 - 0.18 * st.k])[st.scope]
  const W = 330, H = 220, L = 110, Tp = 30
  const R = useGlide(mosaic(T).flatMap(([x, y, w, h]) => [L + x * W + 1, Tp + y * H + 1, Math.max(0, w * W - 2), Math.max(0, h * H - 2)]), 20)
  const cell = (k: number) => R.slice(4 * k, 4 * k + 4)
  const [b1, b0] = [condRow(T, 1)[1], condRow(T, 0)[1]]
  const pB = marginals(T).col[1]
  const indep = Math.abs(b1 - b0) < 0.005
  const scopeTxt = st.scope === 'all' ? '' : `,\\ \\text{${st.scope}}`
  return (
    <Figure
      no={no}
      title="Conditional independence: a hidden common cause"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}P(\\text{burn}\\mid \\text{ice}${scopeTxt}) &= \\cd{${fmt(b1, 3)}}\\\\ P(\\text{burn}\\mid \\text{no ice}${scopeTxt}) &= \\cd{${fmt(b0, 3)}}\\end{aligned}`, true) }} />
          <Slider label="\text{how strongly the season drives both}" value={st.k} min={0} max={1} color="var(--ca)" onChange={(k) => set((s) => ({ ...s, k }))} />
          <Readout rows={[[<Key c="ce">{'P(\\text{burn})'}</Key>, fmt(pB, 3)], [<>Largest gap from independence <M>{'\\max|P(a,b)-P(a)P(b)|'}</M></>, fmt(independenceGap(T), 4)]]} />
          <span className={'badge ' + (indep ? 'ok' : 'warn')}>{indep ? 'Independent in this view' : 'Dependent in this view'}</span>
          <div className="hint">Within one season, eating ice cream does not change the sunburn odds: the splits line up. Pool the seasons and ice cream becomes a clue about summer, and so about sunburn.</div>
        </>
      }
      foot={<Seg value={st.scope} label="Which days" options={[{ v: 'all', l: 'All days' }, { v: 'summer', l: 'Summer only' }, { v: 'winter', l: 'Winter only' }]} onChange={(scope) => set((s) => ({ ...s, scope }))} />}
    >
      <svg viewBox={`0 0 ${L + W + 150} ${Tp + H + 30}`} width="100%" role="img" aria-label="Mosaic of ice cream and sunburn" style={{ display: 'block' }}>
        {[0, 1, 2, 3].map((k) => {
          const [x, y, w, h] = cell(k)
          return (
            <g key={k}>
              <rect x={x} y={y} width={w} height={h} rx={3} style={{ fill: `color-mix(in oklab, var(--cb) ${k % 2 ? 55 : 18}%, var(--sheet))` }} />
              {w > 40 && h > 18 && <text x={x + w / 2} y={y + h / 2 + 4} textAnchor="middle" style={{ ...TXT, fill: k % 2 ? 'var(--sheet)' : 'var(--ink)' }}>{fmt(T[k >> 1][k % 2], 3)}</text>}
            </g>
          )
        })}
        {['No ice cream', 'Ice cream'].map((r, k) => (
          <g key={r}>
            <text x={L - 10} y={cell(2 * k)[1] + cell(2 * k)[3] / 2 + 4} textAnchor="end" style={LBL}>{r}</text>
            <text x={L + W + 10} y={cell(2 * k)[1] + cell(2 * k)[3] / 2 + 4} style={{ ...TXT, fill: 'var(--cd)' }}>burn: {fmt(k ? b1 : b0, 2)}</text>
          </g>
        ))}
        <text x={L} y={Tp - 10} style={LBL}>no sunburn</text>
        <text x={L + W} y={Tp - 10} textAnchor="end" style={LBL}>sunburn</text>
        <line x1={L + (1 - pB) * W} x2={L + (1 - pB) * W} y1={Tp - 4} y2={Tp + H + 4} stroke="var(--ce)" strokeWidth={1.5} strokeDasharray="5 4" />
        <text x={L + (1 - pB) * W} y={Tp + H + 18} textAnchor="middle" style={{ ...LBL, fontSize: 11, fill: 'var(--ce)' }}>independent split</text>
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <TableFigure />
    <GaussFigure />
  </>
)

export default function Joint() {
  return (
    <>
      <Question>You see people outside carrying umbrellas. How much does that tell you about the weather, and how do you describe two uncertain things at once?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Record 100 days: the weather (sun, cloud, rain) and whether you took an umbrella. Count each combination and you get a table with one cell per pair. Divide by 100 and each cell is a
          probability. That table is the <b>joint distribution</b>: it holds everything there is to know about the two variables together.
        </p>
        <p>
          Two questions come straight out of it. Add up a row and you get how often that weather happens, ignoring umbrellas: a <b>marginal</b> (people wrote these totals in the margin).
          Keep only one row, say rainy days, and ask how umbrellas split <em>within</em> it: a <Term t="conditional">conditional</Term> distribution. A row on its own sums to less than 1,
          so you rescale it until it does.
        </p>
      </Section>

      <Predict
        prompt={<>In the default table, 20 of the 100 days were rainy with an umbrella. Click the Rain row. On rainy days, how often is an umbrella carried?</>}
        answer={2}
        options={['20%', '35%', '80%']}
        reveal="20% is the share of all days. Rainy days are only 25 of them, and 20 of those 25 had umbrellas: 80%. Watch the slice stretch by 1/0.25 = 4."
      />
      <TableFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          For two discrete variables <M>X</M> and <M>Y</M>, the joint distribution assigns a probability to every pair, and all cells sum to 1:
        </p>
        <MB>{'\\cb{p(x, y)} = P(X = x \\text{ and } Y = y), \\qquad \\sum_x \\sum_y \\cb{p(x,y)} = 1'}</MB>
        <p>The marginal of <M>X</M> adds a row across every <M>y</M>; this is called the <b>sum rule</b>:</p>
        <MB>{'\\ce{p(x)} = \\sum_y \\cb{p(x, y)}'}</MB>
        <p>Read: “the chance of weather <M>x</M> is the total of its row.” The conditional divides a row by its total:</p>
        <MB>{'\\cd{p(y \\mid x)} = \\frac{\\cb{p(x, y)}}{\\ce{p(x)}} \\quad\\Longleftrightarrow\\quad \\cb{p(x,y)} = \\ce{p(x)}\\,\\cd{p(y\\mid x)}'}</MB>
        <p>
          Read: “the chance of <M>y</M> given <M>x</M> is the cell divided by the row total.” The right-hand form, the <b>product rule</b>, says the same thing backwards: the chance of both is
          the chance of the row times the chance of the column within that row. The bar <M>{'\\mid'}</M> is read “given”.
        </p>
        <p>
          <M>X</M> and <M>Y</M> are <b>independent</b> when knowing <M>x</M> never changes the odds of <M>y</M>: <M>{'p(y\\mid x) = p(y)'}</M> for every row. Equivalently, every cell equals
          the product of its margins, <M>{'p(x,y) = p(x)\\,p(y)'}</M>. In the mosaic view this is visible at a glance: every row splits at the same place.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Use Figure 1’s default table (days out of 100).</p>
          <ol>
            <li>
              Marginals: <M>{'P(\\text{rain}) = (5 + 20)/100 = 0.25'}</M>; <M>{'P(\\text{umbrella}) = (5 + 10 + 20)/100 = 0.35'}</M>.
            </li>
            <li>
              Conditional: <M>{'P(\\text{umbrella}\\mid\\text{rain}) = 0.20 / 0.25 = 0.80'}</M>. On sunny days it is <M>{'0.05/0.45 \\approx 0.11'}</M>.
            </li>
            <li>
              Independence check: <M>{'P(\\text{rain})P(\\text{umbrella}) = 0.25 \\times 0.35 = 0.0875'}</M>, but the cell holds 0.20. One mismatch is enough: dependent.
            </li>
            <li>
              The other direction: <M>{'P(\\text{rain}\\mid\\text{umbrella}) = 0.20/0.35 \\approx 0.57'}</M>. Same cell, different total, different answer. This is Bayes’ theorem in table form.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Click Rain in Figure 1 and compare the live equations. Then press “Keep the margins, remove the link” and see 0.0875 appear in that cell.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the two independence tests agree">
        <Steps
          rows={[
            ['\\sum_y p(y\\mid x) = \\sum_y \\frac{p(x,y)}{p(x)} = \\frac{p(x)}{p(x)} = 1', 'A conditional is a real distribution: the row total over itself. This is the stretch in Figure 1.'],
            ['p(x,y) = p(x)\\,p(y\\mid x)', 'Product rule: multiply the definition of p(y | x) through by p(x).'],
            ['p(y\\mid x) = p(y) \\;\\Rightarrow\\; p(x,y) = p(x)\\,p(y)', 'If every row has the same conditional as the overall column split, substitute it into the product rule.'],
            ['p(x,y) = p(x)\\,p(y) \\;\\Rightarrow\\; p(y\\mid x) = \\frac{p(x)p(y)}{p(x)} = p(y)', 'Conversely, divide by p(x) (for rows with p(x) > 0). So the two tests are the same test.'],
          ]}
        />
        <Deeper title="Continuous variables: rows become slices">
          <p>
            For continuous <M>X, Y</M> the table becomes a density surface <M>{'p(x,y)'}</M>, sums become integrals, and a row becomes a vertical slice at <M>{'x = x_0'}</M>. The rules
            do not change: <M>{'p(y\\mid x_0) = p(x_0, y)/p(x_0)'}</M>, the slice rescaled to area 1. For a bivariate Gaussian with correlation <M>{'\\rho'}</M> (both variables with mean 0
            and standard deviation 1) the slice is again Gaussian, with mean <M>{'\\rho x_0'}</M> and variance <M>{'1-\\rho^2'}</M>.
          </p>
        </Deeper>
      </Section>

      <Predict
        prompt={<>In Figure 2, the slice sits at x = 1.2 with correlation 0.7. If you set ρ = 0, where will the green curve’s centre go?</>}
        answer={1}
        options={['It stays at 0.84', 'It moves to 0', 'It moves to 1.2']}
        reveal="With no correlation, x carries no information about y, so the conditional mean falls back to the overall mean, 0."
      />
      <GaussFigure no="2" />
      <p>
        Read the figure through the formula: <M>{'\\E[Y\\mid X=x_0] = \\rho\\,x_0'}</M> says “given <M>x_0</M>, expect <M>{'\\rho'}</M> times it”; the spread <M>{'\\sqrt{1-\\rho^2}'}</M>{' '}
        shrinks as <M>{'|\\rho|'}</M> grows, because <M>X</M> pins <M>Y</M> down more. The green points are the samples that fall in the slice; their average tracks the green dot.
      </p>

      <Section id="cond-indep" no="§5" title="Conditional independence">
        <p>
          Two variables can be linked only through a third. Ice cream and sunburn both rise in summer. Over the whole year, eating ice cream makes sunburn more likely. But fix the season and
          the link disappears: they are <b>conditionally independent given the season</b> <M>S</M>,
        </p>
        <MB>{'p(a, b \\mid s) = p(a\\mid s)\\,p(b\\mid s)'}</MB>
        <p>Read: “once you know the season, the joint of ice cream and sunburn factors into two separate pieces.” Switch between the three views below.</p>
        <SeasonFigure no="3" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Classifiers learn a conditional.</strong> A spam filter models <M>{'p(\\text{spam}\\mid \\text{email})'}</M>, one renormalized slice per input. Generative models learn the
            joint <M>{'p(\\text{email}, \\text{label})'}</M> or <M>{'p(\\text{image})'}</M> itself.
          </p>
          <p>
            <strong>Naive Bayes is a conditional independence assumption.</strong> It treats the words of an email as independent <em>given</em> the class, so a huge joint factors into a
            product of small tables.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Marginalizing is summing out.</strong> Latent-variable models define <M>{'p(x) = \\sum_z p(x, z)'}</M>: the sum rule over a hidden variable. A mixture adds it up exactly. In a VAE the sum is an integral that cannot be computed, so training uses a lower bound on it.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Swapping the condition.</strong> <M>{'P(\\text{umbrella}\\mid\\text{rain}) = 0.80'}</M> but <M>{'P(\\text{rain}\\mid\\text{umbrella}) \\approx 0.57'}</M>. Same cell, divided by
              a different total.
            </>,
            <>
              <strong>Forgetting to renormalize.</strong> The raw rain row (0.05, 0.20) is not a distribution; it sums to 0.25. Only after dividing by 0.25 is it <M>{'p(\\cdot\\mid\\text{rain})'}</M>.
            </>,
            <>
              <strong>Checking independence on one cell.</strong> Independence needs <M>{'p(x,y) = p(x)p(y)'}</M> in every cell. One matching cell proves nothing.
            </>,
            <>
              <strong>Treating independence and conditional independence as the same.</strong> Ice cream and sunburn are dependent overall yet independent given the season. The reverse also
              happens: two independent causes can become dependent once you condition on a shared effect.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="sun-no"
          prompt={<>From the default weather table, what is <M>{'P(\\text{sun}\\mid\\text{no umbrella})'}</M>? Give three decimals.</>}
          answer={40 / 65}
          tol={0.003}
          hint="Condition on the No umbrella column: its total is 40 + 20 + 5 = 65 days. How many of those were sunny?"
          solution={<M>{'40 / 65 \\approx 0.615'}</M>}
        />
        <NumQ
          id="indep-cell"
          prompt={<>X and Y are independent with <M>{'P(X=1) = 0.3'}</M> and <M>{'P(Y=1) = 0.6'}</M>. What is <M>{'P(X=1, Y=1)'}</M>?</>}
          answer={0.18}
          tol={0.001}
          hint="Independence means each cell is the product of its two margins."
          solution={<M>{'0.3 \\times 0.6 = 0.18'}</M>}
        />
        <MCQ
          id="rho0"
          prompt={<>A standard bivariate Gaussian has <M>{'\\rho = 0'}</M>. You learn that <M>{'X = 2'}</M>. What is your best guess for <M>Y</M>?</>}
          choices={[
            { t: '2', why: 'That would need ρ = 1. With ρ = 0 the slice mean is ρ · 2 = 0.' },
            { t: '0', ok: true, why: 'With no correlation, X carries no information about Y, so the conditional is just the marginal, centred at 0.' },
            { t: '1', why: 'Halfway would be ρ = 0.5. The slice mean is ρx, which is 0 here.' },
          ]}
        />
        <MCQ
          id="ci"
          prompt={<>Ice cream (A) and sunburn (B) are conditionally independent given the season (S). Which statement must be true?</>}
          choices={[
            { t: 'A and B are independent overall', why: 'Figure 3 shows the opposite: pooling seasons makes A a clue about S, and so about B.' },
            { t: 'p(a, b | s) = p(a | s) p(b | s) for each season', ok: true, why: 'That is the definition: within each season the joint factors.' },
            { t: 'Eating ice cream causes sunburn', why: 'The dependence runs through the common cause, the season. Neither causes the other.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Tables and slices describe whole distributions. The expectation lesson compresses a distribution into a few numbers: its expectation, its spread, and how two variables move together (covariance).
      </Callout>
    </>
  )
}
