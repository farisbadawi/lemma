// Shared drawing for the reinforcement-learning lessons: a gridworld board and a small line chart.
import { useId, useRef, type ReactNode } from 'react'
import { isTerminal, type World } from '../math/rl'
import { REDUCED, useGlide } from './motion'
import { Plot, pathOf, type Scale } from './Plot'
import { fmt, fmtPlain } from './Tex'

const C = 100 // cell size in viewBox units

/** Value colour: green for positive, grey for negative, paper for zero. */
export function valueFill(v: number, vmax = 1) {
  const t = Math.min(1, Math.abs(v) / (vmax || 1))
  return `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : 'var(--cd)'} ${Math.round(3 + Math.sqrt(t) * 55)}%, var(--sheet))`
}

type GridProps = {
  W: World
  V?: number[]
  vmax?: number
  numbers?: boolean
  arrows?: (number[] | null)[] // actions to draw per cell (several when tied)
  Q?: number[][] // four triangles per cell
  path?: number[]
  agent?: number | null
  focus?: number | null
  links?: { s2: number; p: number }[] // probability-weighted outcomes from `focus`
  marks?: Record<number, string> // cell outline colours
  qMark?: { s: number; a: number; color: string }[]
  onCell?: (s: number) => void
  onHover?: (s: number | null) => void
  label: string
  maxW?: number
  extra?: (cx: (s: number) => number, cy: (s: number) => number) => ReactNode // overlay drawn above the board
}

/** Shortest-turn cumulative angles so arrows rotate the short way round. */
function useAngles(n: number, targets: (number | null)[]) {
  const r = useRef<number[]>([])
  if (r.current.length !== n) r.current = targets.map((a) => (a ?? 0) * 90)
  return targets.map((a, i) => {
    if (a === null) return r.current[i]
    const c = r.current[i]
    const d = ((((a * 90 - c) % 360) + 540) % 360) - 180
    r.current[i] = c + d
    return r.current[i]
  })
}

function ArrowGlyph({ x, y, deg, scale = 1, opacity = 1 }: { x: number; y: number; deg: number; scale?: number; opacity?: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${scale})`} opacity={opacity} pointerEvents="none">
      <g style={{ transform: `rotate(${deg}deg)`, transformOrigin: '0px 0px', transition: REDUCED ? undefined : 'transform 260ms var(--ease)' }}>
        <line x1={0} y1={15} x2={0} y2={-9} stroke="var(--ca)" strokeWidth={2.4} strokeLinecap="round" />
        <path d="M0 -18 L-7.5 -7 L7.5 -7 Z" fill="var(--ca)" />
      </g>
    </g>
  )
}

const TRI = (x: number, y: number) => [
  `M${x} ${y}L${x + C} ${y}L${x + C / 2} ${y + C / 2}Z`,
  `M${x + C} ${y}L${x + C} ${y + C}L${x + C / 2} ${y + C / 2}Z`,
  `M${x} ${y + C}L${x + C} ${y + C}L${x + C / 2} ${y + C / 2}Z`,
  `M${x} ${y}L${x} ${y + C}L${x + C / 2} ${y + C / 2}Z`,
]
const TRI_TXT = [
  [0, -30],
  [30, 4],
  [0, 38],
  [-30, 4],
]

/** The gridworld board. Values glide between updates; arrows turn the short way. */
export function GridView({ W, V, vmax = 1, numbers = true, arrows, Q, path, agent, focus, links, marks, qMark, onCell, onHover, label, maxW = 640, extra }: GridProps) {
  const n = W.cells.length
  const pid = 'h' + useId().replace(/:/g, '')
  const zero = W.cells.map(() => 0)
  const Vs = useGlide(V && V.length === n ? V : zero, 1e-4, 420)
  const Qflat = useGlide(Q && Q.length === n ? Q.flat() : zero.flatMap(() => [0, 0, 0, 0]), 1e-4, 300)
  const angles = useAngles(
    n,
    W.cells.map((_, s) => arrows?.[s]?.[0] ?? null),
  )
  const prevAgent = useRef<number | null>(null)
  const cx = (s: number) => (s % W.w) * C + C / 2
  const cy = (s: number) => Math.floor(s / W.w) * C + C / 2
  const jumpAgent = agent != null && prevAgent.current != null && Math.abs(cx(agent) - cx(prevAgent.current)) + Math.abs(cy(agent) - cy(prevAgent.current)) > C * 1.01
  prevAgent.current = agent ?? null
  const merged = new Map<number, number>()
  links?.forEach((l) => merged.set(l.s2, (merged.get(l.s2) ?? 0) + l.p))
  return (
    <svg viewBox={`-2 -2 ${W.w * C + 4} ${W.h * C + 4}`} width="100%" style={{ display: 'block', maxWidth: maxW, margin: '0 auto', touchAction: 'manipulation', userSelect: 'none' }} role="img" aria-label={label}>
      <defs>
        <pattern id={pid} width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="10" stroke="var(--ink-4)" strokeWidth="1.2" />
        </pattern>
      </defs>
      {W.cells.map((c, s) => {
        const x = (s % W.w) * C
        const y = Math.floor(s / W.w) * C
        if (c === 'wall')
          return (
            <g key={s}>
              <rect x={x} y={y} width={C} height={C} fill="var(--paper-3)" />
              <rect x={x} y={y} width={C} height={C} fill={`url(#${pid})`} opacity={0.6} />
            </g>
          )
        if (c === 'goal' || c === 'pit')
          return (
            <g key={s}>
              <rect x={x} y={y} width={C} height={C} fill={c === 'goal' ? 'color-mix(in oklab, var(--cd) 82%, var(--sheet))' : 'var(--ink-2)'} />
              <text x={x + C / 2} y={y + C / 2 + 2} textAnchor="middle" dominantBaseline="middle" style={{ font: '600 22px var(--mono)', fill: 'var(--sheet)' }}>
                {(c === 'goal' ? W.goalR : W.pitR) > 0 ? '+' : ''}
                {fmtPlain(c === 'goal' ? W.goalR : W.pitR, 0)}
              </text>
              <text x={x + C / 2} y={y + C - 12} textAnchor="middle" style={{ font: '10.5px var(--sans)', fill: 'var(--sheet)', opacity: 0.85 }}>
                {c === 'goal' ? 'goal' : 'pit'}
              </text>
            </g>
          )
        if (Q && Q.length === n)
          return (
            <g key={s}>
              {TRI(x, y).map((d, a) => (
                <path key={a} d={d} fill={valueFill(Qflat[s * 4 + a], vmax)} stroke="var(--sheet)" strokeWidth={1} />
              ))}
              {numbers &&
                TRI_TXT.map(([dx, dy], a) => (
                  <text key={a} x={x + C / 2 + dx} y={y + C / 2 + dy} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-2)' }}>
                    {fmtPlain(Qflat[s * 4 + a], 2)}
                  </text>
                ))}
            </g>
          )
        return <rect key={s} x={x} y={y} width={C} height={C} fill={V ? valueFill(Vs[s], vmax) : 'var(--sheet)'} />
      })}
      {/* grid lines */}
      <g stroke="var(--rule)" strokeWidth={1} pointerEvents="none">
        {Array.from({ length: W.w + 1 }, (_, i) => (
          <line key={'v' + i} x1={i * C} x2={i * C} y1={0} y2={W.h * C} />
        ))}
        {Array.from({ length: W.h + 1 }, (_, i) => (
          <line key={'h' + i} y1={i * C} y2={i * C} x1={0} x2={W.w * C} />
        ))}
      </g>
      <text x={(W.start % W.w) * C + 7} y={Math.floor(W.start / W.w) * C + 16} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }} pointerEvents="none">
        start
      </text>
      {qMark?.map((m, i) => (
        <path key={i} d={TRI((m.s % W.w) * C, Math.floor(m.s / W.w) * C)[m.a]} fill="none" stroke={m.color} strokeWidth={3} strokeLinejoin="round" pointerEvents="none" />
      ))}
      {path && path.length > 1 && (
        <path d={path.map((s, i) => `${i ? 'L' : 'M'}${cx(s)} ${cy(s)}`).join('')} fill="none" stroke="var(--cb)" strokeWidth={3} strokeOpacity={0.55} strokeLinejoin="round" strokeLinecap="round" pointerEvents="none" />
      )}
      {/* arrows */}
      {arrows &&
        W.cells.map((c, s) => {
          const as = arrows[s]
          if (!as || !as.length || c === 'wall' || isTerminal(W, s)) return null
          const yOff = Q ? 0 : numbers && V ? -10 : 0
          return (
            <g key={'a' + s}>
              <ArrowGlyph x={cx(s)} y={cy(s) + yOff} deg={angles[s]} scale={Q ? 0.62 : 1} />
              {as.slice(1).map((a) => (
                <ArrowGlyph key={a} x={cx(s)} y={cy(s) + yOff} deg={a * 90} scale={Q ? 0.62 : 1} opacity={0.45} />
              ))}
            </g>
          )
        })}
      {/* values */}
      {V &&
        numbers &&
        !Q &&
        W.cells.map((c, s) =>
          c === 'wall' || isTerminal(W, s) ? null : (
            <text key={'t' + s} x={cx(s)} y={cy(s) + (arrows ? 36 : 6)} textAnchor="middle" style={{ font: '500 14px var(--mono)', fill: 'var(--ink)' }} pointerEvents="none">
              {fmtPlain(Vs[s], 2)}
            </text>
          ),
        )}
      {/* probability-weighted outcomes of the focused state */}
      {focus != null &&
        [...merged.entries()].map(([s2, p]) => {
          const x1 = cx(focus)
          const y1 = cy(focus)
          const w = 1.2 + 9 * p
          if (s2 === focus)
            return (
              <g key={'l' + s2} pointerEvents="none">
                <circle cx={x1 + 26} cy={y1 - 26} r={14} fill="none" stroke="var(--cb)" strokeWidth={w} strokeOpacity={0.55} />
                <text x={x1 + 26} y={y1 - 44} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: 'var(--cb)' }}>
                  {fmtPlain(p, 2)}
                </text>
              </g>
            )
          const x2 = cx(s2)
          const y2 = cy(s2)
          const L = Math.hypot(x2 - x1, y2 - y1)
          const ux = (x2 - x1) / L
          const uy = (y2 - y1) / L
          return (
            <g key={'l' + s2} pointerEvents="none">
              <line x1={x1 + ux * 22} y1={y1 + uy * 22} x2={x2 - ux * 30} y2={y2 - uy * 30} stroke="var(--cb)" strokeWidth={w} strokeOpacity={0.55} strokeLinecap="round" />
              <text x={x2 - ux * 42 + uy * 14} y={y2 - uy * 42 - ux * 14 + 4} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: 'var(--cb)' }}>
                {fmtPlain(p, 2)}
              </text>
            </g>
          )
        })}
      {marks &&
        Object.entries(marks).map(([s, col]) => (
          <rect key={'m' + s} x={(+s % W.w) * C + 3} y={Math.floor(+s / W.w) * C + 3} width={C - 6} height={C - 6} rx={4} fill="none" stroke={col} strokeWidth={2.5} strokeDasharray="6 4" pointerEvents="none" />
        ))}
      {focus != null && <rect x={(focus % W.w) * C + 1.5} y={Math.floor(focus / W.w) * C + 1.5} width={C - 3} height={C - 3} rx={3} fill="none" stroke="var(--ink)" strokeWidth={3} pointerEvents="none" />}
      {agent != null && (
        <g style={{ transform: `translate(${cx(agent)}px, ${cy(agent)}px)`, transition: REDUCED || jumpAgent ? undefined : 'transform 110ms linear' }} pointerEvents="none">
          <circle r={13} fill="var(--ink)" stroke="var(--sheet)" strokeWidth={3} />
        </g>
      )}
      {extra && <g pointerEvents="none">{extra(cx, cy)}</g>}
      {/* hit targets */}
      {(onCell || onHover) &&
        W.cells.map((c, s) => (
          <rect
            key={'hit' + s}
            x={(s % W.w) * C}
            y={Math.floor(s / W.w) * C}
            width={C}
            height={C}
            fill="transparent"
            tabIndex={0}
            role="button"
            aria-label={`Cell column ${(s % W.w) + 1}, row ${Math.floor(s / W.w) + 1}: ${c}${V ? `, value ${fmt(V[s] ?? 0)}` : ''}`}
            style={{ cursor: onCell ? 'pointer' : 'default', outline: 'none' }}
            onPointerEnter={() => onHover?.(s)}
            onPointerLeave={() => onHover?.(null)}
            onFocus={() => onHover?.(s)}
            onBlur={() => onHover?.(null)}
            onClick={() => onCell?.(s)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                onCell?.(s)
              }
            }}
          />
        ))}
    </svg>
  )
}

export type Series = { pts: number[][]; color: string; width?: number; dash?: string; dots?: boolean; opacity?: number; label?: string; labelAt?: number /* fraction along the points; default the end */ }
/** Compact line chart with optional dashed reference lines labelled on the plot. */
export function Chart({ series, dom, xlabel, ylabel, label, maxH = 150, aspect = 2.3, hlines, children }: { series: Series[]; dom: [number, number, number, number]; xlabel?: string; ylabel?: string; label: string; maxH?: number; aspect?: number; hlines?: { y: number; color: string; label?: string }[]; children?: (s: Scale) => ReactNode }) {
  return (
    <Plot dom={dom} aspect={aspect} maxH={maxH} label={label} xlabel={xlabel} ylabel={ylabel}>
      {(s) => (
        <>
          {hlines?.map((h, i) => (
            <g key={'h' + i}>
              <line x1={s.x(dom[0])} x2={s.x(dom[1])} y1={s.y(h.y)} y2={s.y(h.y)} stroke={h.color} strokeDasharray="4 4" strokeWidth={1.2} />
              {h.label && (
                <text x={s.x(dom[1]) - 4} y={s.y(h.y) - 5} textAnchor="end" style={{ fill: h.color }}>
                  {h.label}
                </text>
              )}
            </g>
          ))}
          {series.map((sr, i) => (
            <g key={i} opacity={sr.opacity ?? 1}>
              <path d={pathOf(s, sr.pts)} fill="none" stroke={sr.color} strokeWidth={sr.width ?? 1.6} strokeDasharray={sr.dash} strokeLinejoin="round" />
              {sr.dots && sr.pts.map(([x, y], k) => <circle key={k} cx={s.x(x)} cy={s.y(y)} r={2} fill={sr.color} />)}
              {sr.label &&
                sr.pts.length > 0 &&
                (() => {
                  const q = sr.pts[Math.round((sr.labelAt ?? 1) * (sr.pts.length - 1))]
                  return (
                    <text x={s.x(q[0]) - 4} y={s.y(q[1]) - 7} textAnchor="end" style={{ fill: sr.color, font: '500 11px var(--sans)' }}>
                      {sr.label}
                    </text>
                  )
                })()}
            </g>
          ))}
          {children?.(s)}
        </>
      )}
    </Plot>
  )
}
