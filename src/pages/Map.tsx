import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { TOPICS, TRACKS, byId } from '../content/curriculum'
import { useProgress } from '../lib/store'

const TRACK_COLOR: Record<string, string> = { found: '--ink-3', linalg: '--cb', calc: '--cc', prob: '--ce', opt: '--ca', info: '--ce', ml: '--cd', dl: '--ca', arch: '--cb', gen: '--ce', rl: '--cc', num: '--ink-3' }
const NW = 226
const NH = 30
const CG = 266
const RG = 12

/** Layered layout of the prerequisite graph: column = longest prerequisite chain, rows ordered by barycentre. */
function layout() {
  const depth: Record<string, number> = {}
  const d = (id: string): number => (depth[id] ??= byId[id].prereqs.length ? 1 + Math.max(...byId[id].prereqs.map(d)) : 0)
  TOPICS.forEach((t) => d(t.id))
  const cols: string[][] = []
  TOPICS.forEach((t) => (cols[depth[t.id]] ??= []).push(t.id))
  const tOrder = (id: string) => TRACKS.findIndex((x) => x.id === byId[id].track)
  const y: Record<string, number> = {}
  cols.forEach((c, ci) => {
    if (ci === 0) c.sort((a, b) => tOrder(a) - tOrder(b))
    else {
      const bary = (id: string) => byId[id].prereqs.reduce((s, p) => s + y[p], 0) / byId[id].prereqs.length
      c.sort((a, b) => bary(a) - bary(b) || tOrder(a) - tOrder(b))
    }
    c.forEach((id, r) => (y[id] = r))
  })
  const maxRows = Math.max(...cols.map((c) => c.length))
  const pos: Record<string, { x: number; y: number }> = {}
  cols.forEach((c, ci) => {
    const off = ((maxRows - c.length) * (NH + RG)) / 2
    c.forEach((id, r) => (pos[id] = { x: 24 + ci * CG, y: 24 + off + r * (NH + RG) }))
  })
  return { pos, W: 48 + (cols.length - 1) * CG + NW, H: 48 + maxRows * (NH + RG) - RG, cols: cols.length }
}

export default function MapPage() {
  const { pos, W, H, cols } = useMemo(layout, [])
  const [hot, setHot] = useState<string | null>(null)
  const done = useProgress((p) => p.done)
  const nav = useNavigate()
  const related = useMemo(() => {
    if (!hot) return null
    const s = new Set([hot])
    const up = (id: string) => byId[id].prereqs.forEach((p) => (s.add(p), up(p)))
    const down = (id: string) => TOPICS.filter((t) => t.prereqs.includes(id)).forEach((t) => (s.add(t.id), down(t.id)))
    up(hot)
    down(hot)
    return s
  }, [hot])
  return (
    <main className="page" style={{ maxWidth: 1440 }}>
      <div className="section-head" style={{ marginTop: 56, flexWrap: 'wrap' }}>
        <h2 style={{ fontSize: 40 }}>Prerequisite map</h2>
        <p>
          {TOPICS.length} topics in {cols} layers. Hover a topic to trace everything it depends on and everything it unlocks.
        </p>
      </div>
      <div className="map-wrap">
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Prerequisite graph of the curriculum">
          {TOPICS.flatMap((t) =>
            t.prereqs.map((p) => {
              const a = pos[p]
              const b = pos[t.id]
              const on = related ? related.has(p) && related.has(t.id) : false
              const x1 = a.x + NW
              const y1 = a.y + NH / 2
              const x2 = b.x
              const y2 = b.y + NH / 2
              const mx = (x1 + x2) / 2
              return (
                <path
                  key={p + t.id}
                  className={on ? 'hot' : undefined}
                  pathLength={1}
                  d={`M${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                  fill="none"
                  stroke={on ? 'var(--ca)' : 'var(--rule)'}
                  strokeWidth={on ? 1.6 : 1}
                  opacity={related && !on ? 0.35 : 1}
                  style={{ transition: 'stroke 160ms, opacity 160ms' }}
                />
              )
            }),
          )}
          {TOPICS.map((t) => {
            const p = pos[t.id]
            const dim = related && !related.has(t.id)
            return (
              <g
                key={t.id}
                className="map-node"
                transform={`translate(${p.x} ${p.y})`}
                tabIndex={0}
                role="link"
                aria-label={`${t.title}${t.ready ? '' : ' (planned)'}`}
                onMouseEnter={() => setHot(t.id)}
                onMouseLeave={() => setHot(null)}
                onFocus={() => setHot(t.id)}
                onBlur={() => setHot(null)}
                onClick={() => nav(`/learn/${t.id}`, { viewTransition: true })}
                onKeyDown={(e) => e.key === 'Enter' && nav(`/learn/${t.id}`, { viewTransition: true })}
                opacity={dim ? 0.3 : 1}
                style={{ transition: 'opacity 160ms' }}
              >
                <rect width={NW} height={NH} rx={6} fill={t.ready ? 'var(--sheet)' : 'var(--paper)'} stroke={hot === t.id ? 'var(--ink)' : t.ready ? 'var(--ink-4)' : 'var(--rule)'} strokeDasharray={t.ready ? undefined : '3 3'} />
                <rect x={0} y={0} width={3} height={NH} rx={1.5} fill={`var(${TRACK_COLOR[t.track]})`} />
                {done[t.id] && <circle cx={NW - 12} cy={NH / 2} r={4} fill="var(--cd)" />}
                <text x={12} y={NH / 2 + 4} fill={t.ready ? 'var(--ink)' : 'var(--ink-3)'} style={{ fontWeight: t.ready ? 600 : 400 }}>
                  {t.title.length > 33 ? t.title.slice(0, 32) + '…' : t.title}
                </text>
              </g>
            )
          })}
        </svg>
        <div className="map-legend">
          <span>
            <svg width="22" height="12" style={{ verticalAlign: -1, marginRight: 6 }}>
              <rect x="0.5" y="0.5" width="21" height="11" rx="3" fill="var(--sheet)" stroke="var(--ink-4)" />
            </svg>
            Full lesson
          </span>
          <span>
            <svg width="22" height="12" style={{ verticalAlign: -1, marginRight: 6 }}>
              <rect x="0.5" y="0.5" width="21" height="11" rx="3" fill="none" stroke="var(--rule)" strokeDasharray="3 3" />
            </svg>
            Planned
          </span>
          <span>
            <svg width="10" height="10" style={{ marginRight: 6 }}>
              <circle cx="5" cy="5" r="4" fill="var(--cd)" />
            </svg>
            Completed
          </span>
          <span>Left edge colour marks the track. Columns run from no prerequisites (left) to the deepest chains (right).</span>
        </div>
      </div>
    </main>
  )
}
