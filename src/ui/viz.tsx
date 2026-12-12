// Reusable visual building blocks for lessons. All are responsive SVG/CSS and theme-aware.
import { useRef, type ReactNode } from 'react'
import { Arrow, Plot } from './Plot'
import { fmt } from './Tex'

/* ---------- Matrix with heat-coloured cells ---------- */
type MatrixProps = {
  A: number[][]
  color?: string // CSS colour for positive values, e.g. 'var(--ca)'
  rows?: string[]
  cols?: string[]
  digits?: number
  cell?: number // cell width in px
  highlight?: (i: number, j: number) => boolean
  onCell?: (i: number, j: number) => void
  label?: ReactNode
}
/** Numbers shaded by magnitude: positive in `color`, negative in grey. Use for weights, activations, kernels, Q/K/V. */
export function MatrixView({ A, color = 'var(--ca)', rows, cols, digits = 2, cell = 44, highlight, onCell, label }: MatrixProps) {
  const mx = Math.max(1e-9, ...A.flat().filter(Number.isFinite).map(Math.abs))
  return (
    <div style={{ display: 'inline-block', verticalAlign: 'top' }}>
      {label && <div style={{ marginBottom: 6, fontSize: 13 }}>{label}</div>}
      <div className="matrix-grid" style={{ gridTemplateColumns: `${rows ? 'auto ' : ''}repeat(${A[0]?.length ?? 0}, ${cell}px)` }}>
        {cols && (
          <>
            {rows && <span />}
            {cols.map((c, j) => (
              <span key={j} style={{ height: 18, color: 'var(--ink-3)', fontFamily: 'var(--sans)' }}>
                {c}
              </span>
            ))}
          </>
        )}
        {A.map((r, i) => (
          <div key={i} style={{ display: 'contents' }}>
            {rows && <span style={{ color: 'var(--ink-3)', fontFamily: 'var(--sans)', paddingRight: 6, justifyItems: 'end' }}>{rows[i]}</span>}
            {r.map((v, j) => {
              const t = Number.isFinite(v) ? Math.min(1, Math.abs(v) / mx) : 0
              return (
                <span
                  key={j}
                  onMouseEnter={onCell && (() => onCell(i, j))}
                  onClick={onCell && (() => onCell(i, j))}
                  style={{
                    background: Number.isFinite(v) ? `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : color} ${Math.round(6 + t * 52)}%, var(--sheet))` : 'var(--paper-2)',
                    boxShadow: highlight?.(i, j) ? 'inset 0 0 0 2px var(--ink)' : undefined,
                    cursor: onCell ? 'pointer' : undefined,
                  }}
                >
                  {Number.isFinite(v) ? fmt(v, digits) : v > 0 ? '∞' : v < 0 ? '−∞' : '–'}
                </span>
              )
            })}
          </div>
        ))}
      </div>
    </div>
  )
}

/* ---------- Bar chart (optionally draggable) ---------- */
type BarProps = {
  values: number[]
  labels?: string[]
  colors?: string[] | string
  max?: number // y-axis maximum; defaults to the largest value
  height?: number
  digits?: number
  onChange?: (i: number, v: number) => void // enables dragging a bar's top (and arrow keys)
  ariaLabel: string
  marks?: { y: number; label: string; color?: string }[] // horizontal reference lines
}
/** Bars for distributions, histograms, losses per class. With `onChange`, bars are directly draggable. */
export function BarChart({ values, labels, colors = 'var(--cb)', max, height = 200, digits = 2, onChange, ariaLabel, marks }: BarProps) {
  const svg = useRef<SVGSVGElement>(null)
  const W = 560
  const H = height
  const pad = { l: 36, r: 8, t: 16, b: labels ? 26 : 10 }
  const ymax = max ?? Math.max(1e-9, ...values, ...(marks ?? []).map((m) => m.y))
  const n = values.length
  const bw = (W - pad.l - pad.r) / n
  const y = (v: number) => pad.t + (1 - v / ymax) * (H - pad.t - pad.b)
  const col = (i: number) => (Array.isArray(colors) ? colors[i % colors.length] : colors)
  const drag = (e: React.PointerEvent, i: number) => {
    if (!onChange || !svg.current) return
    const r = svg.current.getBoundingClientRect()
    const py = ((e.clientY - r.top) / r.height) * H
    onChange(i, Math.max(0, Math.min(ymax, ((H - pad.b - py) / (H - pad.t - pad.b)) * ymax)))
  }
  return (
    <svg ref={svg} viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={ariaLabel} style={{ display: 'block', touchAction: 'none', userSelect: 'none' }}>
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t * ymax)} y2={y(t * ymax)} stroke="var(--grid)" />
          <text x={pad.l - 6} y={y(t * ymax) + 3.5} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
            {+(t * ymax).toPrecision(2)}
          </text>
        </g>
      ))}
      {values.map((v, i) => (
        <g
          key={i}
          tabIndex={onChange ? 0 : undefined}
          role={onChange ? 'slider' : undefined}
          aria-label={labels?.[i] ?? `bar ${i + 1}`}
          aria-valuenow={v}
          style={{ cursor: onChange ? 'ns-resize' : undefined, outline: 'none' }}
          onPointerDown={(e) => {
            if (!onChange) return
            ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
            drag(e, i)
          }}
          onPointerMove={(e) => e.buttons && drag(e, i)}
          onKeyDown={(e) => {
            if (!onChange) return
            const d = e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0
            if (d) (e.preventDefault(), onChange(i, Math.max(0, Math.min(ymax, v + (d * ymax) / 50))))
          }}
        >
          <rect x={pad.l + i * bw} y={pad.t} width={bw} height={H - pad.t - pad.b} fill="transparent" />
          <rect x={pad.l + i * bw + bw * 0.14} y={y(Math.max(0, v))} width={bw * 0.72} height={Math.max(0, H - pad.b - y(Math.max(0, v)))} rx={2.5} fill={col(i)} />
          {n <= 16 && (
            <text x={pad.l + (i + 0.5) * bw} y={y(Math.max(0, v)) - 4} textAnchor="middle" style={{ font: '500 10.5px var(--mono)', fill: 'var(--ink)' }}>
              {fmt(v, digits)}
            </text>
          )}
          {labels && (
            <text x={pad.l + (i + 0.5) * bw} y={H - 8} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
              {labels[i]}
            </text>
          )}
        </g>
      ))}
      {marks?.map((m, k) => (
        <g key={k}>
          <line x1={pad.l} x2={W - pad.r} y1={y(m.y)} y2={y(m.y)} stroke={m.color ?? 'var(--ink)'} strokeDasharray="4 4" />
          <text x={W - pad.r} y={y(m.y) - 4} textAnchor="end" style={{ font: '10.5px var(--sans)', fill: m.color ?? 'var(--ink-2)' }}>
            {m.label}
          </text>
        </g>
      ))}
    </svg>
  )
}

/* ---------- A 2×2 matrix acting on the plane ---------- */
type GridProps = { A: number[][]; extent?: number; vectors?: { v: number[]; color: string; label?: string }[]; showUnitSquare?: boolean; showCircle?: boolean; label: string; maxH?: number }
/**
 * Draws the image of the integer grid under x ↦ A x, the images of e₁ and e₂ (the columns of A),
 * and optionally the unit square (area = |det A|) and unit circle (becomes an ellipse with SVD axes).
 */
export function GridTransform({ A, extent = 4, vectors = [], showUnitSquare = true, showCircle = false, label, maxH = 460 }: GridProps) {
  const T = (p: number[]) => [A[0][0] * p[0] + A[0][1] * p[1], A[1][0] * p[0] + A[1][1] * p[1]]
  const lines: number[][][] = []
  for (let k = -8; k <= 8; k++) {
    lines.push([T([k, -8]), T([k, 8])])
    lines.push([T([-8, k]), T([8, k])])
  }
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
  return (
    <Plot dom={[-extent, extent, -extent, extent]} equal maxH={maxH} label={label} xlabel="x₁" ylabel="x₂">
      {(s) => (
        <>
          {lines.map(([a, b], i) => (
            <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--cb)" strokeOpacity={0.22} />
          ))}
          {showUnitSquare && (
            <path
              d={[[0, 0], [1, 0], [1, 1], [0, 1]].map((p, i) => `${i ? 'L' : 'M'}${s.x(T(p)[0])} ${s.y(T(p)[1])}`).join('') + 'Z'}
              fill={det < 0 ? 'var(--ce)' : 'var(--cc)'}
              fillOpacity={0.18}
              stroke={det < 0 ? 'var(--ce)' : 'var(--cc)'}
            />
          )}
          {showCircle && (
            <path
              d={Array.from({ length: 73 }, (_, i) => {
                const q = T([Math.cos((i * Math.PI) / 36), Math.sin((i * Math.PI) / 36)])
                return `${i ? 'L' : 'M'}${s.x(q[0])} ${s.y(q[1])}`
              }).join('')}
              fill="none"
              stroke="var(--cd)"
              strokeWidth={1.6}
            />
          )}
          <Arrow s={s} from={[0, 0]} to={T([1, 0])} color="var(--ca)" />
          <Arrow s={s} from={[0, 0]} to={T([0, 1])} color="var(--cb)" />
          {vectors.map((v, i) => (
            <g key={i}>
              <Arrow s={s} from={[0, 0]} to={v.v} color={v.color} width={2} />
              {v.label && (
                <text x={s.x(v.v[0]) + 8} y={s.y(v.v[1]) - 8} style={{ font: 'italic 600 14px var(--serif)', fill: v.color }}>
                  {v.label}
                </text>
              )}
            </g>
          ))}
        </>
      )}
    </Plot>
  )
}
