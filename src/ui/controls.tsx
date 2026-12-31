import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { slot } from './mathslot'
import { useRollingText } from './motion'

function Roll({ text }: { text: string }) {
  return <>{useRollingText(text)}</>
}

/* ---------- Icons: drawn on a 16px grid, 1.5px strokes ---------- */
const P: Record<string, ReactNode> = {
  play: <path d="M5 3.5v9l7-4.5z" fill="currentColor" stroke="none" />,
  pause: <path d="M5.5 3.5v9M10.5 3.5v9" strokeWidth="2" />,
  step: (
    <>
      <path d="M3.5 3.5v9l6-4.5z" fill="currentColor" stroke="none" />
      <path d="M12 3.5v9" strokeWidth="1.8" />
    </>
  ),
  reset: (
    <>
      <path d="M3.2 8a4.8 4.8 0 1 0 1.5-3.5" />
      <path d="M3 2.5v3h3" />
    </>
  ),
  search: (
    <>
      <circle cx="7" cy="7" r="4.3" />
      <path d="M10.2 10.2L13.5 13.5" />
    </>
  ),
  sun: (
    <>
      <circle cx="8" cy="8" r="2.8" />
      <path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1" />
    </>
  ),
  moon: <path d="M13 9.6A5.5 5.5 0 0 1 6.4 3a5.5 5.5 0 1 0 6.6 6.6z" />,
  bookmark: <path d="M4.5 2.5h7v11l-3.5-2.6-3.5 2.6z" />,
  bookmarkFill: <path d="M4.5 2.5h7v11l-3.5-2.6-3.5 2.6z" fill="currentColor" />,
  check: <path d="M3.5 8.5l3 3 6-7" />,
  cross: <path d="M4 4l8 8M12 4l-8 8" />,
  tune: <path d="M2.5 4.5h6M12 4.5h1.5M2.5 11.5h1.5M7.5 11.5h6M10.2 2.8v3.4M5.8 9.8v3.4" />,
  chev: <path d="M6 3.5l4.5 4.5L6 12.5" />,
  arrow: <path d="M2.5 8h11M9 3.5L13.5 8 9 12.5" />,
  back: <path d="M13.5 8h-11M7 3.5L2.5 8 7 12.5" />,
  shuffle: <path d="M2 4.5h2.5c3.5 0 3.5 7 7 7H14M2 11.5h2.5c1.4 0 2.2-1.1 2.8-2.4M9.2 6.9c.6-1.3 1.4-2.4 2.8-2.4H14M12 2.5l2 2-2 2M12 9.5l2 2-2 2" />,
  plus: <path d="M8 3v10M3 8h10" />,
  trash: <path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.7 9h5.6l.7-9" />,
  expand: <path d="M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9" />,
  sound: <path d="M3 6.5h2.2L8.5 4v8L5.2 9.5H3z M10.8 6a3 3 0 0 1 0 4 M12.4 4.4a5.2 5.2 0 0 1 0 7.2" />,
  mute: <path d="M3 6.5h2.2L8.5 4v8L5.2 9.5H3z M11 6.5l3 3 M14 6.5l-3 3" />,
  flame: <path d="M8 1.8c.4 2.2 3.2 3.4 3.2 6.6a3.2 3.2 0 0 1-6.4 0c0-1.3.6-2.2 1.3-2.9.2 1 .7 1.5 1.2 1.6C7 5.4 7.2 3.4 8 1.8z" />,
  target: (
    <>
      <circle cx="8" cy="8" r="5" />
      <circle cx="8" cy="8" r="1.5" fill="currentColor" />
    </>
  ),
}
export function Icon({ name, size = 16 }: { name: keyof typeof P | string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {P[name]}
    </svg>
  )
}

/* ---------- Slider with a synced numeric field ---------- */
type SliderProps = {
  /** One plain sentence under the slider saying what it controls. */
  hint?: ReactNode
  label: ReactNode
  tex?: boolean
  value: number
  min: number
  max: number
  step?: number
  digits?: number
  color?: string
  onChange: (v: number) => void
  log?: boolean // logarithmic scale for learning rates and similar
}
export function Slider({ label, tex = true, value, min, max, step = 0.01, digits = 2, color, onChange, log, hint }: SliderProps) {
  const toPos = (v: number) => (log ? (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) : (v - min) / (max - min))
  const fromPos = (p: number) => (log ? Math.exp(Math.log(min) + p * (Math.log(max) - Math.log(min))) : min + p * (max - min))
  const pos = Math.max(0, Math.min(1, toPos(value)))
  const [draft, setDraft] = useState<string | null>(null)
  const commit = () => {
    if (draft === null) return
    const v = parseFloat(draft.replace('−', '-'))
    if (isFinite(v)) onChange(Math.max(min, Math.min(max, v)))
    setDraft(null)
  }
  const id = useRef('s' + Math.random().toString(36).slice(2, 8)).current
  return (
    <div className="ctl">
      <div className="ctl-head">
        <label htmlFor={id}>{typeof label === 'string' && tex && slot.M ? <slot.M>{label}</slot.M> : label}</label>
        <input
          className="numin"
          aria-label={typeof label === 'string' ? `${label} value` : 'value'}
          value={draft ?? value.toFixed(digits)}
          style={value.toFixed(digits).length > 6 ? { width: `${value.toFixed(digits).length + 2}ch` } : undefined}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => e.key === 'Enter' && commit()}
          inputMode="decimal"
        />
      </div>
      <input
        id={id}
        type="range"
        min={0}
        max={1000}
        step={log ? 1 : Math.max(1, Math.round((step / (max - min)) * 1000))}
        value={Math.round(pos * 1000)}
        style={{ ['--fill' as string]: `${pos * 100}%`, ['--c' as string]: color ?? 'var(--ink)' }}
        onChange={(e) => {
          let v = fromPos(+e.target.value / 1000)
          if (!log) v = Math.round(v / step) * step
          onChange(+v.toFixed(6))
        }}
      />
      {hint && <div className="ctl-hint">{hint}</div>}
    </div>
  )
}

/* ---------- Segmented control ---------- */
// One observer for every control on the page. It reads all sizes first and only then changes anything, so opening a lesson lays the page out once, not once per control.
const sized = new Map<Element, () => () => void>()
const watcher = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver((es) => {
  const changes = es.map((e) => sized.get(e.target)?.())
  flushSync(() => changes.forEach((c) => c?.()))
})
export function Seg<T extends string | number>({ value, options, onChange, label, bare }: { value: T; options: { v: T; l: ReactNode }[]; onChange: (v: T) => void; label?: string; bare?: boolean }) {
  // A pill slides under the selected option. Measured from the DOM so labels of any width work.
  const ref = useRef<HTMLDivElement>(null)
  const [pill, setPill] = useState<{ x: number; y: number; w: number; h: number } | null>(null)
  const more = () => {
    const el = ref.current
    if (!el) return () => {}
    // Fade the right edge while options are hidden past it, so nobody misses them.
    const cut = el.scrollLeft + el.clientWidth < el.scrollWidth - 2
    return () => void el.toggleAttribute('data-more', cut)
  }
  const measure = () => {
    const el = ref.current
    const b = el?.querySelector<HTMLElement>('button[aria-pressed="true"]')
    if (!el || !b) return () => setPill(null)
    const p = { x: b.offsetLeft, y: b.offsetTop, w: b.offsetWidth, h: b.offsetHeight }
    const [from, room] = [el.scrollLeft, el.clientWidth]
    const edge = more()
    return () => {
      setPill((q) => (q && q.x === p.x && q.y === p.y && q.w === p.w && q.h === p.h ? q : p))
      // Keep the chosen option on screen when the row scrolls sideways. Scrolling updates the edge itself.
      if (p.x < from) el.scrollLeft = p.x - 8
      else if (p.x + p.w > from + room) el.scrollLeft = p.x + p.w - room + 8
      edge()
    }
  }
  useLayoutEffect(() => {
    const el = ref.current!
    const onScroll = () => more()()
    sized.set(el, measure)
    watcher?.observe(el)
    el.addEventListener('scroll', onScroll, { passive: true })
    return () => (sized.delete(el), watcher?.unobserve(el), el.removeEventListener('scroll', onScroll))
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  // The first measurement comes from the observer, before anything is painted.
  const shown = useRef(false)
  useLayoutEffect(() => {
    if (shown.current) measure()()
    shown.current = true
  }, [value, options.length]) // eslint-disable-line react-hooks/exhaustive-deps
  const seg = (
    <div className="seg" role="group" aria-label={label} ref={ref}>
      {pill && <span className="seg-pill" aria-hidden="true" style={{ transform: `translate(${pill.x}px, ${pill.y}px)`, width: pill.w, height: pill.h }} />}
      {options.map((o) => (
        <button key={String(o.v)} type="button" aria-pressed={o.v === value} onClick={() => onChange(o.v)}>
          {o.l}
        </button>
      ))}
    </div>
  )
  // The label is shown, not just announced: a row of options must say what it chooses.
  if (!label || bare) return seg
  return (
    <div className="seg-wrap">
      <span className="seg-label" aria-hidden="true">
        {label}
      </span>
      {seg}
    </div>
  )
}

export function Toggle({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {children}
    </label>
  )
}

/* ---------- Playback ---------- */

/** Calls `tick` `rate` times per second while `playing`, using requestAnimationFrame. */
export function useLoop(tick: () => void, playing: boolean, rate: number) {
  const ref = useRef(tick)
  ref.current = tick
  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last = performance.now()
    let acc = 0
    const loop = (t: number) => {
      acc += ((t - last) / 1000) * rate
      last = t
      let n = Math.min(Math.floor(acc), 50)
      acc -= Math.floor(acc)
      while (n-- > 0) ref.current()
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, rate])
}

type PlayBarProps = {
  playing: boolean
  onPlay: (v: boolean) => void
  onStep?: () => void
  onReset: () => void
  speed?: number
  onSpeed?: (v: number) => void
  counter?: ReactNode
  stepLabel?: string
  disabled?: boolean
}
export function PlayBar({ playing, onPlay, onStep, onReset, speed, onSpeed, counter, stepLabel = 'Step', disabled }: PlayBarProps) {
  return (
    <div className="playbar">
      <button className="btn primary" onClick={() => onPlay(!playing)} disabled={disabled} aria-label={playing ? 'Pause' : 'Play'}>
        <Icon name={playing ? 'pause' : 'play'} size={14} />
        {playing ? 'Pause' : 'Play'}
      </button>
      {onStep && (
        <button className="btn" onClick={onStep} disabled={playing || disabled}>
          <Icon name="step" size={14} />
          {stepLabel}
        </button>
      )}
      <button className="btn ghost" onClick={onReset} aria-label="Reset">
        <Icon name="reset" size={14} />
        Reset
      </button>
      {onSpeed && speed !== undefined && (
        <label className="speed">
          Speed
          <input type="range" min={1} max={60} value={speed} style={{ ['--fill' as string]: `${((speed - 1) / 59) * 100}%` }} onChange={(e) => onSpeed(+e.target.value)} aria-label="Playback speed, in steps a second" />
          <output>{speed} a second</output>
        </label>
      )}
      {counter !== undefined && <span className="counter">{counter}</span>}
    </div>
  )
}

/** Key/value table for live numbers. */
export function Readout({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <table className="readout">
      <tbody>
        {rows.map(([k, v], i) => (
          <tr key={i}>
            <td>{k}</td>
            <td>{typeof v === 'string' ? <Roll text={v} /> : v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
