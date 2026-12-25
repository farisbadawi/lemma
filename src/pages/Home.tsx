import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { TOPICS, TRACKS, byId } from '../content/curriculum'
import { PATHS, hours, routeFor } from '../content/paths'
import { usePlan } from '../lib/plan'
import { progress, streakOf, useProgress } from '../lib/store'
import { initOpt, numGrad, optStep, type OptKind, type OptState } from '../math/optim'
import { contours, segPath } from '../ui/contour'
import { Icon, Slider } from '../ui/controls'
import { REDUCED } from '../ui/motion'
import type { Scale } from '../ui/Plot'
import { StatusGlyph } from '../ui/Status'
import { Thumb } from '../ui/thumbs'
import { MACHINES, MachineSketch } from './Live'

/* ---------- The hero: a topographic map of a loss, which you can drop optimizers on ---------- */
const bump = (x: number, y: number, cx: number, cy: number, r: number) => Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r)
const land = (x: number, y: number) =>
  1.75 + 0.03 * x * x + 0.1 * y * y - 1.55 * bump(x, y, 2.75, -0.55, 1.5) - 0.95 * bump(x, y, 0.35, 1.15, 0.9) - 0.75 * bump(x, y, -2.7, -1.2, 1.1) + 0.6 * bump(x, y, 1.05, -1.25, 0.7) + 0.55 * bump(x, y, 3.9, 1.35, 0.9) + 0.35 * bump(x, y, -1.2, 0.5, 0.8)
const slope = (p: number[]) => numGrad((v) => land(v[0], v[1]), p)
const LOWEST = (() => {
  let p = [2.75, -0.55]
  for (let i = 0; i < 400; i++) p = p.map((v, k) => v - 0.1 * slope(p)[k])
  return land(p[0], p[1])
})()
const RUN: { k: OptKind; name: string; c: string }[] = [
  { k: 'gd', name: 'Gradient descent', c: 'var(--ca)' },
  { k: 'momentum', name: 'Momentum', c: 'var(--cc)' },
  { k: 'adam', name: 'Adam', c: 'var(--cb)' },
]
const YR = 2.35
const STEPS = 320
type Runner = { st: OptState; path: number[][]; out: boolean }

function Hero({ children }: { children: React.ReactNode }) {
  const box = useRef<SVGSVGElement>(null)
  const [size, setSize] = useState({ w: 1280, h: 660 })
  const [rate, setRate] = useState(0.05)
  const [runs, setRuns] = useState<Runner[]>([])
  const [step, setStep] = useState(0)
  const [touched, setTouched] = useState(false)
  const from = useRef([4.35, 0.35])
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }))
    ro.observe(box.current!)
    return () => ro.disconnect()
  }, [])
  const { w, h } = size
  const narrow = w < 900
  // On wide screens the map runs behind the headline; on phones it sits below it and shows only the valleys.
  const xr = narrow ? [2.35 - (YR * w) / h, 2.35 + (YR * w) / h] : [5.1 - (2 * YR * w) / h, 5.1]
  const s = useMemo(() => {
    const x = (v: number) => ((v - xr[0]) / (xr[1] - xr[0])) * w
    const y = (v: number) => (1 - (v + YR) / (2 * YR)) * h
    return { x, y, ix: (p: number) => xr[0] + (p / w) * (xr[1] - xr[0]), iy: (p: number) => (1 - p / h) * 2 * YR - YR } as unknown as Scale
  }, [w, h]) // eslint-disable-line react-hooks/exhaustive-deps
  const lines = useMemo(() => {
    const levels = Array.from({ length: 34 }, (_, i) => 0.1 + i * 0.1)
    return contours(land, [xr[0], xr[1], -YR, YR], levels, narrow ? 90 : 170).map((c, i) => {
      const major = i % 5 === 4
      const at = major ? c.segs.filter(([a, b]) => a > (narrow ? xr[0] + 0.3 : 0.2) && a < xr[1] - 0.4 && Math.abs(b) < YR - 0.3) : []
      const mid = at[Math.floor(at.length * 0.37)]
      return { d: segPath(s, c.segs), major, label: mid ? { x: s.x(mid[0]), y: s.y(mid[1]), t: c.level.toFixed(1) } : null }
    })
  }, [s]) // eslint-disable-line react-hooks/exhaustive-deps

  const drop = useCallback((p: number[]) => {
    from.current = p
    setRuns(RUN.map(() => ({ st: initOpt(p), path: [p], out: false })))
    setStep(0)
  }, [])
  useEffect(() => drop([narrow ? 3.9 : 4.35, 0.35]), [drop, narrow])
  const live = step < STEPS && runs.length > 0
  useEffect(() => {
    if (!live) return
    const id = requestAnimationFrame(() => {
      const n = REDUCED ? STEPS - step : 2
      setRuns((rs) =>
        rs.map((r, i) => {
          let { st, out } = r
          const path = [...r.path]
          for (let k = 0; k < n && !out; k++) {
            st = optStep(st, slope(st.x), { kind: RUN[i].k, lr: rate })
            out = !st.x.every((v) => Number.isFinite(v) && Math.abs(v) < 12)
            if (!out) path.push(st.x)
          }
          return { st, path, out }
        }),
      )
      setStep((v) => v + n)
    })
    return () => cancelAnimationFrame(id)
  }, [live, step, rate])

  const loss = runs.map((r) => (r.out ? Infinity : land(r.st.x[0], r.st.x[1])))
  const verdict = () => {
    if (live) return touched ? `Step ${step} of ${STEPS}. Same start, same learning rate.` : 'Click anywhere on the map to drop them somewhere else.'
    const left = RUN.filter((_, i) => runs[i]?.out).map((r) => r.name)
    if (left.length) return `${left.join(' and ')} overshot and left the map. Lower the learning rate.`
    const deep = RUN.filter((_, i) => loss[i] - LOWEST < 0.03).map((r) => r.name)
    if (deep.length === 3) return 'All three reached the deepest valley. Try a start further left.'
    if (deep.length) return `${deep.join(' and ')} reached the deepest valley. The rest stopped short of it.`
    return 'None of them found the deepest valley from there. Where you start matters.'
  }
  return (
    <section className="hero">
      <svg
        ref={box}
        className="hero-map"
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Contour map of a loss surface with several valleys. Three optimizers run downhill from the point you choose."
        onPointerDown={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          setTouched(true)
          drop([s.ix(e.clientX - r.left), s.iy(e.clientY - r.top)])
        }}
      >
        <g className="contours">
          {lines.map((l, i) => (
            <path key={i} d={l.d} className={l.major ? 'major' : ''} />
          ))}
          {lines.map((l, i) => l.label && <text key={i} x={l.label.x} y={l.label.y} textAnchor="middle" dominantBaseline="central">{l.label.t}</text>)}
        </g>
        {!narrow && (
          <>
            <linearGradient id="hero-fade">
              <stop offset="0.3" stopColor="var(--paper)" stopOpacity={0.86} />
              <stop offset="0.56" stopColor="var(--paper)" stopOpacity={0} />
            </linearGradient>
            <rect width={w} height={h} fill="url(#hero-fade)" />
          </>
        )}
        {runs.map((r, i) => {
          const end = r.path[r.path.length - 1]
          return (
            <g key={RUN[i].k} style={{ color: RUN[i].c }}>
              <polyline className="trail" points={r.path.map((p) => `${s.x(p[0]).toFixed(1)},${s.y(p[1]).toFixed(1)}`).join(' ')} />
              {!r.out && <circle cx={s.x(end[0])} cy={s.y(end[1])} r={7} className="ball" />}
            </g>
          )
        })}
        {runs[0] && <path className="flag" d={`M${s.x(from.current[0]) - 6} ${s.y(from.current[1])}h12M${s.x(from.current[0])} ${s.y(from.current[1]) - 6}v12`} />}
      </svg>
      <div className="hero-text">{children}</div>
      <div className="hero-bar">
        <ul>
          {RUN.map((r, i) => (
            <li key={r.k}>
              <i style={{ background: r.c }} />
              {r.name}
              <b>{Number.isFinite(loss[i]) ? `loss ${loss[i].toFixed(2)}` : 'left the map'}</b>
            </li>
          ))}
        </ul>
        <Slider label="learning rate" tex={false} log min={0.005} max={1.5} digits={3} value={rate} onChange={(v) => (setRate(v), setTouched(true), drop(from.current))} />
        <p role="status">{verdict()}</p>
      </div>
    </section>
  )
}

export default function Home() {
  const { p, route, title, next, due, finished } = usePlan()
  const nav = useNavigate()
  const last = p.last && byId[p.last]?.ready && !finished(p.last) ? p.last : undefined
  const go = last ?? next
  const doneHere = route.filter((id) => p.done[id]).length
  const fresh = !p.set && Object.keys(p.done).length === 0 && !p.last
  const bookmarks = useProgress((x) => x.bookmarks).filter((b) => byId[b])
  return (
    <main className="home">
      <Hero>
        <h1>Learn the maths behind AI by moving it.</h1>
        <p>{TOPICS.length} lessons, from adding a list of numbers to diffusion models. Every figure is a working model you can push around, and every number in it is computed as you watch.</p>
        <div className="hero-go">
          <Link viewTransition className="btn primary lg" to={fresh ? '/start' : go ? `/learn/${go}` : '/study'}>
            {fresh ? 'Choose your path' : go ? `${last ? 'Continue' : 'Next'}: ${byId[go].title}` : 'Review what you know'}
            <span className="ico">
              <Icon name="arrow" size={14} />
            </span>
          </Link>
          {fresh && (
            <Link viewTransition className="btn lg" to="/live">
              Play first
            </Link>
          )}
        </div>
      </Hero>

      <div className="home-body">
        {!fresh && (
          <section className="now" aria-label="Where you are">
            <div>
              <span>Your path</span>
              <b>{title}</b>
              <Link viewTransition to="/start">Change</Link>
            </div>
            <div>
              <span>Completed</span>
              <b>{doneHere} of {route.length} lessons</b>
              <div className="meter"><i style={{ width: `${(100 * doneHere) / route.length}%` }} /></div>
            </div>
            <div>
              <span>Ready to review</span>
              <b>{due.length || 'Nothing yet'}</b>
              <Link viewTransition to="/study">Practise</Link>
            </div>
            <div>
              <span>Streak</span>
              <b>{streakOf(p.days)} {streakOf(p.days) === 1 ? 'day' : 'days'}</b>
            </div>
          </section>
        )}

        <section>
          <header className="home-head">
            <h2>Where do you want to end up?</h2>
            <p>Pick a destination. Lemma works out every lesson you need on the way, in order, and leaves out the rest.</p>
          </header>
          <ul className="paths">
            {PATHS.map((x) => {
              const r = routeFor(x.id)
              const n = r.filter((id) => p.done[id]).length
              return (
                <li key={x.id}>
                  <button aria-pressed={p.set && p.path === x.id} onClick={() => (progress.update({ path: x.id, set: true, last: undefined }), nav('/start', { viewTransition: true }))}>
                    <span className="thumb"><Thumb id={x.goals[x.goals.length - 1]} /></span>
                    <b>{x.title}</b>
                    <span className="g">{x.goal}</span>
                    <span className="n">{n ? `${n} of ${r.length} done` : `${r.length} lessons`}<small>{hours(r)}</small></span>
                    <Icon name="arrow" size={16} />
                  </button>
                </li>
              )
            })}
            <li>
              <button aria-pressed={p.set && p.path === 'custom'} onClick={() => nav('/start?own=1', { viewTransition: true })}>
                <span className="thumb plus"><Icon name="plus" size={22} /></span>
                <b>Build your own</b>
                <span className="g">Tick the topics you care about. The prerequisites are added for you.</span>
                <span className="n">Any length</span>
                <Icon name="arrow" size={16} />
              </button>
            </li>
          </ul>
        </section>

        <section>
          <header className="home-head">
            <h2>Three machines, running for real</h2>
            <p>Small networks trained for Lemma and running inside this page. Nothing you type or draw leaves your device.</p>
          </header>
          <div className="machines">
            {MACHINES.map((m) => (
              <Link viewTransition key={m.id} to={`/live/${m.id}`}>
                <MachineSketch id={m.id} />
                <b>{m.title}</b>
                <span>{m.line}</span>
              </Link>
            ))}
          </div>
        </section>

        {bookmarks.length > 0 && (
          <section className="subject">
            <header><h3>Bookmarked</h3></header>
            <Lessons ids={bookmarks} />
          </section>
        )}

        <section>
          <header className="home-head">
            <h2>The whole book</h2>
            <p>
              {TRACKS.length} subjects. Open any lesson at any time: nothing is locked. There is also a <Link viewTransition to="/glossary">glossary</Link>, and a <Link viewTransition to="/lab">lab</Link> with every figure on its own.
            </p>
          </header>
          {TRACKS.map((tr) => (
            <section className="subject" key={tr.id}>
              <header>
                <h3>{tr.title}</h3>
                <p>{tr.blurb}</p>
              </header>
              <Lessons ids={TOPICS.filter((t) => t.track === tr.id).map((t) => t.id)} />
            </section>
          ))}
        </section>
      </div>
    </main>
  )
}

const Lessons = ({ ids }: { ids: string[] }) => (
  <ul className="lessons">
    {ids.map((id) => (
      <li key={id}>
        <Link viewTransition to={`/learn/${id}`}>
          <StatusGlyph id={id} />
          {byId[id].title}
        </Link>
      </li>
    ))}
  </ul>
)
