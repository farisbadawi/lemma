import { Link } from 'react-router-dom'
import { CORE_PATH, READY, TOPICS, TRACKS, byId } from '../content/curriculum'
import { streakOf, useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { StatusGlyph } from '../ui/Status'
import { Thumb } from '../ui/thumbs'
import { useEffect, useMemo, useRef } from 'react'
import { SURFACES, optimize, type OptKind } from '../math/optim'
import { contours } from '../ui/contour'
import { REDUCED, easeOut, useCountUp } from '../ui/motion'

/** Ambient hero: three real optimizers descending the same landscape, redrawn every few seconds. */
const RUNS: { k: OptKind; lr: number; c: string; l: string }[] = [
  { k: 'gd', lr: 0.04, c: 'var(--ca)', l: 'Gradient descent' },
  { k: 'momentum', lr: 0.02, c: 'var(--cb)', l: 'Momentum' },
  { k: 'adam', lr: 0.06, c: 'var(--ce)', l: 'Adam' },
]
function Cascade() {
  const ref = useRef<HTMLDivElement>(null)
  return (
    <div
      ref={ref}
      className="cascade"
      onPointerMove={(e) => {
        if (REDUCED || !ref.current) return
        const r = ref.current.getBoundingClientRect()
        ref.current.style.setProperty('--mx', (((e.clientX - r.left) / r.width) * 2 - 1).toFixed(3))
        ref.current.style.setProperty('--my', (((e.clientY - r.top) / r.height) * 2 - 1).toFixed(3))
      }}
      onPointerLeave={() => (ref.current?.style.setProperty('--mx', '0'), ref.current?.style.setProperty('--my', '0'))}
    >
      <HeroField />
      <Link viewTransition to="/learn/backprop" className="float-card a">
        <div>
          <span className="thumb">
            <Thumb id="backprop" />
          </span>
          <b>Backpropagation</b>
          <span>Every gradient, edge by edge</span>
        </div>
      </Link>
      <Link viewTransition to="/learn/attention" className="float-card b">
        <div>
          <span className="thumb">
            <Thumb id="attention" />
          </span>
          <b>Attention</b>
          <span>Q, K, V and the weights</span>
        </div>
      </Link>
    </div>
  )
}

function HeroField() {
  const S = SURFACES.find((x) => x.id === 'twomin')!
  const W = 560
  const H = 400
  const dom = [-2.4, 2.4, -1.7, 1.7]
  const X = (x: number) => ((x - dom[0]) / (dom[1] - dom[0])) * W
  const Y = (y: number) => (1 - (y - dom[2]) / (dom[3] - dom[2])) * H
  const { iso, runs } = useMemo(() => {
    const levels = Array.from({ length: 16 }, (_, i) => -0.25 + 0.06 * 1.32 ** i)
    const iso = contours((x, y) => S.f([x, y]), dom as [number, number, number, number], levels, 90)
    const runs = RUNS.map((r) => {
      const pts = optimize(S, [1.85, 1.45], { kind: r.k, lr: r.lr }, 260).map(([x, y]) => [X(x), Y(y)])
      const cum = [0]
      for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
      return { ...r, pts, cum, d: pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('') }
    })
    return { iso, runs }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const trail = useRef<(SVGPathElement | null)[]>([])
  const head = useRef<(SVGCircleElement | null)[]>([])
  useEffect(() => {
    if (REDUCED) return
    let raf = 0
    const t0 = performance.now()
    const loop = (t: number) => {
      runs.forEach((r, i) => {
        const T = ((t - t0) / 1000 - i * 0.35 + 100) % 7.5
        const p = T < 5.2 ? easeOut(T / 5.2) : 1
        const fade = T < 6.4 ? 1 : Math.max(0, 1 - (T - 6.4) / 0.9)
        const L = r.cum[r.cum.length - 1] * p
        let j = r.cum.findIndex((c) => c >= L)
        if (j < 1) j = 1
        const f = (L - r.cum[j - 1]) / Math.max(1e-9, r.cum[j] - r.cum[j - 1])
        const hx = r.pts[j - 1][0] + (r.pts[j][0] - r.pts[j - 1][0]) * f
        const hy = r.pts[j - 1][1] + (r.pts[j][1] - r.pts[j - 1][1]) * f
        const tr = trail.current[i]
        const hd = head.current[i]
        if (tr) (tr.style.strokeDashoffset = String(1 - p), (tr.style.opacity = String(fade)))
        if (hd) (hd.setAttribute('cx', hx.toFixed(1)), hd.setAttribute('cy', hy.toFixed(1)), (hd.style.opacity = String(fade)))
      })
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [runs])
  return (
    <figure className="hero-fig" aria-label="Three optimizers descending a loss landscape">
      <div className="hero-core">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Contour map with optimizer trajectories">
        {iso.map((c, i) => (
          <path key={i} d={c.segs.map(([a, b, cc, d]) => `M${X(a).toFixed(1)} ${Y(b).toFixed(1)}L${X(cc).toFixed(1)} ${Y(d).toFixed(1)}`).join('')} fill="none" stroke="var(--ink-3)" strokeOpacity={0.12 + i * 0.012} />
        ))}
        {runs.map((r, i) => (
          <g key={r.k}>
            <path ref={(el) => { trail.current[i] = el }} d={r.d} pathLength={1} fill="none" stroke={r.c} strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" style={{ strokeDasharray: 1, strokeDashoffset: REDUCED ? 0 : 1 }} />
            <circle ref={(el) => { head.current[i] = el }} r={5} cx={r.pts[REDUCED ? r.pts.length - 1 : 0][0]} cy={r.pts[REDUCED ? r.pts.length - 1 : 0][1]} fill={r.c} stroke="var(--sheet)" strokeWidth={2} />
          </g>
        ))}
        <circle cx={X(1.85)} cy={Y(1.45)} r={4} fill="var(--ink)" />
        <text x={X(1.85) - 10} y={Y(1.45) - 10} textAnchor="end" style={{ font: '500 11px var(--sans)', fill: 'var(--ink-2)' }}>start</text>
        <text x={X(-1.03)} y={Y(-0.95)} textAnchor="middle" style={{ font: 'italic 13px var(--serif)', fill: 'var(--ink-3)' }}>deeper valley</text>
        <text x={X(0.96)} y={Y(-0.95)} textAnchor="middle" style={{ font: 'italic 13px var(--serif)', fill: 'var(--ink-3)' }}>shallower valley</text>
      </svg>
      <figcaption className="cap">
        {RUNS.map((r) => (
          <span key={r.k}>
            <i className="swatch" style={{ background: r.c }} />
            {r.l}
          </span>
        ))}
        <Link viewTransition to="/lab/gradient-descent" style={{ marginLeft: 'auto', color: 'var(--ink-2)' }}>
          Open in the Lab →
        </Link>
      </figcaption>
      </div>
    </figure>
  )
}

export default function Home() {
  const last = useProgress((p) => p.last)
  const done = useProgress((p) => p.done)
  const nDone = READY.filter((t) => done[t.id]).length
  const solved = useProgress((p) => Object.values(p.passed).reduce((s, a) => s + a.length, 0))
  const bookmarks = useProgress((p) => p.bookmarks)
  const nextCore = CORE_PATH.find((id) => !done[id]) ?? 'pca'
  const cDone = useCountUp(nDone)
  const cSolved = useCountUp(solved)
  const cStreak = useCountUp(useProgress((p) => streakOf(p.days)))
  const resume = last && byId[last]?.ready && !done[last] ? last : nextCore
  return (
    <main className="page">
      <section className="intro">
        <div className="stagger">
          <span className="pill-tag">
            <i />
            {READY.length} interactive lessons · runs in your browser
          </span>
          <h1>
            {'Learn the maths behind models by'.split(' ').map((w, i) => (
              <span key={i} className="word" style={{ animationDelay: `${80 + i * 55}ms` }}>
                {w}&nbsp;
              </span>
            ))}
            <span className="word" style={{ animationDelay: '480ms' }}>
              <em className="grad">moving</em>&nbsp;
            </span>
            <span className="word" style={{ animationDelay: '535ms' }}>
              <span className="grad">it.</span>
            </span>
          </h1>
          <p style={{ marginTop: 22 }}>
            Each lesson starts from a question, lets you manipulate the idea directly, then writes down the equation that describes what you just saw. Everything runs in your browser,
            computed live. Assumes arithmetic; rebuilds the rest.
          </p>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <Link viewTransition className="btn primary lg" to={`/learn/${resume}`}>
              {last ? 'Continue' : 'Start'}: {byId[resume].title}
              <span className="ico">
                <Icon name="arrow" size={14} />
              </span>
            </Link>
            <Link viewTransition className="btn lg" to="/map">
              View the map
            </Link>
          </div>
          <div className="stats" aria-label="Your progress">
            <div>
              <b className="num">
                {cDone}
                <span className="muted">/{READY.length}</span>
              </b>
              <span className="eyebrow">Lessons complete</span>
            </div>
            <div>
              <b className="num">{cSolved}</b>
              <span className="eyebrow">Checks solved</span>
            </div>
            <div>
              <b className="num">{cStreak}</b>
              <span className="eyebrow">Day streak</span>
            </div>
          </div>
        </div>
        <Cascade />
      </section>

      <div className="section-head">
        <h2>The core path</h2>
        <p>Six lessons that take you from a vector to a trained neural network.</p>
      </div>
      <nav className="route stagger" aria-label="Core learning path">
        {CORE_PATH.map((id, i) => (
          <Link viewTransition key={id} to={`/learn/${id}`} className="spot">
            <span className="step">
              <StatusGlyph id={id} />
              {String(i + 1).padStart(2, '0')}
            </span>
            <span className="t">{byId[id].title}</span>
            <span className="d">{byId[id].summary}</span>
            <span className="thumb">
              <Thumb id={id} />
            </span>
          </Link>
        ))}
      </nav>

      {bookmarks.length > 0 && (
        <>
          <div className="section-head">
            <h2>Bookmarked</h2>
          </div>
          <ul className="rows" style={{ maxWidth: 560 }}>
            {bookmarks.filter((b) => byId[b]).map((b) => (
              <li key={b}>
                <Link viewTransition to={`/learn/${b}`}>
                  <Icon name="bookmarkFill" size={14} />
                  <span className="ttl">{byId[b].title}</span>
                  <span className="tagline">{TRACKS.find((t) => t.id === byId[b].track)!.title}</span>
                </Link>
              </li>
            ))}
          </ul>
        </>
      )}

      <div className="section-head">
        <h2>Curriculum</h2>
        <p>
          {READY.length} full lessons, {TOPICS.length - READY.length} more mapped with prerequisites.
        </p>
        <Link viewTransition className="btn ghost right" to="/map">
          Prerequisite map <Icon name="arrow" size={14} />
        </Link>
      </div>
      <div className="tracks">
        {TRACKS.map((tr) => {
          const items = TOPICS.filter((t) => t.track === tr.id)
          return (
            <section className="track" key={tr.id} aria-labelledby={'tr-' + tr.id}>
              <div className="inner">
              <div className="track-head">
                <span className="no">{tr.no}</span>
                <h3 id={'tr-' + tr.id}>{tr.title}</h3>
                <span className="count">
                  {items.filter((t) => t.ready).length}/{items.length} ready
                </span>
              </div>
              <p className="blurb">{tr.blurb}</p>
              <div className="meter" title="Lessons completed in this track">
                <i style={{ width: `${(items.filter((t) => done[t.id]).length / items.length) * 100}%` }} />
              </div>
              <ul className="rows">
                {items.map((t) => (
                  <li key={t.id}>
                    <Link viewTransition to={`/learn/${t.id}`} className={t.ready ? '' : 'planned'}>
                      <StatusGlyph id={t.id} />
                      <span className="ttl">
                        {t.title}
                        {!t.essential && <span className="opt">Optional</span>}
                      </span>
                      <span className="tagline">{t.ready ? `${t.minutes} min` : 'Planned'}</span>
                    </Link>
                  </li>
                ))}
              </ul>
              </div>
            </section>
          )
        })}
      </div>
    </main>
  )
}
