import { usePlan, Plan } from './Study'
import { Link } from 'react-router-dom'
import { CORE_PATH, READY, TOPICS, TRACKS, byId } from '../content/curriculum'
import { streakOf, useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { StatusGlyph } from '../ui/Status'
import { Thumb } from '../ui/thumbs'
import { useEffect, useMemo, useRef } from 'react'
import { SURFACES, optimize, type OptKind } from '../math/optim'
import { REDUCED, easeOut, useCountUp } from '../ui/motion'

/** Ambient hero: three real optimizers descending the same landscape, redrawn every few seconds. */
const RUNS: { k: OptKind; lr: number; h: string; l: string }[] = [
  { k: 'gd', lr: 0.04, h: '#ff6b4f', l: 'Gradient descent' },
  { k: 'momentum', lr: 0.02, h: '#f3b94d', l: 'Momentum' },
  { k: 'adam', lr: 0.06, h: '#f5f5f7', l: 'Adam' },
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
  const ref = useRef<HTMLCanvasElement>(null)
  const geo = useMemo(() => {
    const N = 46
    const h = (f: number) => 0.5 * Math.log1p((f + 0.35) * 1.2) // smooth compression, no clipped ledges
    const V: number[][] = []
    for (let j = 0; j <= N; j++)
      for (let i = 0; i <= N; i++) {
        const x = -1.9 + (3.8 * i) / N
        const y = -1.9 + (3.8 * j) / N
        V.push([x, y, h(S.f([x, y]))])
      }
    const runs = RUNS.map((r) => {
      const pts = optimize(S, [1.7, 1.45], { kind: r.k, lr: r.lr }, 260).map(([x, y]) => [x, y, h(S.f([x, y])) + 0.03])
      const cum = [0]
      for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]))
      return { ...r, pts, cum }
    })
    return { N, V, runs }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const c = ref.current!
    const ctx = c.getContext('2d')!
    const { N, V, runs } = geo
    const mouse = { x: 0, tx: 0 }
    const onMove = (e: PointerEvent) => {
      const r = c.getBoundingClientRect()
      mouse.tx = ((e.clientX - r.left) / r.width) * 2 - 1
    }
    const onLeave = () => (mouse.tx = 0)
    c.addEventListener('pointermove', onMove)
    c.addEventListener('pointerleave', onLeave)
    const ramp = (t: number) => {
      const A = t < 0.5 ? [58, 215, 154] : [92, 157, 255]
      const B = t < 0.5 ? [92, 157, 255] : [169, 139, 255]
      const k = t < 0.5 ? t * 2 : (t - 0.5) * 2
      return A.map((v, i) => Math.round(v + (B[i] - v) * k))
    }
    const quads = Array.from({ length: N * N }, (_, q) => q)
    let raf = 0
    const t0 = performance.now()
    const frame = (now: number) => {
      const dpr = Math.min(2, devicePixelRatio || 1)
      const W = c.clientWidth
      const H = c.clientHeight
      if (c.width !== Math.round(W * dpr)) (c.width = Math.round(W * dpr)), (c.height = Math.round(H * dpr))
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, W, H)
      const t = now - t0
      mouse.x += (mouse.tx - mouse.x) * 0.06
      const yaw = 0.3 + (REDUCED ? 0 : 0.14 * Math.sin(t * 0.00028)) + mouse.x * 0.28 // valleys read left to right
      const ca = Math.cos(yaw)
      const sa = Math.sin(yaw)
      const sc = W / 5.35
      const P = (p: number[]) => {
        const xr = p[0] * ca - p[1] * sa
        const yr = p[0] * sa + p[1] * ca
        return [W / 2 + sc * xr, H * 0.62 + sc * (yr * 0.5 - p[2] * 0.8), yr]
      }
      const S2 = V.map(P)
      const depth = (q: number) => S2[Math.floor(q / N) * (N + 1) + (q % N)][2]
      quads.sort((a, b) => depth(a) - depth(b))
      ctx.lineWidth = 1
      for (const q of quads) {
        const i = q % N
        const j = Math.floor(q / N)
        const a = j * (N + 1) + i
        const idx = [a, a + 1, a + N + 2, a + N + 1]
        const z = (V[idx[0]][2] + V[idx[2]][2]) / 3
        const tt = Math.min(1, z)
        const [r, g, b] = ramp(tt)
        const near = 0.45 + 0.55 * Math.min(1, Math.max(0, (S2[a][2] + 2.6) / 5.2))
        ctx.beginPath()
        idx.forEach((v, k) => (k ? ctx.lineTo(S2[v][0], S2[v][1]) : ctx.moveTo(S2[v][0], S2[v][1])))
        ctx.closePath()
        ctx.fillStyle = `rgb(${10 + r * 0.07 * near},${10 + g * 0.07 * near},${14 + b * 0.09 * near})`
        ctx.fill()
        ctx.strokeStyle = `rgba(${r},${g},${b},${(0.3 + 0.5 * (1 - tt)) * near})`
        ctx.stroke()
      }
      runs.forEach((r, i) => {
        const T = REDUCED ? 5.2 : (t / 1000 - i * 0.35 + 100) % 8
        const p = T < 5.2 ? easeOut(T / 5.2) : 1
        const fade = T < 6.8 ? 1 : Math.max(0, 1 - (T - 6.8) / 1)
        const L = r.cum[r.cum.length - 1] * p
        let j = r.cum.findIndex((v) => v >= L)
        if (j < 1) j = 1
        const f = (L - r.cum[j - 1]) / Math.max(1e-9, r.cum[j] - r.cum[j - 1])
        const head = P(r.pts[j - 1].map((v, k) => v + (r.pts[j][k] - v) * f))
        ctx.globalAlpha = fade
        ctx.shadowColor = r.h
        ctx.shadowBlur = 16
        ctx.strokeStyle = r.h
        ctx.lineWidth = 2.6
        ctx.lineJoin = ctx.lineCap = 'round'
        ctx.beginPath()
        for (let k = 0; k < j; k++) {
          const q = P(r.pts[k])
          k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])
        }
        ctx.lineTo(head[0], head[1])
        ctx.stroke()
        ctx.fillStyle = '#fff'
        ctx.beginPath()
        ctx.arc(head[0], head[1], 4.6, 0, 7)
        ctx.fill()
        ctx.shadowBlur = 0
        ctx.globalAlpha = 1
      })
      if (!REDUCED && !document.hidden) raf = requestAnimationFrame(frame)
      else if (!REDUCED) raf = window.setTimeout(() => requestAnimationFrame(frame), 400)
    }
    raf = requestAnimationFrame(frame)
    return () => {
      cancelAnimationFrame(raf)
      clearTimeout(raf)
      c.removeEventListener('pointermove', onMove)
      c.removeEventListener('pointerleave', onLeave)
    }
  }, [geo])
  return (
    <figure className="hero-fig hero-dark" aria-label="Three optimizers descending a three-dimensional loss landscape">
      <div className="hero-core">
        <canvas ref={ref} role="img" aria-label="Rotating loss surface with glowing optimizer paths" />
        <figcaption className="cap">
          {RUNS.map((r) => (
            <span key={r.k}>
              <i className="swatch" style={{ background: r.h }} />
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
  const {next:nextCore}=usePlan()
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
            <Link viewTransition className="btn primary lg" to={resume?`/learn/${resume}`:'/study'}>
              {resume ? (last?'Continue':'Start')+' · '+byId[resume].title : 'Review your learning'}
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

      <Plan home />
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
