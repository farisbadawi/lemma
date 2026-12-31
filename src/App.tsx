import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react'
import { NavLink, Route, Routes, useLocation, useNavigate, Link } from 'react-router-dom'
import { Icon } from './ui/controls'
import { setTheme, useTheme } from './lib/theme'
import { TOPICS, TRACKS, byId } from './content/curriculum'
import { GLOSSARY } from './content/glossary'
import { GAMES, KINDS } from './content/games'
import { dayKey, streakOf, useProgress } from './lib/store'
import { useFit } from './ui/fit'
import { Settings, usePrefs } from './ui/Settings'
import { loadPlain } from './content/plain'
import { LESSONS } from './lessons'
import { celebrate, chime, soundOn } from './ui/motion'

// Every page is its own file. The one in the address bar loads first; the rest are fetched quietly once it is idle, so clicks stay instant.
const load = {
  '': () => import('./pages/Home'),
  learn: () => import('./pages/LessonPage'),
  study: () => import('./pages/Study'),
  start: () => import('./pages/Start'),
  live: () => import('./pages/Live'),
  play: () => import('./pages/Play'),
  map: () => import('./pages/Map'),
  lab: () => import('./pages/Lab'),
  glossary: () => import('./pages/Glossary'),
  test: () => import('./pages/Test'),
  quizzes: () => import('./pages/Quizzes'),
}
const Home = lazy(load[''])
const LessonPage = lazy(load.learn)
const Study = lazy(load.study)
const Start = lazy(load.start)
const Live = lazy(load.live)
const Play = lazy(load.play)
const MapPage = lazy(load.map)
const LabIndex = lazy(() => load.lab().then((m) => ({ default: m.LabIndex })))
const Lab = lazy(() => load.lab().then((m) => ({ default: m.Lab })))
const Glossary = lazy(load.glossary)
const Test = lazy(load.test)
const Quizzes = lazy(load.quizzes)

/** Shown only on a first visit, while the page's own file arrives. A lesson already shows its title, in its final place. */
function Waiting() {
  const [, page, id] = useLocation().pathname.split('/')
  const t = page === 'learn' ? byId[id] : undefined
  if (!t) return <main className="page" style={{ minHeight: '100dvh' }} aria-busy="true" />
  return (
    <div className="lesson-wrap" aria-busy="true">
      <aside className="rail" />
      <main className="lesson" style={{ minHeight: '100dvh' }}>
        <div className="eyebrow" style={{ display: 'flex', gap: 10, alignItems: 'center', minHeight: 'var(--mark, 34px)' }}>
          <span style={{ color: 'var(--ca)' }}>{TRACKS.find((x) => x.id === t.track)?.no}</span> {TRACKS.find((x) => x.id === t.track)?.title}
        </div>
        <h1>{t.title}</h1>
        <p className="dek">{t.summary}</p>
      </main>
      <aside className="rail toc-col" />
    </div>
  )
}

/** Fetch what a link needs before it is clicked. A failed warm-up is ignored: the click itself will report it. */
const warm = (hash: string) => {
  const [, page = '', id] = hash.replace(/^#/, '').split('?')[0].split('/')
  const quiet = () => {}
  load[page as keyof typeof load]?.().catch(quiet)
  if (page === 'learn' || page === 'lab') LESSONS[id]?.().catch(quiet)
  if (page === 'learn') loadPlain().catch(quiet)
}
/** Once the page is idle: every other page, and the maths fonts, so the first equations appear finished instead of swapping fonts. */
const warmAll = () => {
  Object.values(load).forEach((f) => f().catch(() => {}))
  loadPlain().catch(() => {})
  for (const f of ['KaTeX_Main', 'italic 1em KaTeX_Math', 'bold 1em KaTeX_Main', 'KaTeX_Size1', 'KaTeX_Size2', 'KaTeX_AMS']) document.fonts?.load(f.includes(' ') ? f : '1em ' + f).catch(() => {})
}
warm(location.hash)

const PAGES = [['/', 'Learn', 'Your path and every lesson'], ['/study', 'Practise', 'What to do next, reviews, and your road to mastery'], ['/live', 'Live AI', 'Three small AI models running on your device'], ['/play', 'Play', 'Every interactive figure, one after another'], ['/quizzes', 'Quizzes', 'Ten kinds of quiz game across every subject'], ['/map', 'Map', 'How the lessons depend on each other']]

/** Streak and daily ring: solve your daily goal of checks to close the ring; consecutive days build the streak. */
function Daily() {
  const days = useProgress((p) => p.days)
  const goal = useProgress((p) => p.goal)
  const today = days[dayKey()] ?? 0
  const streak = streakOf(days)
  const prev = useRef(today)
  useEffect(() => {
    if (prev.current < goal && today >= goal) (celebrate(), chime('done'))
    prev.current = today
  }, [today, goal])
  const f = Math.min(1, today / goal)
  const say = `Today: ${today} of ${goal} questions answered, which fills the ring. ${streak} ${streak === 1 ? 'day' : 'days'} in a row.`
  return (
    <Link viewTransition to="/study" className={'daily' + (f >= 1 ? ' full' : '')} title={say} aria-label={say}>
      <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
        <circle cx="13" cy="13" r="10" fill="none" stroke="var(--paper-3)" strokeWidth="3.4" />
        <circle cx="13" cy="13" r="10" fill="none" stroke="var(--ring)" strokeWidth="3.4" strokeLinecap="round" pathLength={1} strokeDasharray="1" strokeDashoffset={1 - f} transform="rotate(-90 13 13)" />
      </svg>
      <Icon name="flame" size={15} />
      <b>{streak}</b>
    </Link>
  )
}

export function Mark({ size = 26 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <linearGradient id="mark-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--brand)" />
          <stop offset="1" stopColor="var(--brand-2)" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="9" fill="url(#mark-g)" />
      <rect x="0.5" y="0.5" width="31" height="31" rx="8.5" fill="none" stroke="none" />
      <path d="M7 23 C 13 23, 15 9, 25 9" stroke="var(--paper-2)" strokeWidth="2.6" fill="none" strokeLinecap="round" />
      <circle cx="14.2" cy="16" r="2.6" fill="var(--paper-2)" />
    </svg>
  )
}

export default function App() {
  const [search, setSearch] = useState(false)
  const [tune, setTune] = useState(false)
  useFit()
  usePrefs()
  const [sound, setSound] = useState(soundOn)
  const theme = useTheme()
  const loc = useLocation()
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const typing = /INPUT|TEXTAREA/.test((e.target as HTMLElement).tagName)
      if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing)) {
        e.preventDefault()
        setSearch(true)
      }
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [])
  // Cursor-following light on any .spot surface (one listener for the whole app).
  useEffect(() => {
    const move = (e: PointerEvent) => {
      const el = (e.target as Element | null)?.closest?.('.spot') as HTMLElement | null
      if (!el) return
      const r = el.getBoundingClientRect()
      el.style.setProperty('--sx', `${e.clientX - r.left}px`)
      el.style.setProperty('--sy', `${e.clientY - r.top}px`)
      el.style.setProperty('--rx', `${(((e.clientY - r.top) / r.height - 0.5) * -7).toFixed(2)}deg`)
      el.style.setProperty('--ry', `${(((e.clientX - r.left) / r.width - 0.5) * 9).toFixed(2)}deg`)
    }
    // While the learner drags inside a figure, glide transitions are suspended so marks track the pointer exactly.
    const down = (e: PointerEvent) => (e.target as Element | null)?.closest?.('.figure') && document.documentElement.classList.add('interacting')
    const up = () => document.documentElement.classList.remove('interacting')
    window.addEventListener('pointermove', move, { passive: true })
    window.addEventListener('pointerdown', down, true)
    window.addEventListener('pointerup', up, true)
    window.addEventListener('pointercancel', up, true)
    return () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerdown', down, true)
      window.removeEventListener('pointerup', up, true)
      window.removeEventListener('pointercancel', up, true)
    }
  }, [])
  // Pointing at a link, touching it or tabbing to it starts its download, usually before the click lands.
  useEffect(() => {
    const seen = new Set<string>()
    const near = (e: Event) => {
      const h = (e.target as Element | null)?.closest?.<HTMLAnchorElement>('a[href^="#/"]')?.hash
      if (h && !seen.has(h)) (seen.add(h), warm(h))
    }
    const kinds = ['pointerover', 'touchstart', 'focusin']
    kinds.forEach((k) => document.addEventListener(k, near, { passive: true }))
    const saving = (navigator as { connection?: { saveData?: boolean } }).connection?.saveData
    const idle = window.requestIdleCallback ?? ((f: () => void) => window.setTimeout(f, 1))
    const t = saving ? 0 : window.setTimeout(() => idle(warmAll), 1800)
    return () => (clearTimeout(t), kinds.forEach((k) => document.removeEventListener(k, near)))
  }, [])
  useEffect(() => {
    if (!loc.pathname.startsWith('/learn/')) window.scrollTo(0, 0)
    const [, page, id] = loc.pathname.split('/')
    const name = page === 'learn' || page === 'lab' ? TOPICS.find((t) => t.id === id)?.title : ({ study: 'Practise', live: 'Live AI', play: 'Play', quizzes: 'Quizzes', map: 'Map', glossary: 'Glossary', start: 'Choose your path', test: 'Final test', lab: 'Lab' } as Record<string, string>)[page]
    document.title = name ? `${name} · Lemma` : 'Lemma · The mathematics of machine learning'
  }, [loc.pathname])
  return (
    <>
      <header className="topbar">
        <Link viewTransition to="/" className="brand" aria-label="Lemma home">
          <Mark />
          <span className="brand-name">Lemma</span>
        </Link>
        <nav className="nav" aria-label="Primary">
          {PAGES.map(([to, name, what]) => (
            <NavLink viewTransition key={to} to={to} end={to === '/'} title={what}>{name}</NavLink>
          ))}
        </nav>
        <div className="spacer" />
        <button className="searchbtn" onClick={() => setSearch(true)} aria-label="Search lessons and terms">
          <Icon name="search" size={15} />
          <span>Search concepts</span>
          <kbd>⌘K</kbd>
        </button>
        <Daily />
        <button className="iconbtn" aria-label="Settings" title="Settings: path, depth, text size, motion" onClick={() => setTune(true)}>
          <Icon name="tune" />
        </button>
        <button className="iconbtn hide-s" aria-pressed={sound} aria-label={sound ? 'Mute sounds' : 'Turn sounds on'} onClick={() => (localStorage.setItem('lemma:sound', sound ? 'off' : 'on'), setSound(!sound))}>
          <Icon name={sound ? 'sound' : 'mute'} />
        </button>
        <button
          className="iconbtn theme-btn"
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            setTheme(theme === 'dark' ? 'light' : 'dark', { x: r.left + r.width / 2, y: r.top + r.height / 2 })
          }} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          <span key={theme} className="theme-icon">
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </span>
        </button>
      </header>
      <Suspense fallback={<Waiting />}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/learn/:id" element={<LessonPage />} />
        <Route path="/glossary" element={<Glossary />} />
        <Route path="/lab" element={<LabIndex />} />
        <Route path="/lab/:id" element={<Lab />} />
        <Route path="/study" element={<Study />} />
        <Route path="/map" element={<MapPage />} />
        <Route path="/play" element={<Play />} />
        <Route path="/start" element={<Start />} />
        <Route path="/test/:path" element={<Test />} />
        <Route path="/quizzes" element={<Quizzes />} />
        <Route path="/quizzes/:id" element={<Quizzes />} />
        <Route path="/live" element={<Live />} />
        <Route path="/live/:id" element={<Live />} />
        <Route path="*" element={<Home />} />
      </Routes>
      </Suspense>
      <nav className="tabbar" aria-label="Primary">
        {PAGES.map(([to, name, what]) => (
          <NavLink viewTransition key={to} to={to} end={to === '/'} title={what}>{name}</NavLink>
        ))}
      </nav>
      {tune && <Settings onClose={() => setTune(false)} />}
      {search && <Search onClose={() => setSearch(false)} />}
    </>
  )
}

type Hit = { kind: string; title: string; sub: string; to: string; score: number }

function Search({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState('')
  const [sel, setSel] = useState(0)
  const nav = useNavigate()
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => input.current?.focus(), [])
  const hits = useMemo<Hit[]>(() => {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean)
    const score = (title: string, hay: string) => {
      if (!words.length) return 0
      const t = title.toLowerCase()
      const h = (title + ' ' + hay).toLowerCase()
      if (!words.every((w) => h.includes(w))) return -1
      return words.reduce((s, w) => s + (t.startsWith(w) ? 6 : t.includes(w) ? 3 : 1), 0)
    }
    const all: Hit[] = [
      ...TOPICS.map((t) => ({
        kind: t.ready ? 'Lesson' : 'Planned',
        title: t.title,
        sub: `${TRACKS.find((x) => x.id === t.track)!.title} · ${t.summary}`,
        to: `/learn/${t.id}`,
        score: score(t.title, `${t.summary} ${t.keywords ?? ''} ${t.track}`) + (t.ready ? 4 : 0),
      })),
      ...GLOSSARY.map((g) => ({ kind: 'Term', title: g.term, sub: g.def, to: `/glossary#${g.id}`, score: score(g.term, g.def) })),
      ...GAMES.map((g) => ({ kind: 'Quiz', title: g.title, sub: `${KINDS[g.kind].name}. ${g.line}`, to: `/quizzes/${g.id}`, score: score(g.title, `${g.line} ${KINDS[g.kind].name} quiz game`) })),
    ]
    if (!words.length) return all.filter((h) => h.kind === 'Lesson').slice(0, 8)
    return all.filter((h) => h.score >= 0).sort((a, b) => b.score - a.score).slice(0, 12)
  }, [q])
  const go = (h: Hit) => {
    nav(h.to, { viewTransition: true })
    onClose()
  }
  return (
    <div className="scrim" onPointerDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Search">
        <input
          ref={input}
          value={q}
          placeholder="Search lessons, concepts and notation…"
          onChange={(e) => {
            setQ(e.target.value)
            setSel(0)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') onClose()
            if (e.key === 'ArrowDown') (e.preventDefault(), setSel((s) => Math.min(hits.length - 1, s + 1)))
            if (e.key === 'ArrowUp') (e.preventDefault(), setSel((s) => Math.max(0, s - 1)))
            if (e.key === 'Enter' && hits[sel]) go(hits[sel])
          }}
          aria-label="Search query"
          role="combobox"
          aria-expanded="true"
          aria-controls="search-results"
        />
        {hits.length ? (
          <ul id="search-results" role="listbox">
            {hits.map((h, i) => (
              <li key={h.kind + h.title}>
                <button role="option" aria-selected={i === sel} onMouseEnter={() => setSel(i)} onClick={() => go(h)}>
                  <span className="kind">{h.kind}</span>
                  <span>
                    {h.title}
                    <span className="sub">{h.sub}</span>
                  </span>
                  {i === sel && <Icon name="arrow" size={14} />}
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <div className="empty">No lessons or terms match “{q}”. Try a symbol name like “gradient” or “softmax”.</div>
        )}
        <div className="foot">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> to move
          </span>
          <span>
            <kbd>↵</kbd> to open
          </span>
          <span>
            <kbd>esc</kbd> to close
          </span>
        </div>
      </div>
    </div>
  )
}
