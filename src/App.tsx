import { useEffect, useMemo, useRef, useState } from 'react'
import { NavLink, Route, Routes, useLocation, useNavigate, Link } from 'react-router-dom'
import { Icon } from './ui/controls'
import { setTheme, useTheme } from './lib/theme'
import { TOPICS, TRACKS } from './content/curriculum'
import { GLOSSARY } from './content/glossary'
import Study from './pages/Study'
import Home from './pages/Home'
import LessonPage from './pages/LessonPage'
import Glossary from './pages/Glossary'
import { Lab, LabIndex } from './pages/Lab'
import MapPage from './pages/Map'
import Play from './pages/Play'
import { dayKey, streakOf, useProgress } from './lib/store'
import { useFit } from './ui/fit'
import { Settings, usePrefs } from './ui/Settings'
import Start from './pages/Start'
import Test from './pages/Test'
import Live from './pages/Live'
import { celebrate, chime, soundOn } from './ui/motion'

const PAGES = [['/', 'Learn', 'Your path and every lesson'], ['/study', 'Practise', 'What to do next, reviews, and your road to mastery'], ['/live', 'Live AI', 'Three small AI models running on your device'], ['/play', 'Play', 'Every interactive figure, one after another'], ['/map', 'Map', 'How the lessons depend on each other']]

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
  useEffect(() => {
    if (!loc.pathname.startsWith('/learn/')) window.scrollTo(0, 0)
    const [, page, id] = loc.pathname.split('/')
    const name = page === 'learn' || page === 'lab' ? TOPICS.find((t) => t.id === id)?.title : ({ study: 'Practise', live: 'Machines', play: 'Play', map: 'Map', glossary: 'Glossary', start: 'Choose your path', test: 'Final test', lab: 'Lab' } as Record<string, string>)[page]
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
        <Route path="/live" element={<Live />} />
        <Route path="/live/:id" element={<Live />} />
        <Route path="*" element={<Home />} />
      </Routes>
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
