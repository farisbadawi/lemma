import { Guided } from "../ui/Guided"
import { Suspense, lazy, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentType } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { TASKS, stepsOf } from '../lib/mastery'
import { Journal } from './Study'
import { usePlan } from '../lib/plan'
import { LEVELS, type Level } from '../content/levels'
import { TOPICS, TRACKS, byId, unlocks } from '../content/curriculum'
import { Mastery, Sources, useExtra } from '../ui/Mastery'
import { Rich } from '../ui/Tex'
import { LESSONS } from '../lessons'
import { progress, registry, useProgress } from '../lib/store'
import { Icon, Seg } from '../ui/controls'
import { LessonCtx, useVisit, withOrder } from '../ui/lesson'
import { celebrate, chime, drawIn } from '../ui/motion'
import { StatusGlyph } from '../ui/Status'
import { loadPlain } from '../content/plain'
import { PlainWords, SymbolsButton } from '../ui/Plain'

const cache: Record<string, ComponentType> = {}
const lessonComp = (id: string) => (cache[id] ??= lazy(() => Promise.all([LESSONS[id](), loadPlain()]).then(([m]) => ({ default: withOrder(m.default as () => React.ReactNode) }))))

/** The plain-words opening needs no figures, so it is readable while they are being prepared. */
function Opening({ id }: { id: string }) {
  return (
    <div style={{ minHeight: '100dvh' }} aria-busy="true">
      <PlainWords id={id} />
    </div>
  )
}

export default function LessonPage() {
  const { id = 'vectors' } = useParams()
  const t = byId[id]
  if (!t) return <main className="page"><div className="empty-state" style={{ marginTop: 64 }}>No lesson called “{id}”. <Link viewTransition to="/">Back to the curriculum</Link>.</div></main>
  return <LessonView key={id} id={id} />
}

function LessonView({ id }: { id: string }) {
  const t = byId[id]
  const track = TRACKS.find((x) => x.id === t.track)!
  const ready = !!t.ready && !!LESSONS[id]
  const Comp = ready ? lessonComp(id) : null
  const level = useProgress((p) => p.level)
  const setLevel = (l: Level) => {
    progress.saveScroll(id, window.scrollY)
    registry[id] = new Set()
    setLoaded(false)
    progress.update({ level: l })
  }
  const known = useProgress((p) => !!p.known[id])
  const jump = useSearchParams()[0].has('do')
  const all = useProgress((p) => p)
  const road = stepsOf(all, id)
  const task = road.tasks.find((x) => !road.passed.includes(x))
  const extra = useExtra(id)
  const bookmarked = useProgress((p) => p.bookmarks.includes(id))
  const passed = useProgress((p) => (p.passed[id] ?? []).filter((c) => registry[id]?.has(c) ?? true).length)
  const done = useProgress((p) => !!p.done[id])
  const [total, setTotal] = useState(0)
  const [toc, setToc] = useState<{ id: string; title: string }[]>([])
  const [active, setActive] = useState('')
  const [loaded, setLoaded] = useState(false)
  if (ready) useVisit(id) // eslint-disable-line react-hooks/rules-of-hooks

  // After the lazy lesson mounts: read its sections and registered checks, restore scroll, start scroll-spy.
  useEffect(() => {
    if (!loaded) return
    const secs = [...document.querySelectorAll<HTMLElement>('section[data-toc]')]
    setToc(secs.map((s) => ({ id: s.id, title: s.dataset.toc! })))
    setTotal(registry[id]?.size ?? 0)
    const y = progress.scrollOf(id)
    // A link to one mastery task lands on it; otherwise you return to where you stopped reading.
    requestAnimationFrame(() => (jump ? document.getElementById('mastery')?.scrollIntoView({ behavior: 'instant' as ScrollBehavior }) : window.scrollTo({ top: y, behavior: 'instant' as ScrollBehavior })))
    // Blocks rise in as they enter the viewport.
    const blocks = [...document.querySelectorAll<HTMLElement>('.lesson .question, .lesson h2, .lesson .figure, .lesson .predict, .lesson .check, .lesson .worked, .lesson details.deeper, .lesson .callout, .lesson .deriv, .lesson .inml, .lesson .mistakes, .lesson .mb')].filter((b) => !b.closest('.plain'))
    const rv = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && (e.target.classList.add('in'), e.target.classList.contains('figure') && drawIn(e.target), rv.unobserve(e.target))), { rootMargin: '0px 0px -6% 0px' })
    blocks.forEach((b) => (b.classList.add('rv'), rv.observe(b)))
    const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && setActive(e.target.id)), { rootMargin: '-30% 0px -60% 0px' })
    secs.forEach((s) => io.observe(s))
    let raf = 0
    const onScroll = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(() => {
        progress.saveScroll(id, window.scrollY)
        const max = document.documentElement.scrollHeight - innerHeight
        if (bar.current) bar.current.style.transform = `scaleX(${max > 0 ? Math.min(1, window.scrollY / max) : 0})`
      })
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      rv.disconnect()
      io.disconnect()
      window.removeEventListener('scroll', onScroll)
    }
  }, [loaded, id, level])
  useEffect(() => {
    if (!ready) window.scrollTo(0, 0)
  }, [ready])

  // Sliding indicator under the active table-of-contents entry.
  const bar = useRef<HTMLElement>(null)
  const tocRef = useRef<HTMLUListElement>(null)
  const [ind, setInd] = useState<{ y: number; h: number } | null>(null)
  useLayoutEffect(() => {
    const a = tocRef.current?.querySelector<HTMLElement>('a.active')
    setInd(a ? { y: a.offsetTop, h: a.offsetHeight } : null)
  }, [active, toc])
  // Completion moment when the last check is solved.
  const wasDone = useRef(done)
  const [toast, setToast] = useState<'in' | 'out' | null>(null)
  useEffect(() => {
    if (done && !wasDone.current) {
      setToast('in')
      celebrate()
      chime('done')
      const a = setTimeout(() => setToast('out'), 4200)
      const b = setTimeout(() => setToast(null), 4600)
      wasDone.current = done
      return () => (clearTimeout(a), clearTimeout(b))
    }
    wasDone.current = done
  }, [done])

  const { route, title: pathTitle, after } = usePlan()
  const at = route.indexOf(id)
  const prev = at > 0 ? byId[route[at - 1]] : null
  const nextId = after(id)
  const next = nextId ? byId[nextId] : null
  // A window of your path around this lesson; the rest is one click away on the home page.
  const near = at < 0 ? route.slice(0, 6) : route.slice(Math.max(0, at - 3), Math.max(0, at - 3) + 8)
  const siblings = useMemo(() => TOPICS.filter((x) => x.track === t.track), [t.track])

  return (
    <div className="lesson-wrap">
      <div className="readbar" aria-hidden="true">
        <i ref={bar} />
      </div>
      <aside className="rail" aria-label="Lessons">
        <h4 className="eyebrow">{pathTitle}</h4>
        <ul className="rail-list">
          {near.map((c) => (
            <li key={c}>
              <Link viewTransition to={`/learn/${c}`} className={c === id ? 'active' : ''}>
                <StatusGlyph id={c} />
                {byId[c].title}
              </Link>
            </li>
          ))}
        </ul>
        <Link viewTransition className="rail-more" to="/start">
          {at < 0 ? 'Not on your path.' : `Lesson ${at + 1} of ${route.length}.`} Change path
        </Link>
        <h4 className="eyebrow">{track.title}</h4>
        <ul className="rail-list">
          {siblings.map((c) => (
            <li key={c.id}>
              <Link viewTransition to={`/learn/${c.id}`} className={(c.id === id ? 'active ' : '') + (c.ready ? '' : 'planned')}>
                <StatusGlyph id={c.id} />
                {c.title}
              </Link>
            </li>
          ))}
        </ul>
      </aside>

      <main className="lesson">
        <div className="eyebrow" style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <span style={{ color: 'var(--ca)' }}>{track.no}</span> {track.title}
          {!t.essential && <span>Optional</span>}
          <button className="iconbtn mark" aria-pressed={bookmarked} onClick={() => progress.toggleBookmark(id)} aria-label={bookmarked ? 'Remove bookmark' : 'Bookmark this lesson'} title="Bookmark">
            <Icon name={bookmarked ? 'bookmarkFill' : 'bookmark'} />
          </button>
        </div>
        <h1>{t.title}</h1>
        <p className="dek">{t.summary}</p>
        <div className="meta">
          {t.minutes && <span>{t.minutes} min</span>}
          <span>
            Builds on:{' '}
            {t.prereqs.length
              ? t.prereqs.map((p, k) => (
                  <span key={p}>
                    {k > 0 && ', '}
                    <Link viewTransition to={`/learn/${p}`}>{byId[p].title}</Link>
                  </span>
                ))
              : 'nothing beyond arithmetic'}
          </span>
          <span className="lvl" title="How deep this and every other lesson goes. You can switch at any time and keep your progress.">
            <span aria-hidden="true">Depth</span>
            <Seg bare label="Level" value={level} options={LEVELS.map((l) => ({ v: l.id, l: l.name }))} onChange={setLevel} />
          </span>
        </div>

        {Comp ? (
          <LessonCtx.Provider value={{ id }}>
            <Suspense fallback={<Opening id={id} />}>
              <Loaded key={level} onReady={() => setLoaded(true)}>
                <PlainWords id={id} />
                <Comp />
                {extra?.idea && (
                  <p className="idea">
                    <span>The idea to keep</span>
                    <Rich>{extra.idea}</Rich>
                  </p>
                )}
                {level > 0 && <Guided id={id} />}
                <Mastery key={id} id={id} />
              </Loaded>
            </Suspense>
          </LessonCtx.Provider>
        ) : (
          <Planned id={id} />
        )}

        {ready && (
          <div className={'finish' + (done ? ' done' : '')}>
            {done ? (
              <>
                <svg width="44" height="44" viewBox="0 0 34 34" fill="none" aria-hidden="true">
                  <circle cx="17" cy="17" r="15" fill="var(--pos)" />
                  <path d="M10.5 17.5l4.5 4.5 8.5-9.5" stroke="#fff" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <div>
                  <b>{road.mastered ? 'Lesson mastered' : 'Lesson finished'}</b>
                  <span>
                    {road.mastered ? 'Every step done.' : `${road.n} of ${road.of} steps to mastery done. ${task ? `Next: ${TASKS[task].name.toLowerCase()}, just above.` : 'Only reviews are left. They come up on the Practise page.'}`}
                    {total > passed && ` ${total - passed} more ${total - passed === 1 ? 'question' : 'questions'} at this depth.`}
                  </span>
                </div>
                <Link viewTransition className="btn primary lg" to={next ? `/learn/${next.id}` : '/study'}>
                  {next ? `Next: ${next.title}` : 'Go to Practise'}
                  <span className="ico">
                    <Icon name="arrow" size={14} />
                  </span>
                </Link>
              </>
            ) : (
              <>
                <div>
                  <b>Finish this lesson</b>
                  <span>
                    {Math.max(0, total - passed)} of {total} questions left. Answer them all to finish it.
                  </span>
                </div>
                <button className="btn primary lg" onClick={() => document.querySelector('.lesson .check:not(.correct):not(.practice)')?.scrollIntoView({ behavior: 'smooth', block: 'center' })}>
                  Go to the next question
                </button>
                <button className="btn ghost" aria-pressed={known} onClick={() => progress.know([id], !known)}>
                  {known ? 'Skipped. Put it back on my path' : 'I already know this: skip it'}
                </button>
              </>
            )}
          </div>
        )}
        <Journal id={id} />
        <Sources id={id} />
        <div className="next">
          {prev ? (
            <Link viewTransition to={`/learn/${prev.id}`}>
              <span className="eyebrow">Previous</span>
              <span className="t">{prev.title}</span>
            </Link>
          ) : (
            <span />
          )}
          {next && (
            <Link viewTransition to={`/learn/${next.id}`} className="right">
              <span className="eyebrow">Next</span>
              <span className="t">{next.title}</span>
            </Link>
          )}
        </div>
      </main>

      <aside className="rail toc-col" aria-label="On this page">
        {ready && (
          <>
            <h4 className="eyebrow">Progress</h4>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, color: 'var(--ink-2)', marginBottom: 8 }}>
              <span>{done ? 'Finished' : 'Questions answered'}</span>
              <span className="num">
                {Math.min(passed, total)}/{total}
              </span>
            </div>
            <div className="meter" style={{ marginBottom: 28 }}>
              <i style={{ width: `${total ? (Math.min(passed, total) / total) * 100 : 0}%` }} />
            </div>
            <h4 className="eyebrow">On this page</h4>
            <ul className="toc" ref={tocRef}>
              {ind && <span className="toc-ind" aria-hidden="true" style={{ top: 0, transform: `translateY(${ind.y}px)`, height: ind.h }} />}
              {toc.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} className={active === s.id ? 'active' : ''} onClick={(e) => (e.preventDefault(), document.getElementById(s.id)?.scrollIntoView({ behavior: 'smooth' }))}>
                    {s.title}
                  </a>
                </li>
              ))}
            </ul>
            {passed > 0 && (
              <button className="btn ghost" style={{ marginTop: 20 }} onClick={() => progress.resetLesson(id)}>
                <Icon name="reset" size={13} /> Reset lesson progress
              </button>
            )}
          </>
        )}
      </aside>
      {loaded && <SymbolsButton id={id} />}
      {toast && (
        <div className={'toast' + (toast === 'out' ? ' out' : '')} role="status">
          <svg width="34" height="34" viewBox="0 0 34 34" fill="none" aria-hidden="true">
            <circle cx="17" cy="17" r="15" stroke="var(--cd)" strokeWidth="2.5" pathLength={1} />
            <path d="M10.5 17.5l4.5 4.5 8.5-9.5" stroke="var(--cd)" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" pathLength={1} />
          </svg>
          <div>
            <b>Lesson finished</b>
            <span>{next ? <>Up next: <Link viewTransition to={`/learn/${next.id}`}>{next.title}</Link></> : 'Every question answered.'}</span>
          </div>
        </div>
      )}
    </div>
  )
}

function Loaded({ onReady, children }: { onReady: () => void; children: React.ReactNode }) {
  useEffect(() => onReady(), []) // eslint-disable-line react-hooks/exhaustive-deps
  return <>{children}</>
}

function Planned({ id }: { id: string }) {
  const t = byId[id]
  const after = unlocks(id)
  const readyPre = t.prereqs.filter((p) => byId[p].ready)
  return (
    <div style={{ fontFamily: 'var(--sans)', marginTop: 28 }}>
      <div className="empty-state" style={{ textAlign: 'left', padding: 28 }}>
        <span className="eyebrow">Planned lesson</span>
        <p style={{ margin: '10px 0 0', fontSize: 15, color: 'var(--ink-2)' }}>
          This topic is mapped in the curriculum but its lesson is not written yet, so it is not marked as available. Its place in the prerequisite graph is shown below.
        </p>
      </div>
      {readyPre.length > 0 && (
        <p style={{ marginTop: 24, fontSize: 15 }}>
          Ready now and directly relevant:{' '}
          {readyPre.map((p, k) => (
            <span key={p}>
              {k > 0 && ', '}
              <Link viewTransition to={`/learn/${p}`}>{byId[p].title}</Link>
            </span>
          ))}
          .
        </p>
      )}
      {after.length > 0 && (
        <p style={{ fontSize: 15, color: 'var(--ink-2)' }}>
          Leads to:{' '}
          {after.map((a, k) => (
            <span key={a.id}>
              {k > 0 && ', '}
              <Link viewTransition to={`/learn/${a.id}`}>{a.title}</Link>
            </span>
          ))}
          .
        </p>
      )}
    </div>
  )
}
