import { Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { LABS, TRACKS, byId } from '../content/curriculum'
import { progress, useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { LessonCtx } from '../ui/lesson'
import { labComp } from './Lab'

/** A vertical, one-per-screen feed of every instrument, shuffled fresh on each visit. */
export default function Play() {
  const order = useMemo(() => {
    const a = [...LABS]
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[a[i], a[j]] = [a[j], a[i]]
    }
    return a
  }, [])
  useEffect(() => {
    document.documentElement.classList.add('feed-mode')
    return () => document.documentElement.classList.remove('feed-mode')
  }, [])
  return (
    <main className="feed">
      {order.map((l, i) => (
        <FeedCard key={l.id} id={l.id} title={l.title} desc={l.desc} n={i + 1} total={order.length} />
      ))}
    </main>
  )
}

function FeedCard({ id, title, desc, n, total }: { id: string; title: string; desc: string; n: number; total: number }) {
  const ref = useRef<HTMLElement>(null)
  const [near, setNear] = useState(n <= 2)
  const saved = useProgress((p) => p.bookmarks.includes(id))
  useEffect(() => {
    if (near || !ref.current) return
    const io = new IntersectionObserver((es) => es.some((e) => e.isIntersecting) && (setNear(true), io.disconnect()), { rootMargin: '120% 0px' })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [near])
  const C = labComp(id)
  return (
    <section ref={ref} className="feed-card">
      <header>
        <span className="eyebrow">
          {n === 1 ? 'Every figure in the book, in random order. Scroll for the next one.' : `${TRACKS.find((t) => t.id === byId[id].track)!.title}. ${n} of ${total}`}
        </span>
        <h2>{title}</h2>
        <p>{desc}</p>
      </header>
      <div className="feed-stage">
        {near ? (
          <LessonCtx.Provider value={{ id: 'lab' }}>
            <Suspense fallback={<div className="empty-state">Loading…</div>}>
              <C />
            </Suspense>
          </LessonCtx.Provider>
        ) : (
          <div className="empty-state">…</div>
        )}
      </div>
      <footer>
        <Link viewTransition className="btn primary lg" to={`/learn/${id}`}>
          Learn why it works
          <span className="ico">
            <Icon name="arrow" size={14} />
          </span>
        </Link>
        <button className="btn lg" aria-pressed={saved} onClick={() => progress.toggleBookmark(id)}>
          <Icon name={saved ? 'bookmarkFill' : 'bookmark'} size={15} /> {saved ? 'Saved' : 'Save'}
        </button>
        <span className="muted">Scroll for another</span>
      </footer>
    </section>
  )
}
