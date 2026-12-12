import { Link } from 'react-router-dom'
import { CORE_PATH, READY, TOPICS, TRACKS, byId } from '../content/curriculum'
import { useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { StatusGlyph } from '../ui/Status'
import { Thumb } from '../ui/thumbs'

export default function Home() {
  const last = useProgress((p) => p.last)
  const done = useProgress((p) => p.done)
  const nDone = READY.filter((t) => done[t.id]).length
  const solved = useProgress((p) => Object.values(p.passed).reduce((s, a) => s + a.length, 0))
  const bookmarks = useProgress((p) => p.bookmarks)
  const nextCore = CORE_PATH.find((id) => !done[id]) ?? 'pca'
  const resume = last && byId[last]?.ready && !done[last] ? last : nextCore
  return (
    <main className="page">
      <section className="intro">
        <div>
          <span className="eyebrow">The mathematics of machine learning</span>
          <h1>
            Learn the maths behind models by <em>moving</em> it.
          </h1>
        </div>
        <div>
          <p>
            Each lesson starts from a question, lets you manipulate the idea directly, then writes down the equation that describes what you just saw. Everything runs in your browser,
            computed live. Assumes arithmetic; rebuilds the rest.
          </p>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <Link className="btn primary lg" to={`/learn/${resume}`}>
              {last ? 'Continue' : 'Start'}: {byId[resume].title}
              <Icon name="arrow" size={14} />
            </Link>
            <Link className="btn lg" to="/map">
              View the map
            </Link>
          </div>
          <div className="stats" aria-label="Your progress">
            <div>
              <b className="num">
                {nDone}
                <span className="muted">/{READY.length}</span>
              </b>
              <span className="eyebrow">Lessons complete</span>
            </div>
            <div>
              <b className="num">{solved}</b>
              <span className="eyebrow">Checks solved</span>
            </div>
            <div>
              <b className="num">{TOPICS.length}</b>
              <span className="eyebrow">Topics mapped</span>
            </div>
          </div>
        </div>
      </section>

      <div className="section-head">
        <h2>The core path</h2>
        <p>Six lessons that take you from a vector to a trained neural network.</p>
      </div>
      <nav className="route" aria-label="Core learning path">
        {CORE_PATH.map((id, i) => (
          <Link key={id} to={`/learn/${id}`}>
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
                <Link to={`/learn/${b}`}>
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
        <Link className="btn ghost right" to="/map">
          Prerequisite map <Icon name="arrow" size={14} />
        </Link>
      </div>
      <div className="tracks">
        {TRACKS.map((tr) => {
          const items = TOPICS.filter((t) => t.track === tr.id)
          return (
            <section className="track" key={tr.id} aria-labelledby={'tr-' + tr.id}>
              <div className="track-head">
                <span className="no">{tr.no}</span>
                <h3 id={'tr-' + tr.id}>{tr.title}</h3>
                <span className="count">
                  {items.filter((t) => t.ready).length}/{items.length} ready
                </span>
              </div>
              <p className="blurb">{tr.blurb}</p>
              <ul className="rows">
                {items.map((t) => (
                  <li key={t.id}>
                    <Link to={`/learn/${t.id}`} className={t.ready ? '' : 'planned'}>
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
            </section>
          )
        })}
      </div>
    </main>
  )
}
