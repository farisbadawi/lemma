import { Link } from 'react-router-dom'
import { TOPICS, TRACKS, byId } from '../content/curriculum'
import { usePlan } from '../lib/plan'
import { streakOf, useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { Hero } from '../ui/Hero'
import { StatusGlyph } from '../ui/Status'
import { Destinations } from '../ui/Destinations'
import { Machines } from '../ui/Machines'
import { Thumb } from '../ui/thumbs'

export default function Home() {
  const { p, route, title, next, due, finished } = usePlan()
  const last = p.last && byId[p.last]?.ready && !finished(p.last) ? p.last : undefined
  const go = last ?? next
  const doneHere = route.filter((id) => p.done[id]).length
  const fresh = !p.set && Object.keys(p.done).length === 0 && !p.last
  const bookmarks = useProgress((x) => x.bookmarks).filter((b) => byId[b])
  return (
    <main className="home">
      <Hero>
        <h1>Learn the maths behind AI by moving it.</h1>
        <p>Every point on this land is one possible model, and its height is how wrong that model is, called its loss. Training means finding the way down. {TOPICS.length} lessons take you from a single switch to a transformer.</p>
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
              <span>Finished</span>
              <b>{doneHere} of {route.length} lessons</b>
              <div className="meter"><i style={{ width: `${(100 * doneHere) / route.length}%` }} /></div>
            </div>
            <div>
              <span>Ready to review</span>
              <b>{due.length ? `${due.length} ${due.length === 1 ? 'lesson' : 'lessons'}` : 'Nothing right now'}</b>
              <Link viewTransition to="/study">See your road to mastery</Link>
            </div>
            <div>
              <span>In a row</span>
              <b>{streakOf(p.days)} {streakOf(p.days) === 1 ? 'day' : 'days'}</b>
            </div>
          </section>
        )}

        <Destinations />
      </div>
      <Machines />
      <div className="home-body">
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
  <ul className="lessons plate">
    {ids.map((id) => (
      <li key={id}>
        <Link viewTransition to={`/learn/${id}`}>
          <Thumb id={id} />
          <span>
            <StatusGlyph id={id} />
            {byId[id].title}
          </span>
        </Link>
      </li>
    ))}
  </ul>
)
