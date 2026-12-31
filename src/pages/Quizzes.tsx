// Every quiz in one place, sorted by subject or by kind of game.
import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { GAMES, KINDS, gameById, gameOfDay, type Game, type Kind } from '../content/games'
import { TRACKS } from '../content/curriculum'
import { dayKey, useProgress } from '../lib/store'
import { Icon, Seg } from '../ui/controls'
import { Quiz } from '../ui/Quiz'

const MARK: Record<Kind, string> = {
  name: 'M14 18 H74 M14 32 H52 M14 46 H64 M84 32 l8 8 l16 -18', match: 'M14 16 H44 M14 32 H44 M14 48 H44 M76 16 H106 M76 32 H106 M76 48 H106 M44 16 L76 48 M44 48 L76 16', groups: 'M20 12 h16 v16 h-16 z M44 12 h16 v16 h-16 z M68 12 h16 v16 h-16 z M20 36 h16 v16 h-16 z M44 36 h16 v16 h-16 z M68 36 h16 v16 h-16 z',
  order: 'M14 50 H34 M42 38 H62 M70 26 H90 M98 14 H112', truth: 'M16 34 l10 10 l20 -26 M72 18 l26 26 M98 18 l-26 26', guess: 'M12 40 H108 M12 34 V46 M36 36 V44 M60 34 V46 M84 36 V44 M108 34 V46 M70 28 l-6 -12 h12 z', decode: 'M14 18 H54 M14 30 H42 M66 24 H80 M74 18 l6 6 l-6 6 M66 44 H108 M66 54 H94',
  fix: 'M58 28 a16 16 0 1 0 -0.1 0.1 M54 40 L74 56', gates: 'M10 22 H40 M10 42 H40 M40 12 V52 H58 a20 20 0 0 0 0 -40 z M78 32 H110', bits: 'M20 14 V50 M36 24 V40 M52 14 V50 M68 14 V50 M84 24 V40 M100 14 V50',
}
const Tiles = ({ list }: { list: Game[] }) => {
  const games = useProgress((p) => p.games)
  return (
    <ul className="lessons plate">
      {list.map((g) => (
        <li key={g.id}>
          <Link viewTransition to={`/quizzes/${g.id}`}>
            <svg viewBox="0 0 120 64" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={MARK[g.kind]} pathLength={1} /></svg>
            <span>{games[g.id]?.won && <Icon name="check" size={14} />}<span>{g.title}<small className="g-kind">{KINDS[g.kind].name}{games[g.id] ? `. Best ${games[g.id].best} of ${games[g.id].of}` : ''}</small></span></span>
          </Link>
        </li>
      ))}
    </ul>
  )
}

export default function Quizzes() {
  const { id } = useParams()
  const [by, setBy] = useState<'subject' | 'kind'>('subject')
  const games = useProgress((p) => p.games)
  const g = id ? gameById[id] : undefined
  if (g) {
    const others = GAMES.filter((x) => x.id !== g.id && !games[x.id]?.won)
    const next = others.find((x) => x.track === g.track) ?? others.find((x) => x.kind === g.kind) ?? others[0]
    return (
      <main className="page quizpage" key={g.id}>
        <p className="g-back"><Link viewTransition to="/quizzes"><Icon name="back" size={14} /> All quizzes</Link></p>
        <Quiz id={g.id} />
        <div className="studyrow">
          {next && <Link viewTransition className="btn lg" to={`/quizzes/${next.id}`}>Next: {next.title}<span className="ico"><Icon name="arrow" size={14} /></span></Link>}
        </div>
      </main>
    )
  }
  const today = gameOfDay(dayKey())
  const won = GAMES.filter((x) => games[x.id]?.won).length
  const kinds = Object.keys(KINDS) as Kind[]
  const tally = (l: Game[]) => `${l.filter((x) => games[x.id]?.won).length} of ${l.length} won`
  return (
    <main className="page quizpage">
      <header className="home-head">
        <h1>Quizzes</h1>
        <p>Ten kinds of game across every subject. You have won {won} of {GAMES.length}. The first win on each quiz each day counts towards your daily goal.</p>
      </header>
      <Link viewTransition className="g-today spot" to={`/quizzes/${today.id}`}>
        <span><small>Today’s quiz</small><b>{today.title}</b><span>{KINDS[today.kind].name}. {today.line}</span></span>
        <span className="btn primary lg">Play</span>
      </Link>
      <Seg label="Sort by" value={by} options={[{ v: 'subject', l: 'Subject' }, { v: 'kind', l: 'Kind of game' }]} onChange={setBy} />
      {by === 'subject'
        ? TRACKS.filter((t) => GAMES.some((x) => x.track === t.id)).map((t) => <section className="subject" key={t.id}><header><h3>{t.title}</h3><p>{tally(GAMES.filter((x) => x.track === t.id))}</p></header><Tiles list={GAMES.filter((x) => x.track === t.id)} /></section>)
        : kinds.map((k) => <section className="subject" key={k}><header><h3>{KINDS[k].name}</h3><p>{KINDS[k].how}</p></header><Tiles list={GAMES.filter((x) => x.kind === k)} /></section>)}
    </main>
  )
}
