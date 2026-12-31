// Ten kinds of quiz game. Each one reports a score and whether it counts as a win; Quiz records it.
import { useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { GLOSSARY } from '../content/glossary'
import { KINDS, gameById, plainWord, type DecodeGame, type FixGame, type Game, type GroupsGame, type GuessGame, type MatchGame, type NameGame, type OrderGame, type TruthGame } from '../content/games'
import { progress, registerCheck, useProgress } from '../lib/store'
import { FRESH, KIT, PAIRS, TABLES, bitsOf, circuit, fromBits, type Gate } from '../math/computer'
import { Icon } from './controls'
import { LessonCtx } from './lesson'
import { celebrate, chime } from './motion'

type End = (score: number, of: number, won: boolean) => void
type P<G> = { g: G; end: End }
const mix = <T,>(a: readonly T[]) => a.map((v) => [Math.random(), v] as const).sort((x, y) => x[0] - y[0]).map((x) => x[1])
const Says = ({ ok, children }: { ok: boolean; children: ReactNode }) => <div className={'feedback ' + (ok ? 'ok' : 'no')} role="status">{children}</div>
const Dots = ({ n, marks }: { n: number; marks: (boolean | undefined)[] }) => (
  <div className="g-dots" aria-hidden="true">{Array.from({ length: n }, (_, i) => <i key={i} className={marks[i] === undefined ? (i === marks.length ? 'now' : '') : marks[i] ? 'ok' : 'no'} />)}</div>
)
function useClock(secs: number, on: boolean, out: () => void) {
  const [left, set] = useState(secs)
  const done = useRef(out)
  done.current = out
  useEffect(() => {
    if (!on) return
    const until = Date.now() + secs * 1000
    const t = setInterval(() => {
      const s = Math.max(0, Math.ceil((until - Date.now()) / 1000))
      set(s)
      if (!s) (clearInterval(t), done.current())
    }, 200)
    return () => clearInterval(t)
  }, [on, secs])
  return left
}
const Clock = ({ left }: { left: number }) => <span className={'g-clock' + (left <= 10 ? ' low' : '')} role="timer" aria-label={`${left} seconds left`}>{Math.floor(left / 60)}:{String(left % 60).padStart(2, '0')}</span>

function Name({ g, end }: P<NameGame>) {
  const [on, setOn] = useState(false)
  const [got, setGot] = useState<number[]>([])
  const [over, setOver] = useState(false)
  const [v, setV] = useState('')
  const stop = (n = got.length) => (setOver(true), end(n, g.items.length, n >= g.items.length * 0.7))
  const left = useClock(g.secs, on && !over, stop)
  const type = (s: string) => {
    setV(s)
    const w = plainWord(s)
    const i = g.items.findIndex((it, k) => !got.includes(k) && it.slice(1).some((a) => plainWord(a) === w))
    if (i < 0) return
    const next = [...got, i]
    setGot(next)
    setV('')
    if (next.length === g.items.length) stop(next.length)
  }
  return (
    <>
      <div className="g-bar">
        {!on ? <button className="btn primary" onClick={() => setOn(true)}>Start the clock</button> : <input autoFocus aria-label="Type an answer" placeholder="Type an answer" value={v} disabled={over} onChange={(e) => type(e.target.value)} autoComplete="off" autoCapitalize="off" spellCheck={false} />}
        <b>{got.length} of {g.items.length}</b>
        <Clock left={left} />
        {on && !over && <button className="btn ghost" onClick={() => stop()}>Give up</button>}
      </div>
      <ul className="g-names">
        {g.items.map(([clue, answer], i) => {
          const s = got.includes(i) ? 'ok' : over ? 'no' : ''
          return <li key={clue} className={s}><span>{on ? clue : '• • •'}</span><b>{s ? answer : ''}</b></li>
        })}
      </ul>
    </>
  )
}

function Match({ g, end }: P<MatchGame>) {
  const deal = useMemo(() => mix(g.ids).slice(0, 6).map((id) => GLOSSARY.find((x) => x.id === id)!), [g])
  const right = useMemo(() => mix(deal), [deal])
  const [a, setA] = useState<string>()
  const [won, setWon] = useState<string[]>([])
  const [bad, setBad] = useState<string>()
  const [slips, setSlips] = useState(0)
  const pick = (id: string) => {
    if (!a) return
    if (id !== a) return setBad(id), setSlips(slips + 1), void setTimeout(() => setBad(undefined), 450)
    const next = [...won, id]
    setWon(next)
    setA(undefined)
    if (next.length === deal.length) end(Math.max(0, 6 - slips), 6, slips <= 3)
  }
  return (
    <>
      <p className="fineprint">{a ? 'Now choose its meaning.' : 'Choose a word.'} {slips > 0 && `${slips} ${slips === 1 ? 'slip' : 'slips'} so far.`}</p>
      <div className="g-match">
        <div>{deal.map((x) => <button key={x.id} className={'g-card' + (won.includes(x.id) ? ' ok' : '')} aria-pressed={a === x.id} disabled={won.includes(x.id)} onClick={() => setA(x.id)}><b>{x.term}</b></button>)}</div>
        <div>{right.map((x) => <button key={x.id} className={'g-card' + (won.includes(x.id) ? ' ok' : bad === x.id ? ' no' : '')} disabled={won.includes(x.id) || !a} onClick={() => pick(x.id)}>{x.def}</button>)}</div>
      </div>
    </>
  )
}

function Groups({ g, end }: P<GroupsGame>) {
  const tiles = useMemo(() => mix(g.groups.flatMap(([, w], k) => w.map((t) => ({ t, k })))), [g])
  const [sel, setSel] = useState<string[]>([])
  const [found, setFound] = useState<number[]>([])
  const [slips, setSlips] = useState(0)
  const [say, setSay] = useState('')
  const over = found.length === 4 || slips >= 4
  const submit = () => {
    const ks = sel.map((t) => tiles.find((x) => x.t === t)!.k)
    const best = Math.max(...[0, 1, 2, 3].map((k) => ks.filter((x) => x === k).length))
    if (best === 4) {
      const next = [...found, ks[0]]
      setFound(next)
      setSay('')
      if (next.length === 4) end(4, 4, true)
    } else {
      setSlips(slips + 1)
      setSay(best === 3 ? 'One away.' : 'Not a group.')
      if (slips + 1 >= 4) end(found.length, 4, false)
      if (best === 3) return
    }
    setSel([])
  }
  const row = (k: number, missed = false) => <div key={k} className={'g-found' + (missed ? ' missed' : '')} style={{ ['--g' as string]: `var(--c${'abde'[k]})` }}><b>{g.groups[k][0]}</b><span>{g.groups[k][1].join(', ')}</span></div>
  return (
    <>
      {found.map((k) => row(k))}
      {over ? [0, 1, 2, 3].filter((k) => !found.includes(k)).map((k) => row(k, true)) : (
        <>
          <div className="g-tiles">
            {tiles.filter((x) => !found.includes(x.k)).map(({ t }) => (
              <button key={t} aria-pressed={sel.includes(t)} disabled={!sel.includes(t) && sel.length === 4} onClick={() => setSel(sel.includes(t) ? sel.filter((x) => x !== t) : [...sel, t])}>{t}</button>
            ))}
          </div>
          <div className="g-bar">
            <button className="btn primary" disabled={sel.length !== 4} onClick={submit}>Check group</button>
            <button className="btn ghost" disabled={!sel.length} onClick={() => setSel([])}>Clear</button>
            <span role="status">{say} {4 - slips} {4 - slips === 1 ? 'mistake' : 'mistakes'} left.</span>
          </div>
        </>
      )}
    </>
  )
}

function Order({ g, end }: P<OrderGame>) {
  const start = useMemo(() => { let m = mix(g.items.map((_, i) => i)); if (m.every((v, i) => v === i)) m = m.reverse(); return m }, [g])
  const [placed, setPlaced] = useState<number[]>([])
  const [locked, setLocked] = useState(0) // how many at the front are known to be right
  const [tries, setTries] = useState(0)
  const n = g.items.length
  const done = locked === n
  const check = () => {
    const ok = placed.findIndex((v, i) => v !== i)
    const good = ok < 0 ? n : ok
    setTries(tries + 1)
    setLocked(good)
    if (good === n) return end(Math.max(1, n - tries), n, tries < 3)
    setPlaced(placed.slice(0, good))
  }
  return (
    <>
      <div className="g-ends"><span>{g.from}</span></div>
      <ol className="g-order">
        {Array.from({ length: n }, (_, i) => {
          const v = placed[i]
          return <li key={i} className={i < locked ? 'ok' : v === undefined ? 'empty' : ''}>{v === undefined ? <span>{i + 1}</span> : <button disabled={i < locked} onClick={() => setPlaced(placed.slice(0, i))} aria-label={`${g.items[v][0]}. Take it back`}><b>{g.items[v][0]}</b>{i < locked && <small>{g.items[v][1]}</small>}</button>}</li>
        })}
      </ol>
      <div className="g-ends foot"><span>{g.to}</span></div>
      {!done && (
        <>
          <div className="g-pool">{start.filter((v) => !placed.includes(v)).map((v) => <button key={v} className="btn" onClick={() => setPlaced([...placed, v])}>{g.items[v][0]}</button>)}</div>
          <div className="g-bar">
            <button className="btn primary" disabled={placed.length !== n} onClick={check}>Check the order</button>
            <span role="status">{tries > 0 && `The first ${locked} ${locked === 1 ? 'is' : 'are'} right. ${Math.max(0, 3 - tries)} more ${3 - tries === 1 ? 'try' : 'tries'} for a win.`}</span>
          </div>
        </>
      )}
    </>
  )
}

function Truth({ g, end }: P<TruthGame>) {
  const items = useMemo(() => mix(g.items), [g])
  const [marks, setMarks] = useState<boolean[]>([])
  const [ans, setAns] = useState<boolean>()
  const i = marks.length
  const it = items[i]
  if (!it) return <Dots n={items.length} marks={marks} />
  const right = ans === it[1]
  const next = () => {
    const all = [...marks, right]
    setMarks(all)
    setAns(undefined)
    if (all.length === items.length) end(all.filter(Boolean).length, all.length, all.filter(Boolean).length >= all.length * 0.75)
  }
  return (
    <>
      <Dots n={items.length} marks={marks} />
      <div className={'g-claim' + (ans === undefined ? '' : right ? ' ok' : ' no')} key={i}>{it[0]}</div>
      {ans === undefined ? (
        <div className="g-two">
          <button className="btn lg" onClick={() => setAns(true)}><Icon name="check" size={15} /> {g.id === 'truth-safe' ? 'Sensible' : 'True'}</button>
          <button className="btn lg" onClick={() => setAns(false)}><Icon name="cross" size={15} /> {g.id === 'truth-safe' ? 'Risky' : 'Trap'}</button>
        </div>
      ) : (
        <>
          <Says ok={right}><b>{right ? 'Right.' : 'Caught.'}</b> {it[2]}</Says>
          <button className="btn primary" autoFocus onClick={next}>{i + 1 === items.length ? 'See your score' : 'Next'}</button>
        </>
      )}
    </>
  )
}

const nice = (x: number) => (x >= 1e6 ? `${+(x / 1e6).toPrecision(3)} million` : x >= 1000 ? Math.round(+x.toPrecision(3)).toLocaleString('en') : String(+x.toPrecision(x < 10 ? 2 : 3)))
function Guess({ g, end }: P<GuessGame>) {
  const [marks, setMarks] = useState<boolean[]>([])
  const [pos, setPos] = useState(0.5)
  const [set, setSet] = useState(false)
  const i = marks.length
  const it = g.items[i]
  if (!it) return <Dots n={g.items.length} marks={marks} />
  const [q, answer, unit, min, max, why] = it
  const value = min * (max / min) ** pos
  const at = Math.log(answer / min) / Math.log(max / min)
  const off = Math.max(value / answer, answer / value)
  const near = off <= 2.001
  const next = () => {
    const all = [...marks, near]
    setMarks(all)
    setSet(false)
    setPos(0.5)
    if (all.length === g.items.length) end(all.filter(Boolean).length, all.length, all.filter(Boolean).length >= all.length * 0.6)
  }
  return (
    <>
      <Dots n={g.items.length} marks={marks} />
      <h4 className="g-q">{q}</h4>
      <div className="g-guess">
        <output>{nice(value)} {unit}</output>
        <div className="g-track">
          <input type="range" min={0} max={1000} value={Math.round(pos * 1000)} disabled={set} aria-label="Your guess" aria-valuetext={`${nice(value)} ${unit}`} onChange={(e) => setPos(+e.target.value / 1000)} style={{ ['--fill' as string]: `${pos * 100}%`, ['--c' as string]: 'var(--ink)' }} />
          {set && <i style={{ left: `${at * 100}%` }} />}
        </div>
        <div className="g-ends"><span>{nice(min)}</span><span>{nice(max)}</span></div>
      </div>
      {!set ? <button className="btn primary" onClick={() => setSet(true)}>That is my guess</button> : (
        <>
          <Says ok={near}><b>{off < 1.15 ? 'Spot on.' : near ? 'Close enough.' : `Out by a factor of ${nice(off)}.`}</b> The answer is {nice(answer)} {unit}. {why}</Says>
          <button className="btn primary" autoFocus onClick={next}>{i + 1 === g.items.length ? 'See your score' : 'Next'}</button>
        </>
      )}
    </>
  )
}

function Decode({ g, end }: P<DecodeGame>) {
  const parts = useMemo(() => g.text.split(/\[([^\]]+)\]/), [g])
  const [k, setK] = useState(0)
  const [slips, setSlips] = useState(0)
  const [bad, setBad] = useState<string[]>([])
  const n = g.items.length
  const opts = useMemo(() => (k < n ? mix(g.items[k]) : []), [g, k, n])
  const pick = (o: string) => {
    if (o !== g.items[k][0]) return setBad([...bad, o]), setSlips(slips + 1)
    setBad([])
    setK(k + 1)
    if (k + 1 === n) end(Math.max(0, n - slips), n, slips <= 2)
  }
  return (
    <>
      <p className="g-text">
        {parts.map((t, i) => {
          if (i % 2 === 0) return t
          const j = (i - 1) / 2
          return j < k ? <mark key={i} className="ok"><s>{t}</s> {g.items[j][0]}</mark> : <mark key={i} className={j === k ? 'now' : ''}>{t}</mark>
        })}
      </p>
      {k < n && (
        <div className="g-opts">
          <span className="field-label">In plain words, “{parts[k * 2 + 1]}” means:</span>
          {opts.map((o) => <button key={o} className={'btn' + (bad.includes(o) ? ' wrong' : '')} disabled={bad.includes(o)} onClick={() => pick(o)}>{o}</button>)}
        </div>
      )}
    </>
  )
}

function Fix({ g, end }: P<FixGame>) {
  const [k, setK] = useState(0)
  const [slips, setSlips] = useState(0)
  const [tried, setTried] = useState<string[]>([])
  const step = g.steps[k]
  const opts = useMemo(() => (step ? mix(step.options) : []), [step])
  const last = step?.options.find((o) => o[0] === tried[tried.length - 1])
  return (
    <>
      <p className="g-story">{g.story}</p>
      <Dots n={g.steps.length} marks={Array(k).fill(true)} />
      {step && (
        <>
          <h4 className="g-q">{step.see}</h4>
          <div className="g-opts">
            {opts.map(([t, ok]) => (
              <button key={t} className={'btn' + (tried.includes(t) ? (ok ? ' right' : ' wrong') : '')} disabled={tried.includes(t) || !!last?.[1]} onClick={() => (setTried([...tried, t]), !ok && setSlips(slips + 1))}>{t}</button>
            ))}
          </div>
          {last && <Says ok={last[1]}><b>{last[1] ? 'Yes.' : 'No.'}</b> {last[2]}</Says>}
          {last?.[1] && (
            <button className="btn primary" autoFocus onClick={() => (setK(k + 1), setTried([]), k + 1 === g.steps.length && end(Math.max(0, g.steps.length - slips), g.steps.length, slips <= 1))}>
              {k + 1 === g.steps.length ? 'Close the case' : 'Next'}
            </button>
          )}
        </>
      )}
    </>
  )
}

function GatesGame({ end }: { end: End }) {
  const [lvl, setLvl] = useState(0)
  const [s, setS] = useState<Gate[]>(FRESH)
  const out = circuit(s)
  const [name, want] = TABLES[lvl]
  const ok = out.every((v, i) => v === want[i])
  const box = (i: number, x: number, y: number) => (
    <g role="button" tabIndex={0} aria-label={`Gate ${i + 1}: ${s[i]}. Change it`} onClick={() => turn(i)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), turn(i))}>
      <rect x={x} y={y} width="86" height="44" rx="14" fill="var(--paper-3)" stroke="var(--cb)" strokeWidth="1.5" />
      <text x={x + 43} y={y + 27} textAnchor="middle" fill="var(--ink)" fontSize="15" fontWeight="600">{s[i]}</text>
    </g>
  )
  const turn = (i: number) => setS(s.map((v, k) => (k === i ? KIT[(KIT.indexOf(v) + 1) % KIT.length] : v)))
  return (
    <>
      <Dots n={TABLES.length} marks={Array(lvl).fill(true)} />
      <h4 className="g-q">Make the output on when: {name.toLowerCase()}</h4>
      <div className="g-circuit">
        <svg viewBox="0 0 380 190" width="100%" role="group" aria-label="A circuit with three gates">
          <path d="M34 48 H90 M34 142 H90 M52 48 V130 H90 M66 142 V60 H90 M176 54 H214 V84 H240 M176 136 H214 V106 H240 M326 95 H352" stroke="var(--ink-3)" strokeWidth="2" fill="none" />
          {[['A', 48], ['B', 142]].map(([t, y]) => <text key={t} x="16" y={+y + 5} fill="var(--ink)" fontSize="16" fontWeight="600">{t}</text>)}
          <circle cx="52" cy="48" r="3.5" fill="var(--ink-3)" /><circle cx="66" cy="142" r="3.5" fill="var(--ink-3)" />
          {box(0, 90, 32)}{box(1, 90, 114)}{box(2, 240, 73)}
          <circle cx="360" cy="95" r="9" fill={ok ? 'var(--cd)' : 'none'} stroke={ok ? 'var(--cd)' : 'var(--ink-3)'} strokeWidth="2" />
        </svg>
        <table>
          <thead><tr><th>A</th><th>B</th><th>Wanted</th><th>Yours</th></tr></thead>
          <tbody>{PAIRS.map(([a, b], i) => <tr key={i} className={out[i] === want[i] ? 'ok' : 'no'}><td>{a}</td><td>{b}</td><td>{want[i]}</td><td>{out[i]}</td></tr>)}</tbody>
        </table>
      </div>
      <div className="g-bar">
        {ok ? <button className="btn primary" onClick={() => (lvl + 1 === TABLES.length ? end(TABLES.length, TABLES.length, true) : (setLvl(lvl + 1), setS(FRESH), chime('ok')))}>{lvl + 1 === TABLES.length ? 'Finish' : 'Next table'}</button> : <span>Click a gate to swap it. Wires A and B both reach the first two gates.</span>}
        {ok && <span role="status">Every row matches.</span>}
      </div>
    </>
  )
}

function BitsGame({ end }: { end: End }) {
  const goals = useMemo(() => [3, 10, 6 + 8 * Math.ceil(Math.random() * 5), 65 + Math.floor(Math.random() * 26), 100 + Math.floor(Math.random() * 27), 130 + Math.floor(Math.random() * 120)], [])
  const [on, setOn] = useState(false)
  const [k, setK] = useState(0)
  const [b, setB] = useState(bitsOf(0))
  const [over, setOver] = useState(false)
  const left = useClock(90, on && !over, () => (setOver(true), end(k, 6, false)))
  const flip = (i: number) => {
    const next = b.map((v, j) => (j === i ? 1 - v : v))
    setB(next)
    if (fromBits(next) !== goals[k]) return
    chime('ok')
    setK(k + 1)
    setB(bitsOf(0))
    if (k + 1 === goals.length) (setOver(true), end(6, 6, true))
  }
  return (
    <>
      <div className="g-bar">
        {!on ? <button className="btn primary" onClick={() => setOn(true)}>Start the clock</button> : <span className="g-goal">Make <b>{over ? goals[Math.min(k, 5)] : goals[k]}</b></span>}
        <b>{k} of 6</b><Clock left={left} />
      </div>
      <Switches b={b} onFlip={on && !over ? flip : undefined} />
      <p className="fineprint">Your switches add up to {fromBits(b)}.</p>
    </>
  )
}
/** Eight switches with their place values. Also used by the lesson on bits. */
export const Switches = ({ b, onFlip }: { b: number[]; onFlip?: (i: number) => void }) => (
  <div className="switches">
    {b.map((v, i) => (
      <button key={i} role="switch" aria-checked={!!v} aria-label={`Switch worth ${2 ** (b.length - 1 - i)}`} disabled={!onFlip} onClick={() => onFlip?.(i)}>
        <small>{2 ** (b.length - 1 - i)}</small><i /><b>{v}</b>
      </button>
    ))}
  </div>
)

const VIEWS = { name: Name, match: Match, groups: Groups, order: Order, truth: Truth, guess: Guess, decode: Decode, fix: Fix, gates: GatesGame, bits: BitsGame } as unknown as Record<Game['kind'], (p: P<Game>) => ReactNode>

/** One quiz, inside a lesson or on its own. In a lesson, winning it is one of the lesson's checks. */
export function Quiz({ id, onEnd }: { id: string; onEnd?: () => void }) {
  const g = gameById[id]
  const { id: lesson } = useContext(LessonCtx)
  const inLesson = lesson !== 'lab'
  if (inLesson) registerCheck(lesson, 'game')
  const passed = useProgress((p) => inLesson && (p.passed[lesson] ?? []).includes('game'))
  const best = useProgress((p) => p.games[id])
  const [round, setRound] = useState(0)
  const [res, setRes] = useState<{ score: number; of: number; won: boolean }>()
  const View = VIEWS[g.kind]
  const end: End = (score, of, won) => {
    setRes({ score, of, won })
    // In a lesson the win already counts as an answered check, so the daily goal must not count it twice.
    if (inLesson && won && !passed) progress.pass(lesson, 'game')
    else progress.game(id, score, of, won)
    if (won) (chime('done'), score === of && celebrate())
    onEnd?.()
  }
  return (
    <div className={'check quizbox' + (passed || res?.won ? ' correct' : '')} data-kind={g.kind}>
      <div className="check-head">
        <span className="eyebrow">{KINDS[g.kind].name}</span>
        {(passed || best?.won) && <span className="badge ok"><Icon name="check" size={12} /> Won</span>}
      </div>
      <div className="prompt">{g.title}</div>
      <p className="g-how">{g.line} {KINDS[g.kind].how}</p>
      <View key={round} g={g} end={end} />
      {res && (
        <div className="g-end" role="status">
          <b>{res.won ? (res.score === res.of ? 'Perfect.' : 'You won.') : 'Not this time.'}</b>
          <span>{res.score} of {res.of}{best && best.best > res.score ? `. Your best is ${best.best}` : ''}.</span>
          <button className="btn" onClick={() => (setRes(undefined), setRound(round + 1))}><Icon name="reset" size={13} /> Play again</button>
        </div>
      )}
    </div>
  )
}
