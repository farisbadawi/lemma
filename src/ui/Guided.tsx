import { useState } from 'react'
import { Link } from 'react-router-dom'
import { investigate, type Problem } from '../content/depth'
import { byId } from '../content/curriculum'
import { isAnswer } from '../lib/grade'
import { NO_PROOF } from '../lib/mastery'
import { Icon } from './controls'
import { Section } from './lesson'
import { Proof } from './Proof'

function Step({ problem: [question, answer, reason], name }: { problem: Problem; name: string }) {
  const [v, set] = useState('')
  const [state, mark] = useState<'correct' | 'miss' | 'shown'>()
  const check = () => {
    if (v.trim()) mark(isAnswer(Number(v), answer) ? 'correct' : 'miss')
  }
  const solved = state === 'correct' || state === 'shown'
  return (
    <div className={'check practice' + (state === 'correct' ? ' correct' : '')}>
      <div className="check-head">
        <span className="eyebrow">{name}</span>
        {state === 'correct' && <span className="badge ok">Solved</span>}
      </div>
      <div className="prompt">{question}</div>
      {!solved && (
        <div className="numrow">
          <input
            type="number"
            step="any"
            aria-label={name}
            placeholder="To 3 decimals"
            value={v}
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') check()
            }}
          />
          <button type="button" className="btn" disabled={!v.trim()} onClick={check}>
            Check
          </button>
          <button type="button" className="btn ghost" onClick={() => mark('shown')}>
            Show me how
          </button>
        </div>
      )}
      {state && (
        <div className={'feedback ' + (state === 'miss' ? 'no' : 'ok')} role="status">
          <b>{state === 'correct' ? 'Correct.' : state === 'shown' ? 'Solution.' : 'Not yet.'}</b> {solved && <>The answer is {Number(answer.toFixed(3))}. </>}
          {reason}
        </div>
      )}
    </div>
  )
}

export function Guided({ id }: { id: string }) {
  const [seed, change] = useState(() => Math.floor(Math.random() * 56))
  const [title, first, last] = investigate(id, seed)
  const prereqs = byId[id].prereqs
  return (
    <Section id="guided-practice" no="+" title="Go deeper">
      {!NO_PROOF.has(byId[id].track) && <Proof id={id} />}
      <div className="guided-head">
        <h3>{title}</h3>
        <button className="btn ghost" onClick={() => change((seed + 9) % 56)}>
          <Icon name="shuffle" size={14} /> New numbers
        </button>
      </div>
      <p>Two linked questions. The second reuses the idea from the first. These attempts are for practice and do not change your review scores.</p>
      <div key={seed}>
        <Step name="Build the idea" problem={first} />
        <Step name="Apply it" problem={last} />
      </div>
      <div className="chips guided-links">
        <Link className="chip" to="/study">
          Mixed practice
        </Link>
        {prereqs.length > 0 && <span className="field-label">Need a refresher?</span>}
        {prereqs.map((key) => (
          <Link key={key} className="chip" to={'/learn/' + key}>
            {byId[key].title}
          </Link>
        ))}
      </div>
    </Section>
  )
}
