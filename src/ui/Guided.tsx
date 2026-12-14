import { useState } from 'react'
import { investigate, type Problem } from '../content/depth'
import { Proof } from './Proof'
import { Section } from './lesson'
import { byId } from '../content/curriculum'
import { Link } from 'react-router-dom'

function Step({ problem: [question, answer, reason], name }: { problem: Problem; name: string }) {
  const [v, set] = useState('')
  const [state, mark] = useState<'correct' | 'miss' | 'shown'>()
  const check = () => {
    if (v.trim()) mark(Math.abs(Number(v) - answer) < 0.00051 ? 'correct' : 'miss')
  }
  const solved = state === 'correct' || state === 'shown'
  return (
    <div className="studybox">
      <span className="eyebrow">{name}</span>
      <p>{question}</p>
      {!solved && (
        <div className="studyrow">
          <input
            type="number"
            step="any"
            aria-label={name}
            placeholder="Round to 3 decimals"
            value={v}
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') check()
            }}
          />
          <button type="button" className="btn primary" disabled={!v.trim()} onClick={check}>
            Check step
          </button>
          <button className="btn ghost" onClick={() => mark('shown')}>
            Walk me through it
          </button>
        </div>
      )}
      {state && (
        <div role="status">
          <b>{solved ? (state === 'correct' ? 'Correct' : 'Solution') + ' · ' + Number(answer.toFixed(3)) : 'Try this step'}</b>
          <p>{reason}</p>
        </div>
      )}
    </div>
  )
}
export function Guided({ id }: { id: string }) {
  const [seed, change] = useState(() => Math.floor(Math.random() * 56))
  const [title, first, last] = investigate(id, seed)
  return (
    <Section id="guided-practice" no="+" title="Go deeper">
      <Proof id={id} />
      <h3>{title}</h3>
      <p>Work through both questions. Explain what carries over to the second problem. These guided attempts leave independent review scores unchanged.</p>
      <div key={seed}>
        <Step name="Build the idea" problem={first} />
        <Step name="Apply it" problem={last} />
      </div>
      <div className="studyrow">
        <button className="btn" onClick={() => change((seed + 9) % 56)}>
          Change the numbers
        </button>
        <Link to="/study">Mixed practice</Link>
      </div>
      {byId[id].prereqs.length > 0 && (
        <p>
          Need a refresher?{' '}
          {byId[id].prereqs.map((key) => (
            <Link key={key} to={'/learn/' + key}>
              {byId[key].title} ·{' '}
            </Link>
          ))}
        </p>
      )}
    </Section>
  )
}
