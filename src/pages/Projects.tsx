import { useState } from 'react'
import { Link } from 'react-router-dom'
import { usePersistent } from '../lib/store'
import { byId } from '../content/curriculum'
import { Icon } from '../ui/controls'
const projects = [
  {
    name: 'Fit a line',
    lesson: 'linear-regression',
    task: 'Predict time from distance with y = wx. Training pairs are (1, 2) and (2, 4). Choose a weight that makes both residuals zero. Check it on (3, 6).',
    label: 'Weight',
    options: [1, 2, 3],
    loss: (w: number) => ((2 - w) ** 2 + (4 - 2 * w) ** 2) / 2,
    test: (w: number) => (6 - 3 * w) ** 2,
    why: 'Each target is twice the input. The training loss is 2.5(w − 2)², so its minimum is at 2.',
    code: 'x = np.array([1., 2.])\ny = np.array([2., 4.])\nprint(np.mean((y - choice*x)**2), (6 - 3*choice)**2)',
  },
  {
    name: 'Tame an overfit model',
    lesson: 'regularization',
    task: 'A one-weight model predicts wx. Train on (1, 4) with squared loss plus λw². Validate on (2, 4). Choose λ using validation error, then evaluate once on the hidden test pair. Explain why a perfect training fit can lose.',
    label: 'Penalty λ',
    options: [0, 1, 3],
    loss: (l: number) => (4 - 4 / (1 + l)) ** 2,
    valid: (l: number) => (4 - 8 / (1 + l)) ** 2,
    test: (l: number) => (7 - 12 / (1 + l)) ** 2,
    why: 'Differentiate (4 − w)² + λw². Setting 2(w − 4) + 2λw = 0 gives w = 4/(1 + λ). At λ = 1 the slope is 2. Test pair (3, 7) gives (7 − 6)² = 1.',
    code: 'w = 4/(1 + choice)\nprint((4-w)**2, (4-2*w)**2, (7-3*w)**2)',
  },
  {
    name: 'Choose a decision threshold',
    lesson: 'metrics',
    task: 'Validation scores are 0.2, 0.4, 0.6, 0.8 with labels 0, 1, 0, 1. Predict positive at or above the threshold. A miss costs 4 and a false alarm costs 1. Minimize total cost and justify the tradeoff.',
    label: 'Threshold',
    options: [0.2, 0.4, 0.8],
    loss: (t: number) => cost(t, [0.2, 0.4, 0.6, 0.8]),
    test: (t: number) => cost(t, [0.1, 0.3, 0.5, 0.9]),
    why: 'At 0.4 the only error is one false alarm. At 0.8 a missed positive costs four. Test scores [0.1, 0.3, 0.5, 0.9] with the same labels yield one miss plus one false alarm at 0.4.',
    code: 'y = np.array([0,1,0,1])\nfor scores in [[.2,.4,.6,.8],[.1,.3,.5,.9]]:\n    pred = np.array(scores) >= choice\n    print(np.sum((pred != y)*(1+3*y)))',
  },
]
function cost(t: number, x: number[]) {
  return x.reduce((s, v, i) => s + (Number(v >= t) === i % 2 ? 0 : i % 2 ? 4 : 1), 0)
}
function Project({ project: p }: { project: (typeof projects)[number] }) {
  const [{ choice, note, done }, set, reset] = usePersistent('project-' + p.lesson, { choice: p.options[0], note: '', done: false })
  const [hint, show] = useState(false)
  const score = p.valid ?? p.loss
  const best = Math.min(...p.options.map(score))
  const code = 'import numpy as np\nchoice = ' + choice + '\n' + p.code
  const notebook = {
    nbformat: 4,
    nbformat_minor: 4,
    metadata: {},
    cells: [
      { cell_type: 'markdown', metadata: {}, source: [p.task] },
      { cell_type: 'code', execution_count: null, outputs: [], metadata: {}, source: [code] },
    ],
  }
  const n3 = (v: number) => String(+v.toFixed(3))
  const unit = p.lesson === 'metrics' ? 'cost' : 'MSE'
  return (
    <details className="studybox fold">
      <summary>
        <span>
          {p.name}
          <small>{byId[p.lesson].title}</small>
        </span>
        {done && <span className="badge ok">Done</span>}
        <span className="chev">
          <Icon name="chev" size={14} />
        </span>
      </summary>
      <p>{p.task}</p>
      <div className="chips" role="group" aria-label={p.label}>
        <span className="field-label">{p.label}</span>
        {p.options.map((v) => (
          <button
            key={v}
            disabled={done}
            aria-pressed={choice === v}
            className="chip"
            onClick={() => {
              set((s) => ({ ...s, choice: v }))
              show(false)
            }}
          >
            {v}
          </button>
        ))}
      </div>
      <div className="tiles">
        <div>
          <span>{p.lesson === 'metrics' ? 'Validation cost' : 'Training MSE'}</span>
          <b>{n3(p.loss(choice))}</b>
        </div>
        {p.valid && (
          <div>
            <span>Validation MSE</span>
            <b>{n3(p.valid(choice))}</b>
          </div>
        )}
        {done && (
          <div>
            <span>Test {unit}</span>
            <b>{n3(p.test(choice))}</b>
          </div>
        )}
      </div>
      <textarea aria-label="Project reasoning" placeholder="Why did you choose this value?" value={note} onChange={(e) => set((s) => ({ ...s, note: e.target.value }))} />
      {done ? (
        <>
          <div className="feedback ok">{p.why}</div>
          <pre>{code}</pre>
          <div className="studyrow">
            <a className="btn" href={'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(notebook))} download={p.lesson + '.ipynb'}>
              Download NumPy notebook
            </a>
            <button
              className="btn ghost"
              onClick={() => {
                reset()
                show(false)
              }}
            >
              Start over
            </button>
          </div>
        </>
      ) : (
        <div className="studyrow">
          <button disabled={!note.trim()} className="btn primary" onClick={() => (score(choice) === best ? set((s) => ({ ...s, done: true })) : show(true))}>
            Check my choice
          </button>
          {!note.trim() && <span className="muted">Write your reasoning first.</span>}
        </div>
      )}
      {hint && !done && <div className="feedback no">Another choice has lower {p.valid ? 'validation error' : 'loss'}. Compare all three.</div>}
      <Link className="tlink" to={'/learn/' + p.lesson}>
        Revisit the lesson <Icon name="arrow" size={14} />
      </Link>
    </details>
  )
}
export default function Projects() {
  return (
    <>
      <h2 className="study-sec">Projects</h2>
      <p className="study-sub">Small decisions with real consequences. Pick a value, write down why, then see how it holds up on data you have not seen.</p>
      {projects.map((p) => (
        <Project key={p.lesson} project={p} />
      ))}
    </>
  )
}
