import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { agentRuns, chain } from '../math/computer'
import { Readout, Slider, Toggle } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, Flow, guide } from '../ui/guide'

function RunsFig() {
  const [st, set] = usePersistent('agents-fig1', { p: 95, n: 20, retry: false })
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const runs = agentRuns(st.p / 100, st.n, st.retry)
  const ok = runs.filter((x) => !x).length
  return (
    <Figure no="1" title="One hundred agents, the same job"
      side={<><Slider tex={false} label="Each step goes right (%)" value={st.p} min={70} max={100} step={0.5} digits={1} onChange={(p) => put({ p })} /><Slider tex={false} label="Steps in the job" value={st.n} min={1} max={50} step={1} digits={0} onChange={(n) => put({ n })} /><Toggle checked={st.retry} onChange={(retry) => put({ retry })}>Check each step, and retry once if it failed</Toggle><Readout rows={[['Finished without a mistake', `${ok} of 100`], ['Expected', `${(100 * chain(st.p / 100, st.n, st.retry)).toFixed(1)}%`]]} /></>}>
      <Cells n={100} cols={20} text={(i) => runs[i] || ''} label={`${ok} of 100 finished`} of={(i) => (runs[i] ? 'no' : 'ok')} />
      <p className="hint"><span className="c-d">Green</span> agents finished. <span className="c-a">Red</span> ones show the step where the first mistake happened.</p>
    </Figure>
  )
}
const LOOP = [['Goal', 'You ask: “Will I need an umbrella in Oslo tomorrow?”'], ['Think', 'The model writes: I need the forecast. I have a weather tool.'], ['Act', 'It writes a request: weather(city = "Oslo", day = "tomorrow"). The app runs it. The model itself cannot.'], ['Look', 'The result is added to its context: “rain, 80%, 6 degrees”.'], ['Done?', 'Enough to answer? Yes, so it replies: “Yes, take one.” If not, it goes back to Think.']]
function LoopFig() {
  const [at, setAt] = useState(0)
  return (
    <Figure no="2" title="The loop inside every agent" foot={<button className="btn primary" onClick={() => setAt((at + 1) % 5)}>{at === 4 ? 'Go round again' : 'Next step'}</button>}>
      <Flow label="Agent loop" steps={LOOP.map(([t]) => ({ t }))} at={at} onPick={setAt} />
      <p className="hint" role="status">{LOOP[at][1]}</p>
    </Figure>
  )
}
export const Lab = () => <><RunsFig /><LoopFig /></>
export default function Agents() {
  return guide({
    q: <p>A chatbot gives you text. An agent books the trip. What changed, and why do agents so often fail halfway?</p>,
    idea: <><p>A model can only write text. But an app can agree that when the model writes a certain kind of request, the app will run a real program and paste the result back. That is <Term t="tooluse">tool use</Term>.</p><p>Put that in a loop and you have an <Term t="agent">agent</Term>: think, act, look at the result, repeat until done. It is the same model as before. What is new is that its words now cause things to happen.</p></>,
    predict: { prompt: <p>An agent gets each step right 95% of the time. A job has 20 steps. How often does it finish without a mistake?</p>, options: ['About 95% of the time', 'About 75% of the time', 'About 36% of the time'], answer: 2, why: 'Every step has to go right. 0.95 multiplied by itself 20 times is about 0.36.', reveal: 'Look at the grid, then turn on checking and see what one retry for each step does.' },
    fig: <RunsFig />,
    how: ['Small errors multiply', <><MB>{'\\text{success} = \\cb{p}^{\\,\\ca{n}}'}</MB><p>Here p is the chance that one step goes right and n is the number of steps. Now let the agent check each step and try once more if it failed. A step goes wrong only if both tries do:</p><MB>{'\\text{success} = \\left(1 - (1 - \\cb{p})^2\\right)^{\\ca{n}}'}</MB><p>The figure assumes the check always notices a mistake. That is the hard part in practice. Code with tests can be checked. “Is this email polite?” is harder.</p></>],
    worked: <><MB>{'0.95^{20} \\approx 0.36, \\qquad (1 - 0.05^2)^{20} = 0.9975^{20} \\approx 0.95'}</MB><p>One reliable check for each step turns a job that usually fails into one that usually works.</p></>,
    more: ['Inside the loop', <><LoopFig /><p>Tools are described to the model in plain text: a name, what it does and what it needs. <Term t="mcp">MCP</Term> is an open standard for those descriptions, so that one tool can work with many apps.</p></>],
    aiTitle: 'Working with agents',
    ai: <><p><strong>Give jobs that can be checked.</strong> Tests that pass, totals that match, links that open. Agents do well in programming partly because code can be run.</p><p><strong>Keep the steps short.</strong> Ask for a plan first, approve it, then let it work in stages.</p><p><strong>Put a person before anything you cannot undo.</strong> Sending, paying, deleting and publishing should wait for your yes.</p></>,
    mistakes: ['Judging an agent by one good demo. Run the same job ten times.', 'Giving it every tool and every password to be helpful. Each one is something that can go wrong.', 'Assuming that it knows it failed. It may report success because the text of a success comes easily.'],
    mcq: { prompt: <p>You want an agent to tidy 5,000 files. Which setup is safest?</p>, choices: [{ t: 'It works on a copy and shows a list of changes first', ok: true, why: 'You can check the plan, and any mistake can be undone.' }, { t: 'It works on the originals and reports when finished', why: 'A mistake in step 12 would be repeated thousands of times before you saw it.' }, { t: 'It works on the originals but is told to be careful', why: 'Being told to be careful does not make a step reliable or reversible.' }, { t: 'It works on the originals with the newest model', why: 'A better model fails less often. With 5,000 files, less often still happens.' }] },
    num: { prompt: <p>Each step works 90% of the time. What percentage of 5-step jobs finish without a mistake?</p>, answer: 59.049, tol: 0.01, unit: '%', hint: '0.9 × 0.9 × 0.9 × 0.9 × 0.9.', solution: '0.9⁵ = 0.59, so about 59%.' },
    game: 'decode-agents',
    leads: <p>Companies say that their model or agent is the best. Learn to read those claims, and to protect yourself when an agent reads something nasty.</p>,
  })
}
