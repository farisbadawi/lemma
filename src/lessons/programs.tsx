import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { compile, runCode, type Code } from '../math/computer'
import { PlayBar, Readout, useLoop } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { guide } from '../ui/guide'

const say = ({ op, n }: Code) => (op === 'PUSH' ? `Put ${n} on the pile` : { '+': 'Add the top two', '-': 'Subtract the top from the one below', '*': 'Multiply the top two', '/': 'Divide the one below by the top' }[op])
function CompileFig() {
  const [st, set] = usePersistent('programs-fig1', { src: '(2 + 3) * 4' })
  const [k, setK] = useState(0)
  const [play, setPlay] = useState(false)
  let code: Code[] = []
  let bad = ''
  try { code = compile(st.src) } catch (e) { bad = (e as Error).message }
  const piles = runCode(code)
  const pile = k ? (piles[k - 1] ?? []) : []
  const write = (src: string) => (set({ src }), setK(0), setPlay(false))
  useLoop(() => setK((v) => { if (v + 1 >= code.length) setPlay(false); return Math.min(code.length, v + 1) }), play, 1.6)
  return (
    <Figure no="1" title="From a line of code to steps"
      side={<><label className="srcline"><span>Your line of code</span><input value={st.src} maxLength={40} spellCheck={false} onChange={(e) => write(e.target.value)} /></label><Readout rows={[['Instructions made', code.length], ['Tallest pile needed', Math.max(0, ...piles.map((p) => p.length))], ['Result', bad ? 'none' : k === code.length ? String(+(pile[0] ?? 0).toPrecision(6)) : 'not finished']]} /></>}
      foot={<><PlayBar playing={play} onPlay={() => (k >= code.length && setK(0), setPlay(!play && !bad))} onStep={() => setK(Math.min(code.length, k + 1))} onReset={() => (setK(0), setPlay(false))} counter={`${k} of ${code.length}`} />{['2 + 3 * 4', '(2 + 3) * 4', '100 / (7 - 2) + 1'].map((s) => <button key={s} className="btn ghost" onClick={() => write(s)}>{s}</button>)}</>}>
      {bad ? <p className="hint" role="status"><b className="c-a">This line cannot be compiled.</b> {bad}.</p> : (
        <div className="cpu">
          <ol className="prog">{code.map((c, i) => <li key={i} className={i === k - 1 ? 'on' : i < k ? 'past' : ''}>{say(c)}</li>)}</ol>
          <div className="pile" aria-label={`The pile, from the bottom: ${pile.join(', ') || 'empty'}`}><small>The pile</small>{[...pile].reverse().map((v, i) => <b key={pile.length - i}>{+v.toPrecision(5)}</b>)}<u /></div>
        </div>
      )}
    </Figure>
  )
}
export const Lab = CompileFig
export default function Programs() {
  return guide({
    q: <p>You write words like “print” and “if”. The processor only knows add, copy and jump. Who does the translating?</p>,
    idea: <><p>A <Term t="program">program</Term> is a list of orders. People write it in a language they can read, such as Python. The processor needs its own numbered orders, called <Term t="machinecode">machine code</Term>. So something must translate.</p><p>A <Term t="compiler">compiler</Term> translates the whole text before it runs, like a translated book. An <Term t="interpreter">interpreter</Term> reads your code and carries it out as it goes, like a live interpreter at a meeting. The translators are programs too.</p></>,
    predict: { prompt: <p>The line 2 + 3 * 4 is turned into steps. Which sum is done first?</p>, options: ['2 + 3, because it comes first', '3 * 4, because × goes before +'], answer: 1, why: 'The translator knows the rules for order and writes them into the steps. The processor just follows the list and never sees the original line.', reveal: 'Compile 2 + 3 * 4 and then (2 + 3) * 4. The brackets vanish, but the order of the steps changes.' },
    fig: <CompileFig />,
    how: ['A pile is all it takes', <><p>This small machine uses a pile, which programmers call a stack. Numbers go on top. Each operation takes the top two off and puts the result back.</p><MB>{'(\\cb{2} + \\cb{3}) \\times \\ca{4} \\;\\to\\; \\cb{2}\\;\\; \\cb{3}\\;\\; +\\;\\; \\ca{4}\\;\\; \\times'}</MB><p>Read it left to right: put 2, put 3, add them, put 4, multiply. No brackets are needed. Python does the same thing inside. It turns your code into simple stack instructions called bytecode, and you can see them with its <em>dis</em> tool.</p></>],
    worked: <><p>Follow the pile for (2 + 3) × 4:</p><MB>{'[2] \\to [2, 3] \\to [5] \\to [5, 4] \\to [20]'}</MB></>,
    ai: <><p><strong>Most AI is written in Python, which is slow.</strong> That is fine, because Python only gives the orders. The heavy work runs in fast compiled code on the graphics chip.</p><p><strong>A model file is not a program.</strong> It is a list of numbers. A separate, fairly short program reads those numbers and does the multiplying.</p><p><strong>AI can write code because code is text.</strong> It still has to be run and tested, because text that looks right can do the wrong thing.</p></>,
    mistakes: ['Thinking that a computer understands what you meant. It does what the line says, including the typing mistake.', 'Believing a program is a different kind of thing from data. Both are bytes in memory. A program is data that gets run.', 'Mixing up errors. If the line cannot be translated, nothing runs. If the logic is wrong, it runs and gives a wrong answer, which is harder to notice.'],
    mcq: { prompt: <p>You download a program made for one family of processors, and it will not start on another. Why?</p>, choices: [{ t: 'Its instructions are numbered for a different processor', ok: true, why: 'Machine code is specific to a family of chips. The maker must compile it again for yours.' }, { t: 'The other processor has a slower clock than it needs', why: 'A slower chip would run it slowly, not refuse to start.' }, { t: 'The other processor cannot do the same arithmetic', why: 'Almost any processor can compute the same things. The instructions are just written differently.' }, { t: 'The file was damaged on the way to your computer', why: 'It is intact. It is simply written for a different machine.' }] },
    num: { prompt: <p>How many instructions does 2 + 3 * 4 become on this machine?</p>, answer: 5, tol: 0, hint: 'One for each number and one for each operation.', solution: 'Three numbers and two operations make 5: put 2, put 3, put 4, multiply, add.' },
    game: 'truth-software',
    leads: <p>Your computer runs dozens of programs at once, all wanting the processor and memory. Something has to keep the peace.</p>,
  })
}
