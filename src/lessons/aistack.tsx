import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { mulberry32 } from '../math/prob'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { HBars, big, guide, span } from '../ui/guide'

const LAYERS = [
  { t: 'Your Python', s: 'one line', code: 'c = a @ b', d: 'You say what you want: multiply two tables of numbers. You do not say how.' },
  { t: 'PyTorch', s: 'chooses', code: 'shapes match?  same device?  which number type?\nremember this step, so gradients can be worked out later', d: 'The library checks the shapes, notes the step for backpropagation, and picks a routine that suits the chip.' },
  { t: 'CUDA library', s: 'splits up', code: 'cut the tables into tiles that fit in fast memory\nstart one kernel over all the tiles', d: 'NVIDIA’s tuned matrix routine divides the job into pieces. A kernel is the small program that every worker will run.' },
  { t: 'Driver', s: 'hands over', code: 'queue: kernel 17, data at address 0x7f…, 16,384 threads', d: 'Part of the operating system’s world. It puts the work in the card’s queue. Python does not wait. It carries on until it needs the answer.' },
  { t: 'GPU cores', s: 'calculate', code: 'total = total + a[i][k] * b[k][j]', d: 'Thousands of workers run the same line on different numbers. Each one multiplies and adds.' },
  { t: 'Transistors', s: 'switch', code: '1 AND 0 = 0      1 XOR 1 = 0      carry the 1', d: 'Each multiplication is an array of adders, and each adder is a few gates.' },
]
function StackFig() {
  const [at, setAt] = useState(0)
  return (
    <Figure no="1" title="Under one line of Python">
      <div className="stack">
        <ol>{LAYERS.map((l, i) => <li key={l.t}><button aria-pressed={i === at} onClick={() => setAt(i)}><b>{l.t}</b><small>{l.s}</small></button></li>)}</ol>
        <div className="stackview" role="status"><pre className="code">{LAYERS[at].code}</pre><p>{LAYERS[at].d}</p></div>
      </div>
    </Figure>
  )
}
/** Multiply two n by n tables in JavaScript, here on the reader’s device, and return sums per second. */
function measure(n = 220) {
  const r = mulberry32(1)
  const [a, b, c] = [0, 1, 2].map((k) => Float32Array.from({ length: n * n }, () => (k < 2 ? r() : 0)))
  const go = () => { for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const x = a[i * n + k]; for (let j = 0; j < n; j++) c[i * n + j] += x * b[k * n + j] } }
  go()
  let runs = 0
  const t = performance.now()
  while (performance.now() - t < 120) (go(), runs++)
  return (2 * n ** 3 * runs) / ((performance.now() - t) / 1000)
}
function TimeFig() {
  const [st, set] = usePersistent('aistack-fig2', { n: 4096, mine: 0 })
  const work = 2 * st.n ** 3
  const rows = [{ l: 'A plain Python loop', r: 2e7, c: 'var(--ca)' }, ...(st.mine ? [{ l: 'This page, on your device', r: st.mine, c: 'var(--cc)' }] : []), { l: 'An H100, at 40% of its peak', r: 4e14, c: 'var(--cd)' }]
  return (
    <Figure no="2" title="The same sum at three speeds" side={<><Slider tex={false} label="Size of each table" log value={st.n} min={64} max={65536} digits={0} onChange={(n) => set((s) => ({ ...s, n: Math.round(n) }))} /><button className="btn primary" onClick={() => set((s) => ({ ...s, mine: measure() }))}>{st.mine ? 'Time my device again' : 'Time my device'}</button><Readout rows={[['Sums needed', big(work)], ['Your device', st.mine ? `${big(st.mine)} a second` : 'not timed yet']]} /></>}>
      <HBars label="Time for one multiplication" log={[1e-5, 1e13]} rows={rows.map((x) => { const ms = (work / x.r) * 1000; return { l: x.l, v: ms, c: x.c, t: span(ms) } })} />
      <p className="hint">Each step to the right is ten times longer. The Python speed is a round figure, about 20 million sums a second. Yours is measured on one core, here and now.</p>
    </Figure>
  )
}
export const Lab = () => <><StackFig /><TimeFig /></>
export default function AiStack() {
  return guide({
    q: <p>An AI researcher types one short line of Python. How does it end up as billions of sums on a chip?</p>,
    idea: <><p>Nobody writes orders for each of a GPU’s workers by hand. The work passes down through layers. Each one takes a request from above, fills in details, and passes a more exact request to the one below.</p><p>It is like ordering dinner. You name a dish. The waiter writes a ticket, the chef splits it into tasks, and the cooks each chop one thing. You never see the kitchen.</p></>,
    predict: { prompt: <p>Python is one of the slower languages. Why is most AI written in it anyway?</p>, options: ['Python does almost none of the arithmetic', 'AI does not need much speed', 'Python was made for GPUs'], answer: 0, why: 'Python only names the operation. Compiled routines on the GPU do the sums, and they take nearly all of the time.', reveal: 'Click down through the layers and find the one where the multiplying happens.' },
    fig: <StackFig />,
    how: ['What each layer buys you', <><p>To multiply two <em>n</em> by <em>n</em> tables, each of the n² results needs n multiplications and about n additions.</p><MB>{'\\text{sums} \\approx 2 \\times n^{3}'}</MB><p>The number of sums is the same at every speed. What the layers change is who does them. Time your own device below and compare it with a data centre chip.</p><TimeFig /></>],
    worked: <><p>Two 4,096 by 4,096 tables:</p><MB>{'2 \\times 4096^3 \\approx 1.37 \\times 10^{11} \\text{ sums}'}</MB><p>At 20 million a second a plain Python loop needs almost 2 hours. An H100 at 40% of its peak needs about a third of a millisecond.</p></>,
    ai: <><p><strong>The layers explain the error messages.</strong> “Shapes do not match” comes from <Term t="pytorch">PyTorch</Term>. “<Term t="cuda">CUDA</Term> out of memory” means the card is full. “Driver version is insufficient” means two layers are out of step.</p><p><strong>They also explain why NVIDIA is hard to replace.</strong> A rival needs a good chip and good versions of every layer above it.</p></>,
    mistakes: ['Writing a Python loop over the numbers in a table. Ask the library for the whole operation instead.', 'Reading the clock right after starting work on the GPU. Python has only queued it, so you would be timing the queue.', 'Forgetting to move the data to the card. If the tables are in ordinary memory, the GPU sits idle.'],
    mcq: { prompt: <p>Your model runs correctly but very slowly, and the graphics card shows 0% use. What is the likeliest cause?</p>, choices: [{ t: 'The model and data were never moved to the GPU', ok: true, why: 'Then PyTorch runs everything on the CPU. It works, only slowly.' }, { t: 'The Python code has too many comments in it', why: 'Comments are ignored when a program runs.' }, { t: 'The graphics card is too fast to be measured', why: 'Even a fast card shows some use while it works.' }, { t: 'The model has too few parameters to be useful', why: 'A small model would run quickly, not slowly.' }] },
    num: { prompt: <p>About how many sums does it take to multiply two 1,000 by 1,000 tables? Answer in billions.</p>, answer: 2, tol: 0.01, unit: 'billion', hint: '2 × n³ with n = 1,000.', solution: '2 × 1,000 × 1,000 × 1,000 = 2 billion.' },
    game: 'order-layers',
    leads: <p>You have now gone from a switch to a library call. What is left is the model itself: what it is, how it was made and how to use it well.</p>,
  })
}
