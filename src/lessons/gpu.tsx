import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { CHIPS, jobTime } from '../math/computer'
import { PlayBar, Readout, Slider, useLoop } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, guide } from '../ui/guide'

const WORK = 1024
const N = 256
function RaceFig() {
  const [st, set] = usePersistent('gpu-fig1', { serial: 0 })
  const [t, setT] = useState(0)
  const [play, setPlay] = useState(false)
  const s = st.serial / 100
  const time = { cpu: jobTime(WORK, s, CHIPS.cpu.workers, CHIPS.cpu.speed), gpu: jobTime(WORK, s, CHIPS.gpu.workers, CHIPS.gpu.speed) }
  const end = Math.max(time.cpu, time.gpu)
  useLoop(() => setT((v) => { if (v + end / 90 >= end) setPlay(false); return Math.min(end, v + end / 90) }), play, 30)
  /** How much is finished at time t: the ordered part first, by one worker, then the shared part. */
  const done = (c: 'cpu' | 'gpu') => {
    const { workers, speed } = CHIPS[c]
    const first = (s * WORK) / speed
    return t >= time[c] - 1e-9 ? N : Math.floor(((t <= first ? t * speed : s * WORK + (t - first) * workers * speed) / WORK) * N)
  }
  const ratio = time.cpu / time.gpu
  return (
    <Figure no="1" title="The same 1,024 sums on two chips"
      side={<><Slider tex={false} label="Must be done in order (%)" value={st.serial} min={0} max={50} step={1} digits={0} onChange={(serial) => (set({ serial }), setT(0), setPlay(false))} hint="The share of sums that need the one before them." />
        <Readout rows={[['CPU time (8 fast workers)', `${time.cpu.toFixed(1)} ticks`], ['GPU time (512 slow workers)', `${time.gpu.toFixed(1)} ticks`], ['Winner', Math.abs(ratio - 1) < 0.02 ? 'A tie' : ratio > 1 ? `GPU, ${ratio.toFixed(1)} times faster` : `CPU, ${(1 / ratio).toFixed(1)} times faster`]]} /></>}
      foot={<PlayBar playing={play} onPlay={() => (t >= end && setT(0), setPlay(!play))} onReset={() => (setT(0), setPlay(false))} counter={`tick ${t.toFixed(0)}`} />}>
      <div className="duo">
        {(['cpu', 'gpu'] as const).map((c) => { const d = done(c); return <div key={c}><b>{c.toUpperCase()}</b><Cells n={N} cols={16} label={`${c}: ${Math.round((100 * d) / N)}% done`} of={(i) => (i < d ? (i < s * N ? 'ord' : 'ok') : '')} /><small>{Math.round((100 * d) / N)}% done</small></div> })}
      </div>
      <p className="hint"><span className="c-c">Gold</span> sums had to be done one after another. <span className="c-d">Green</span> ones were shared out.</p>
    </Figure>
  )
}
export const Lab = RaceFig
export default function Gpu() {
  return guide({
    q: <p>A graphics chip was built to draw games. Why did it become the machine that runs AI?</p>,
    idea: <><p>Imagine marking 1,000 exam papers. One brilliant professor is quick, but 500 students, each a bit slow, finish sooner. That works because no paper depends on another.</p><p>A CPU is a few professors. A <Term t="gpu">GPU</Term> is a stadium of students, all told to do the same step on different papers. That is called working in <Term t="parallel">parallel</Term>. Games need it to colour millions of pixels. Neural networks need it to multiply large tables of numbers.</p></>,
    predict: { prompt: <p>In this figure the GPU starts 16 times faster. How much of the job must be done in order before it loses to the CPU?</p>, options: ['About 4%', 'About 25%', 'About 50%'], answer: 0, why: 'While the ordered part runs, 511 of the 512 workers stand idle and the one that works is slow. Even a small ordered share uses up the whole advantage.', reveal: 'Move the slider from 0 to 5 and watch the winner change.' },
    fig: <RaceFig />,
    how: ['Why a small ordered part hurts so much', <><p>Split the job in two. The ordered share <em>s</em> can only use one worker. The rest is divided among all of them.</p><MB>{'\\text{time} = \\ca{\\frac{s \\cdot W}{v}} + \\cd{\\frac{(1 - s) \\cdot W}{n \\cdot v}}'}</MB><p>Here W is the number of sums, v is how many one worker does each tick, and n is the number of workers. Adding workers shrinks only the green part. The red part stays. This is known as Amdahl’s law.</p></>],
    worked: <><p>With 5% in order, the GPU has 512 workers doing 1 sum per tick, and the CPU has 8 workers doing 4.</p><MB>{'\\text{GPU} = 51.2 + \\frac{972.8}{512} = 53.1, \\qquad \\text{CPU} = \\frac{51.2}{4} + \\frac{972.8}{32} = 43.2'}</MB><p>The CPU wins, with 32 sums per tick at best against 512.</p></>,
    ai: <><p><strong>Matrix multiplication has almost no ordered part.</strong> Each entry of the result is its own sum and needs none of the others. Two 1,000 by 1,000 matrices give a million independent sums.</p><p><strong>Real systems use both chips.</strong> The CPU runs the program and prepares data. The GPU does the arithmetic. Google’s <Term t="tpu">TPU</Term> goes further and does little besides matrix sums.</p><p><strong>Writing text is partly ordered.</strong> Each token needs the one before it. That is why a chatbot writes word by word, even on thousands of workers.</p></>,
    mistakes: ['Saying a GPU is simply a faster CPU. Each of its workers is slower. It wins by having thousands.', 'Assuming twice the chips means half the time. The ordered part and the time spent passing data around do not shrink.', 'Moving a tiny job to the GPU. Copying the data across can take longer than doing the sum where it was.'],
    mcq: { prompt: <p>Which job gains least from a GPU?</p>, choices: [{ t: 'Following a chain of clues, each naming the next', ok: true, why: 'Every step waits for the one before it, so only one worker is ever busy.' }, { t: 'Brightening every single pixel in a large photo', why: 'Each pixel is independent. This is what the chip was made for.' }, { t: 'Multiplying two very large tables of numbers', why: 'Each entry of the answer is its own sum, so thousands of workers can share it.' }, { t: 'Scoring a million emails for signs of spam', why: 'No email depends on another, so they can be shared out.' }] },
    num: { prompt: <p>A job takes 100 seconds on one worker. 10 of those seconds must be done in order. What is the shortest time possible, however many workers you add?</p>, answer: 10, tol: 0.001, unit: 'seconds', hint: 'Imagine endless workers. What is left?', solution: 'The shared 90 seconds shrink towards 0. The ordered 10 seconds stay, so the job can never be more than 10 times faster.' },
    game: 'truth-gpu',
    leads: <p>Thousands of workers must be fed with numbers. Whether a model fits in the chip’s memory often decides if you can run it at all.</p>,
  })
}
