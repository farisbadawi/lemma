import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { PROGRAMS, STAGES, boot, tick, type Ins } from '../math/computer'
import { PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Flow, guide } from '../ui/guide'

const R = 'ABC'
const say = ({ op, r = 0, x = 0 }: Ins) => ({ LOAD: `Copy box ${x + 1} into ${R[r]}`, ADD: `Add ${R[x]} to ${R[r]}`, DEC: `Take 1 from ${R[r]}`, JNZ: `If ${R[r]} is not 0, go to line ${x + 1}`, STORE: `Copy ${R[r]} into box ${x + 1}`, STOP: 'Stop' })[op]
function CpuFig() {
  const [st, set] = usePersistent('cpu-fig1', { prog: 'mul' as 'add' | 'mul', a: 6, b: 7 })
  const [s, setS] = useState(() => boot([st.a, st.b, 0]))
  const [play, setPlay] = useState(false)
  const [speed, setSpeed] = useState(6)
  const prog = PROGRAMS[st.prog]
  const reset = (n = st) => (setPlay(false), setS(boot([n.a, n.b, 0])))
  const put = (x: Partial<typeof st>) => { const n = { ...st, ...x }; set(n); reset(n) }
  useLoop(() => setS((v) => { const n = tick(v, prog); if (n.done) setPlay(false); return n }), play && !s.done, speed)
  return (
    <Figure no="1" title="A processor with three registers"
      side={<><Seg label="Program" value={st.prog} options={[{ v: 'add', l: 'Add' }, { v: 'mul', l: 'Multiply' }]} onChange={(prog) => put({ prog })} />
        <Slider tex={false} label="Number in box 1" value={st.a} min={0} max={9} step={1} digits={0} onChange={(a) => put({ a })} /><Slider tex={false} label="Number in box 2" value={st.b} min={1} max={9} step={1} digits={0} onChange={(b) => put({ b })} />
        <Readout rows={[['Clock ticks', s.ticks], ['Instructions finished', s.ran], ['Time at 3 GHz', `${(s.ticks / 3).toFixed(1)} ns`]]} /></>}
      foot={<PlayBar playing={play} onPlay={() => (s.done ? reset() : null, setPlay(!play))} onStep={() => setS(tick(s, prog))} onReset={() => reset()} speed={speed} onSpeed={setSpeed} stepLabel="One tick" />}>
      <Flow label="The four stages of an instruction" at={s.done ? -1 : s.stage} steps={STAGES.map((t) => ({ t }))} />
      <div className="cpu">
        <ol className="prog">{prog.map((ins, i) => <li key={i} className={i === s.pc ? 'on' : ''}>{say(ins)}</li>)}</ol>
        <div className="slots"><small>Registers, inside the processor</small><div>{s.regs.map((v, i) => <i key={i}><span>{R[i]}</span><b>{v}</b></i>)}</div>
          <small>Boxes in main memory</small><div>{s.mem.map((v, i) => <i key={i} className="mem"><span>{i + 1}</span><b>{v}</b></i>)}</div>
          {s.done && <p className="hint">Finished. The answer, {s.mem[2]}, is in box 3.</p>}</div>
      </div>
    </Figure>
  )
}
export const Lab = CpuFig
export default function CpuLesson() {
  return guide({
    q: <p>You have gates that can add. What turns them into a machine that runs any program you give it?</p>,
    idea: <><p>A <Term t="cpu">processor</Term> repeats one short routine. It gets the next <Term t="instruction">instruction</Term>, works out what it means, does it, and saves the result. Then it moves on to the next one.</p><p>Each instruction is tiny: copy this number, add these two, jump to that line. A program is a long list of them. The numbers being worked on sit in <Term t="register">registers</Term>, a few slots inside the processor.</p></>,
    predict: { prompt: <p>This processor can add but has no multiply instruction. How could it work out 6 × 7?</p>, options: ['It cannot', 'Add 6 to a total, seven times', 'Look up the answer in memory'], answer: 1, why: 'Multiplying is repeated adding. A jump instruction sends the processor back to do the same lines again until the count reaches 0.', reveal: 'Press play and watch the highlight jump back to line 4, once for each time it still has to add.' },
    fig: <CpuFig />,
    how: ['Fetch, decode, execute, write back', <><p>The program counter holds the line number of the next instruction. A jump simply changes that number. Loops and decisions, in every program ever written, come down to that.</p><p>A <Term t="clockrate">clock</Term> keeps everything in step. At 3 GHz it ticks 3 billion times a second, so one tick lasts a third of a nanosecond.</p><MB>{'\\text{time} = \\frac{\\ca{\\text{ticks}}}{\\cb{\\text{ticks per second}}}'}</MB><p>Time is the number of ticks divided by how many ticks happen each second. In that third of a nanosecond, light travels about 10 centimetres. That is one reason chips are small.</p></>],
    worked: <><p>Multiplying 6 × 7 here takes 3 loads, then 7 rounds of 3 instructions, then a store and a stop.</p><MB>{'3 + 7 \\times 3 + 2 = 26 \\text{ instructions}, \\qquad 26 \\times 4 = 104 \\text{ ticks}'}</MB><p>Run it to the end and compare. Real processors have a multiply circuit, and they start the next instruction before the last one is finished.</p></>,
    ai: <><p><strong>The processor is the manager.</strong> When you run an AI model, the CPU loads files, prepares the data and tells the graphics chip what to do. The heavy arithmetic happens elsewhere.</p><p><strong>One step at a time is the limit.</strong> A model may need trillions of multiplications for a single answer. Doing them one after another would take far too long, however fast the clock.</p></>,
    mistakes: ['Thinking that a processor understands your code. It only follows numbered orders such as add, copy and jump.', 'Comparing chips by clock speed alone. How much work gets done in each tick matters just as much.', 'Believing that more cores always help. A single program that must run in order uses one core and leaves the rest idle.'],
    mcq: { prompt: <p>What does a jump instruction actually change?</p>, choices: [{ t: 'The number of the next line to run', ok: true, why: 'The program counter is set to a new line. Everything else stays as it was.' }, { t: 'The speed at which the clock is ticking', why: 'The clock keeps its own beat, whatever the program does.' }, { t: 'The order of the program in memory', why: 'The program stays where it is. Only the reading position moves.' }, { t: 'The meaning of the instruction after it', why: 'Each instruction always means the same thing.' }] },
    num: { prompt: <p>How many instructions does this processor finish when it multiplies 5 × 3, with 3 in box 2? Work it out, then run it.</p>, answer: 14, tol: 0, hint: '3 loads, then 3 rounds of 3 instructions, then a store and a stop.', solution: '3 + 3 × 3 + 2 = 14.' },
    game: 'order-cpu',
    leads: <p>The first and last stages both touch memory, and memory is much slower than arithmetic. That gap shapes every computer.</p>,
  })
}
