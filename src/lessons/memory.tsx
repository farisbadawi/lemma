import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { NS, walk, walkTime } from '../math/computer'
import { PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, HBars, guide, span } from '../ui/guide'

function CacheFig() {
  const [st, set] = usePersistent('memory-fig1', { by: 'row' as 'row' | 'col', lines: 4 })
  const [k, setK] = useState(0)
  const [play, setPlay] = useState(false)
  const [speed, setSpeed] = useState(12)
  const w = walk(8, st.lines, st.by)
  const seen = w.slice(0, k)
  const hits = seen.filter((x) => x.hit).length
  const put = (x: Partial<typeof st>) => (set((s) => ({ ...s, ...x })), setK(0), setPlay(false))
  useLoop(() => setK((v) => { if (v >= 63) setPlay(false); return Math.min(64, v + 1) }), play, speed)
  return (
    <Figure no="1" title="Reading a table of 64 numbers"
      side={<><Seg label="Read it" value={st.by} options={[{ v: 'row', l: 'Row by row' }, { v: 'col', l: 'Column by column' }]} onChange={(by) => put({ by })} /><Slider tex={false} label="Rows the cache can hold" value={st.lines} min={1} max={8} step={1} digits={0} onChange={(lines) => put({ lines })} />
        <Readout rows={[['Found in cache', hits], ['Had to wait for RAM', k - hits], ['Time so far', `${walkTime(seen).toLocaleString('en')} ns`], ['Time for all 64', `${walkTime(w).toLocaleString('en')} ns`]]} /></>}
      foot={<PlayBar playing={play} onPlay={() => (k >= 64 && setK(0), setPlay(!play))} onStep={() => setK(Math.min(64, k + 1))} onReset={() => (setK(0), setPlay(false))} speed={speed} onSpeed={setSpeed} counter={`${k} of 64`} />}>
      <Cells n={64} cols={8} label={`${hits} reads found in cache, ${k - hits} from main memory`} of={(i) => { const at = seen.findIndex((x) => x.at === i); return at < 0 ? '' : (seen[at].hit ? 'ok' : 'no') + (at === k - 1 ? ' now' : '') }} />
      <p className="hint"><span className="c-d">Green</span> was already in the cache ({NS.hit} ns). <span className="c-a">Red</span> had to come from main memory ({NS.miss} ns), which brings its whole row along.</p>
    </Figure>
  )
}
const PLACES = [['Register', 1], ['CPU cache', 5], ['Main memory (RAM)', 100], ['Flash disk (SSD)', 1e5], ['Spinning disk', 1e7], ['Server far away', 1e8]] as const
function LadderFig() {
  const [st, set] = usePersistent('memory-fig2', { human: 1 })
  return (
    <Figure no="2" title="How long is the wait?" actions={<Seg bare label="Scale" value={st.human} options={[{ v: 0, l: 'Real time' }, { v: 1, l: 'If 1 ns were 1 second' }]} onChange={(human) => set({ human })} />}>
      <HBars label="Waiting time for each kind of memory" log={[0.5, 1e8]} rows={PLACES.map(([l, ns], i) => ({ l, v: ns, c: `var(--c${'dbbcaa'[i]})`, t: st.human ? span(ns * 1000) : ns < 1000 ? `${ns} ns` : span(ns / 1e6) }))} />
      <p className="hint">Each step to the right is ten times longer. Without that, only the last bar would be visible.</p>
    </Figure>
  )
}
export const Lab = () => <><CacheFig /><LadderFig /></>
export default function Memory() {
  return guide({
    q: <p>Why does a computer need five kinds of memory instead of one good one?</p>,
    idea: <><p>Think of cooking. Your hands hold two things, the counter holds a few more, the fridge holds a week of food and the shop has everything. The more a place holds, the longer the trip.</p><p>Computers have the same trade. <Term t="register">Registers</Term> are the hands, <Term t="cache">cache</Term> is the counter, <Term t="ram">RAM</Term> is the fridge and the <Term t="storage">disk</Term> is the shop. Fast memory takes more room and more money for each bit, so there is little of it.</p></>,
    predict: { prompt: <p>You add up the same 64 numbers twice: once row by row, once column by column. The cache holds 4 of the 8 rows. How do the times compare?</p>, options: ['About the same', 'By column takes about twice as long', 'By column takes about six times as long'], answer: 2, why: 'Main memory sends a whole row at a time. Going down a column uses one number from each row, and by the time you come back the row has been pushed out of the cache.', reveal: 'Play both orders. Then give the cache 8 rows and try columns again.' },
    fig: <CacheFig />,
    how: ['Waiting is the real cost', <><p>When the processor finds what it needs in the cache, that is a hit. When it must go to main memory, that is a miss. Total time is hits and misses, each multiplied by what it costs.</p><MB>{'\\text{time} = \\cd{\\text{hits}} \\times 5 \\text{ ns} + \\ca{\\text{misses}} \\times 100 \\text{ ns}'}</MB><p>Row by row gives 56 hits and 8 misses. Column by column, with 4 rows of cache, gives 64 misses. Same sums, very different wait.</p></>],
    worked: <><MB>{'56 \\times 5 + 8 \\times 100 = 1080 \\text{ ns}, \\qquad 64 \\times 100 = 6400 \\text{ ns}'}</MB><p>The slow order takes about 5.9 times as long. Nothing about the arithmetic changed, only the order of reading.</p></>,
    more: ['The ladder', <><p>Two words describe any memory. <Term t="latency">Latency</Term> is how long you wait for the first byte. <Term t="bandwidth">Bandwidth</Term> is how many bytes arrive each second after that. A lorry full of disks has huge bandwidth and terrible latency.</p><LadderFig /></>],
    ai: <><p><strong>AI chips spend much of their time waiting for memory.</strong> A language model must read all its weights to write each token, so memory bandwidth often sets its speed.</p><p><strong>Order matters here too.</strong> Libraries such as PyTorch arrange matrix sums so that numbers are used while they are still close by.</p></>,
    mistakes: ['Confusing memory with storage. RAM is the working space and is emptied when the power goes off. Storage keeps your files.', 'Buying more RAM to fix a slow program that still had RAM to spare.', 'Treating latency and bandwidth as one thing. A faster connection does not make a distant server closer.'],
    mcq: { prompt: <p>With 8 rows of cache, reading by column becomes as fast as reading by row. Why?</p>, choices: [{ t: 'Every row stays in the cache until it is needed again', ok: true, why: 'All 8 rows fit, so after the first column every read is a hit.' }, { t: 'The main memory itself answers faster than before', why: 'A miss still costs 100 ns. There are just far fewer of them.' }, { t: 'The processor skips the numbers it has already read', why: 'All 64 numbers are still read, once each.' }, { t: 'The table is rewritten in memory column by column', why: 'The table has not moved. Only the size of the cache changed.' }] },
    num: { prompt: <p>A program makes 100 reads: 90 hits at 5 ns and 10 misses at 100 ns. How long do they take in total, in nanoseconds?</p>, answer: 1450, tol: 0, unit: 'ns', hint: 'Work out the hits and the misses separately, then add.', solution: '90 × 5 = 450 and 10 × 100 = 1000, so 1450 ns. A tenth of the reads cause over two thirds of the wait.' },
    game: 'order-memory',
    leads: <p>One processor waits a lot and does one thing at a time. A different design uses thousands of simple workers at once.</p>,
  })
}
