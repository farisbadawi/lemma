import { usePersistent } from '../lib/store'
import { schedule } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { guide } from '../ui/guide'

const WHO = ['Video call', 'Browser', 'File copy']
const C = ['var(--cb)', 'var(--cd)', 'var(--ce)']
function ShareFig() {
  const [st, set] = usePersistent('os-fig1', { w: [12, 6, 40], slice: 4 })
  const turns = schedule(st.w, st.slice, 1)
  const end = turns[turns.length - 1].to
  const first = WHO.map((_, i) => turns.find((t) => t.who === i)!.from)
  const lost = turns.filter((t) => t.who < 0).length
  return (
    <Figure no="1" title="Three programs, one processor core"
      side={<><Slider tex={false} label="Longest turn (ms)" value={st.slice} min={1} max={40} step={1} digits={0} onChange={(slice) => set((s) => ({ ...s, slice }))} hint="How long a program may run before the next one gets a go." />{WHO.map((n, i) => <Slider key={n} tex={false} label={`${n} needs (ms)`} color={C[i]} value={st.w[i]} min={2} max={40} step={1} digits={0} onChange={(v) => set((s) => ({ ...s, w: s.w.map((x, k) => (k === i ? v : x)) }))} />)}</>}
      foot={<Readout rows={[['Longest wait for a first turn', `${Math.max(...first)} ms`], ['Time lost to switching', `${lost} ms of ${end} ms`]]} />}>
      <svg viewBox="0 0 640 210" width="100%" role="img" aria-label={`Timeline of ${turns.length} turns over ${end} milliseconds`}>
        {WHO.map((n, i) => <g key={n}><text x="0" y={42 + i * 54} fontSize="14" fill="var(--ink-2)">{n}</text><rect x="96" y={18 + i * 54} width="540" height="38" rx="10" fill="var(--paper-2)" /></g>)}
        {turns.map((t, k) => t.who >= 0 ? <rect key={k} x={96 + (540 * t.from) / end} y={18 + t.who * 54} width={Math.max(1, (540 * (t.to - t.from)) / end - 1)} height="38" rx={Math.min(6, (270 * (t.to - t.from)) / end)} fill={C[t.who]} /> : <rect key={k} x={96 + (540 * t.from) / end} y="180" width={Math.max(1, (540 * (t.to - t.from)) / end)} height="8" fill="var(--ca)" />)}
        <text x="0" y="189" fontSize="14" fill="var(--ink-2)">Switching</text><text x="96" y="207" fontSize="12.5" fill="var(--ink-3)">0 ms</text><text x="636" y="207" fontSize="12.5" textAnchor="end" fill="var(--ink-3)">{end} ms</text>
      </svg>
    </Figure>
  )
}
export const Lab = ShareFig
export default function Os() {
  return guide({
    q: <p>You have music, a browser and a video call running. One processor core can only run one of them at any moment. Why does nothing seem to stop?</p>,
    idea: <><p>The <Term t="opsys">operating system</Term> is the program in charge of all the others. Windows, macOS, Linux and Android are all examples. It gives each running program, called a <Term t="process">process</Term>, a very short turn on the processor, then moves on to the next.</p><p>The turns last a few thousandths of a second. Like the frames of a film, they come too fast for you to notice the gaps.</p></>,
    predict: { prompt: <p>If short turns feel smooth, why not make them as short as possible?</p>, options: ['Because switching takes time too', 'Because programs would forget their data', 'There is no reason not to'], answer: 0, why: 'Each switch means saving one program’s registers and loading another’s. With tiny turns, the machine spends much of its time switching.', reveal: 'Set the longest turn to 1 ms and look at the time lost. Then set it to 40 and look at the wait instead.' },
    fig: <ShareFig />,
    how: ['A balance between waiting and waste', <><p>Suppose each turn lasts <em>q</em> and each switch costs <em>c</em>. While several programs are busy, the share of time lost to switching is:</p><MB>{'\\text{lost} = \\frac{\\ca{c}}{\\cb{q} + \\ca{c}}'}</MB><p>Long turns waste little but make others wait. Short turns feel quick but waste more. This way of taking turns is called round robin. In the figure a switch costs 1 ms so that you can see it. Real ones take a few millionths of a second.</p></>],
    worked: <><p>With turns of 4 ms and switches of 1 ms:</p><MB>{'\\frac{1}{4 + 1} = 0.2'}</MB><p>A fifth of the time is lost. With turns of 9 ms it would be a tenth.</p></>,
    more: ['Its other jobs', <><p><strong>Memory.</strong> Each process gets its own private space, so one cannot read or damage another. When RAM is full, the system moves pieces out to disk, which is why everything crawls.</p><p><strong>Files and devices.</strong> Programs ask the system to open a file or use the camera. A <Term t="driver">driver</Term> is the piece that knows how to talk to one device, such as your graphics card.</p><p><strong>Permission.</strong> It decides who may do what. When an app asks to use your microphone, the operating system is the one asking you.</p></>],
    ai: <><p><strong>AI servers face the same problem.</strong> Many people’s chats share one GPU. The vLLM project borrowed an operating system idea, dividing memory into small pages, to fit 2 to 4 times as many replies on the same chips.</p><p><strong>Permissions protect you from AI too.</strong> An assistant that runs on your machine can only touch what the system lets it touch. That is a stronger limit than asking it nicely.</p></>,
    mistakes: ['Thinking that a busy-looking computer needs a new processor. Check memory first. A machine that is short of RAM feels exactly like a slow one.', 'Believing that programs talk to the screen or disk directly. They ask the operating system to do it.', 'Closing every background app to save power. A process that is waiting for something uses almost no processor time.'],
    mcq: { prompt: <p>One program crashes and the others keep running. What made that possible?</p>, choices: [{ t: 'Each process has its own private memory', ok: true, why: 'The crash can only damage its own space. The system cleans it up and carries on.' }, { t: 'The processor repairs programs that fail', why: 'It only follows instructions. It has no idea that a program has failed.' }, { t: 'The other programs were paused at the time', why: 'Being paused would not protect them if memory were shared freely.' }, { t: 'Every program is saved to disk constantly', why: 'It is not. That is why unsaved work is lost in the program that crashed.' }] },
    num: { prompt: <p>Each turn lasts 10 ms and each switch costs 0.1 ms. What percentage of the time is lost to switching?</p>, answer: 0.99, tol: 0.02, unit: '%', hint: 'Divide 0.1 by 10 + 0.1, then multiply by 100.', solution: '0.1 / 10.1 = 0.0099, which is about 1%.' },
    game: 'fix-slow',
    leads: <p>The system shares out time, but it cannot make a slow method fast. That depends on the algorithm.</p>,
  })
}
