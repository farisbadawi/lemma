import { usePersistent } from '../lib/store'
import { bitsOf, fromBits } from '../math/computer'
import { Readout } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Switches } from '../ui/Quiz'
import { guide } from '../ui/guide'

function ByteFig() {
  const [st, set] = usePersistent('bits-fig1', { b: bitsOf(65) })
  const n = fromBits(st.b)
  const ch = n > 32 && n < 127 ? String.fromCharCode(n) : undefined
  return (
    <Figure no="1" title="One byte, three meanings" side={<Readout rows={[['Switches that are on', st.b.filter(Boolean).length], ['As a number', n], ['As a letter', ch ?? 'not a visible one'], ['As a shade of grey', `${Math.round((n / 255) * 100)}% bright`]]} />}
      foot={<div className="chips">{([['The letter A', 65], ['The letter a', 97], ['Everything on', 255], ['Everything off', 0]] as const).map(([l, v]) => <button key={l} className="btn" onClick={() => set({ b: bitsOf(v) })}>{l}</button>)}</div>}>
      <Switches b={st.b} onFlip={(i) => set({ b: st.b.map((v, k) => (k === i ? 1 - v : v)) })} />
      <div className="trio">
        <div><b>{n}</b><small>number</small></div>
        <div><b>{ch ?? '·'}</b><small>letter</small></div>
        <div><b className="shade" style={{ background: `rgb(${n},${n},${n})` }} /><small>shade</small></div>
      </div>
    </Figure>
  )
}
export const Lab = ByteFig
export default function Bits() {
  return guide({
    q: <p>A computer is made of switches. How can switches hold a number, a letter, a photo or a whole AI model?</p>,
    idea: <><p>One switch is either off or on. Write 0 for off and 1 for on, and you have one <Term t="bit">bit</Term>, the smallest piece of information there is.</p><p>One bit can only answer a yes or no question. Put eight in a row and there are 256 different patterns. That row is a <Term t="byte">byte</Term>, and people agree in advance what each pattern stands for.</p></>,
    predict: { prompt: <p>You add one more switch to a row of eight. How many patterns can the row make now?</p>, options: ['257', '264', '512'], answer: 2, why: 'Every old pattern can now appear twice: once with the new switch off and once with it on. So each extra switch doubles the count.', reveal: 'Turn on the leftmost switch alone. It is worth 128, one more than all seven switches to its right put together.' },
    fig: <ByteFig />,
    how: ['Reading binary', <><p>In everyday numbers each place is worth ten times the place to its right. In <Term t="binary">binary</Term> each place is worth twice as much. To read a byte, add up the places that are switched on.</p><MB>{'\\ca{01000001}_2 = \\cb{64} + \\cb{1} = \\cd{65}'}</MB><p>Read it as: the 64 switch is on, the 1 switch is on, the rest are off, so the number is 65. By agreement, 65 also means the letter A.</p></>],
    worked: <><p>What number is 00101101? The places that are on are worth 32, 8, 4 and 1.</p><MB>{'32 + 8 + 4 + 1 = 45'}</MB><p>Set those four switches in the figure to check it.</p></>,
    more: ['Everything is numbers', <><p>A photo is a grid of dots called <Term t="pixel">pixels</Term>. Each pixel usually has three bytes, for red, green and blue. That gives 256 × 256 × 256 colours, about 16.8 million.</p><p>Sound is a list of numbers too, taken thousands of times a second. Even a program is a list of numbers. The bits do not know what they mean. The program reading them decides.</p></>],
    ai: <><p><strong>An AI model is a very long list of numbers.</strong> A model with 7 billion parameters, stored with 16 bits each, takes 14 billion bytes. That is 14 <Term t="gigabyte">gigabytes</Term>.</p><p><strong>Text must become numbers first.</strong> A language model never sees letters. It sees the numbers that stand for pieces of words.</p></>,
    mistakes: ['Mixing up bits and bytes. Internet speeds are sold in bits per second and files are measured in bytes, so a 100 megabit line moves about 12.5 megabytes each second.', 'Thinking that bits carry their meaning with them. The byte 65 is a number, a letter or a dark grey, depending on who reads it.', 'Expecting twice the switches to give twice the patterns. Eight more switches multiply the patterns by 256.'],
    mcq: { prompt: <p>A file holds the byte 01100001. What does it mean?</p>, choices: [{ t: 'It depends on the program that reads it', ok: true, why: 'As a number it is 97, as text it is the letter a, as a pixel it is a dark grey. The bits are the same.' }, { t: 'It is always the lowercase letter a', why: 'Only if the reader treats the file as text. An image viewer would show a dark dot.' }, { t: 'It is always the number ninety seven', why: 'That is one reading. A text editor would show a letter instead.' }, { t: 'Nothing, until it is turned into decimal', why: 'Decimal is only for people. The computer works on the bits directly.' }] },
    num: { prompt: <p>What number is 00010110?</p>, answer: 22, tol: 0, hint: 'The places that are on are worth 16, 4 and 2.', solution: '16 + 4 + 2 = 22.' },
    game: 'bits',
    leads: <p>Bits can sit still, but a computer has to do something with them. Transistors and logic gates turn bits into other bits.</p>,
  })
}
