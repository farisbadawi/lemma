import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { GATES, addBits, bitsOf, fromBits, type Gate } from '../math/computer'
import { Readout, Seg } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { guide } from '../ui/guide'

const SAY: Record<Gate, string> = { AND: 'on only when both inputs are on', OR: 'on when at least one input is on', XOR: 'on when exactly one input is on', NAND: 'off only when both inputs are on', NOR: 'on only when both inputs are off' }
function GateFig() {
  const [st, set] = usePersistent('gates-fig1', { g: 'AND' as Gate, a: 1, b: 0 })
  const out = GATES[st.g](st.a, st.b)
  const wire = (v: number) => (v ? 'var(--cc)' : 'var(--ink-4)')
  const flip = (k: 'a' | 'b') => set((s) => ({ ...s, [k]: 1 - s[k] }))
  return (
    <Figure no="1" title="One gate, two inputs" side={<><Seg label="Gate" value={st.g} options={(Object.keys(GATES) as Gate[]).map((v) => ({ v, l: v }))} onChange={(g) => set((s) => ({ ...s, g }))} /><Readout rows={[['Rule', SAY[st.g]], ['Input A', st.a], ['Input B', st.b], ['Output', out]]} /></>}>
      <svg viewBox="0 0 400 190" width="100%" role="group" aria-label={`${st.g} gate. A is ${st.a}, B is ${st.b}, output is ${out}`}>
        <path d="M80 60 H160" stroke={wire(st.a)} strokeWidth="5" /><path d="M80 130 H160" stroke={wire(st.b)} strokeWidth="5" /><path d="M262 95 H330" stroke={wire(out)} strokeWidth="5" />
        <rect x="160" y="36" width="102" height="118" rx="26" fill="var(--paper-3)" stroke="var(--cb)" strokeWidth="2" /><text x="211" y="102" textAnchor="middle" fill="var(--ink)" fontSize="22" fontWeight="600">{st.g}</text>
        {(['a', 'b'] as const).map((k, i) => (
          <g key={k} role="switch" aria-checked={!!st[k]} aria-label={`Input ${k.toUpperCase()}`} tabIndex={0} onClick={() => flip(k)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), flip(k))}>
            <circle cx="56" cy={60 + 70 * i} r="25" fill={st[k] ? 'var(--cc)' : 'var(--paper-3)'} stroke="var(--cc)" strokeWidth="2" /><text x="56" y={66 + 70 * i} textAnchor="middle" fontSize="18" fontWeight="600" fill={st[k] ? '#111' : 'var(--ink)'}>{st[k]}</text>
            <text x="16" y={66 + 70 * i} fontSize="15" fill="var(--ink-2)">{k.toUpperCase()}</text>
          </g>
        ))}
        <circle cx="354" cy="95" r="25" fill={out ? 'var(--cd)' : 'var(--paper-3)'} stroke="var(--cd)" strokeWidth="2" /><text x="354" y="101" textAnchor="middle" fontSize="18" fontWeight="600" fill={out ? '#111' : 'var(--ink)'}>{out}</text>
      </svg>
      <p className="hint">Click A or B to switch it.</p>
    </Figure>
  )
}
function AdderFig() {
  const [a, setA] = useState(bitsOf(6, 4))
  const [b, setB] = useState(bitsOf(7, 4))
  const { sum, carry, out } = addBits(a, b)
  const row = (name: string, v: number[], set?: (v: number[]) => void, c = 'var(--cb)') => (
    <div className="addrow" style={{ ['--c' as string]: c }}><span>{name}</span>{v.map((x, i) => (set ? <button key={i} role="switch" aria-checked={!!x} aria-label={`${name}, place worth ${2 ** (v.length - 1 - i)}`} className={x ? 'on' : ''} onClick={() => set(v.map((y, k) => (k === i ? 1 - y : y)))}>{x}</button> : <i key={i} className={x ? 'on' : ''}>{x}</i>))}<b>{fromBits(v)}</b></div>
  )
  return (
    <Figure no="2" title="Adding with nothing but gates" foot={<span>Click the bits of either number. The gold row shows what each column passes to the column on its left.</span>}>
      <div className="adder">
        <div className="addrow carry" style={{ ['--c' as string]: 'var(--cc)' }}><span>Carry</span>{[...carry, 0].map((x, i) => <i key={i} className={x ? 'on' : ''}>{x}</i>)}<b /></div>
        <div className="shift">{row('First', a, setA)}{row('Second', b, setB)}</div>
        {row('Sum', [out, ...sum], undefined, 'var(--cd)')}
      </div>
    </Figure>
  )
}
export const Lab = () => <><GateFig /><AdderFig /></>
export default function Gates() {
  return guide({
    q: <p>A switch cannot think. So how does a pile of switches add two numbers?</p>,
    idea: <><p>A <Term t="transistor">transistor</Term> is a switch with no moving parts. What makes it special is what flips it: not a finger, but another electric signal. So switches can control switches.</p><p>Wire a few together and you get a <Term t="gate">logic gate</Term>: bits go in, one bit comes out, always by the same simple rule. Everything a chip does is made of these small rules.</p></>,
    predict: { prompt: <p>Which gate gives the last digit when you add two bits? Remember that 1 + 1 = 10 in binary, so its last digit is 0.</p>, options: ['AND', 'OR', 'XOR'], answer: 2, why: '0 + 0 ends in 0, 0 + 1 ends in 1, 1 + 0 ends in 1 and 1 + 1 ends in 0. That is on when exactly one input is on, which is XOR.', reveal: 'Choose XOR and turn both inputs on. The output goes dark. Then choose AND, which gives the carry.' },
    fig: <GateFig />,
    how: ['From deciding to adding', <><p>Add in columns from the right, as you did at school. Two gates handle a column: XOR gives the digit you write down, and AND gives the 1 you carry.</p><MB>{'\\text{digit} = \\ca{A} \\text{ XOR } \\cb{B}, \\qquad \\text{carry} = \\ca{A} \\text{ AND } \\cb{B}'}</MB><p>Every column except the first must also add the carry coming in, so it needs a few more gates. Chain the columns and you have an <Term t="adder">adder</Term>.</p><AdderFig /></>],
    ai: <><p><strong>Neural networks are mostly multiplying and adding.</strong> Multiplying is repeated shifting and adding, so it is built from these same circuits.</p><p><strong>An AI chip is this idea copied.</strong> It packs thousands of circuits that multiply and add side by side. A large chip holds tens of billions of transistors.</p></>,
    mistakes: ['Reading OR as “one or the other but not both”. In logic, OR is also on when both are on. “Exactly one” is XOR.', 'Thinking a gate decides anything clever. It follows a fixed table with four rows. The cleverness is in how gates are wired.', 'Forgetting the carry. Without it, 1 + 1 would give 0.'],
    mcq: { prompt: <p>An alarm should ring only when the door is open and the system is armed. Which gate does that?</p>, choices: [{ t: 'AND', ok: true, why: 'Both conditions must hold at once, which is the AND table.' }, { t: 'OR', why: 'It would ring every time you open the door at home, armed or not.' }, { t: 'XOR', why: 'It would stay silent exactly when both are true, the one case that matters.' }, { t: 'NAND', why: 'That is the opposite of AND: silent only when it should ring.' }] },
    num: { prompt: <p>Set the adder to 0110 + 0111. What is the sum, in ordinary decimal?</p>, answer: 13, tol: 0, hint: '0110 is 4 + 2, and 0111 is 4 + 2 + 1.', solution: '6 + 7 = 13, which the adder shows as 01101.' },
    game: 'gates',
    leads: <p>Gates can add, but something has to tell them what to add and when. That is the job of the processor.</p>,
  })
}
