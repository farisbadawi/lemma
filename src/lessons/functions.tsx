import { useId, useState } from 'react'
import { PIECES, RULES, apply, compose, holds, plan, sides, solveIneq, type Eq, type PieceKey, type Rel, type RuleKey } from '../math/functions'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, tex } from '../ui/Tex'

const n2 = (v: number) => String(+v.toFixed(2))
const par = (v: number) => (v < 0 ? `(${n2(v)})` : n2(v))
const SERIF = { font: 'italic 500 17px var(--serif)', fill: 'var(--ink)' }
const MONO = { font: '500 11.5px var(--mono)', fill: 'var(--ink-3)' }

/* ---------- Figure 1: the function machine and its mapping arrows ---------- */
const KEYS: RuleKey[] = ['lin', 'sq', 'relu', 'recip']
const RT: Record<RuleKey, { tex: string; sub: (v: string) => string; plain: string; dom: string; rng: string; hint: string }> = {
  lin: { tex: '2x + 1', sub: (v) => `2${v} + 1`, plain: '2x + 1', dom: 'every number', rng: 'every number', hint: 'Equal steps in give equal steps out, twice as big: the arrows fan out evenly. Every output comes from exactly one input.' },
  sq: { tex: 'x^2', sub: (v) => `${v}^2`, plain: 'x²', dom: 'every number', rng: 'y ≥ 0', hint: 'x and −x land on the same output. Still a function: each input has exactly one arrow, even if outputs are shared.' },
  relu: { tex: '\\max(0, x)', sub: (v) => `\\max(0, ${v})`, plain: 'max(0, x)', dom: 'every number', rng: 'y ≥ 0', hint: 'ReLU, the most common activation in neural networks: every negative input is squashed to 0, positives pass through.' },
  recip: { tex: '\\dfrac{1}{x}', sub: (v) => `\\dfrac{1}{${v}}`, plain: '1/x', dom: 'x ≠ 0', rng: 'y ≠ 0', hint: 'The input 0 has no arrow: 1/0 is undefined, so 0 is not in the domain. Small inputs give huge outputs.' },
}
const INS = [-3, -2, -1, 0, 1, 2, 3]
const fin = (v: number) => (isFinite(v) ? Math.max(-40, Math.min(40, v)) : 0)

export function MachineFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('functions-fig1', { rule: 'sq' as RuleKey, x: 1.5 })
  const mk = 'mk' + useId().replace(/:/g, '')
  const w = useGlide(KEYS.map((k) => (k === st.rule ? 1 : 0)), 0.5, 620)
  const F = (x: number) => KEYS.reduce((s, k, i) => s + (w[i] ? w[i] * fin(RULES[k](x)) : 0), 0)
  const R = RT[st.rule]
  const y = RULES[st.rule](st.x)
  const undef = (x: number) => st.rule === 'recip' && x === 0
  const [W, H, X1, X2, BX0, BX1, MID] = [520, 330, 70, 450, 206, 314, 165]
  const yIn = (v: number) => MID - v * 44
  const yOut = (v: number) => 300 - (Math.max(-5.6, Math.min(9.6, v)) + 5) * (264 / 14)
  const route = (a: number, b: number) => {
    const ya = yIn(a)
    const yb = yOut(F(b))
    const ia = MID + (ya - MID) * 0.32
    const ob = MID + (yb - MID) * 0.32
    return `M${X1 + 7} ${ya} C${X1 + 80} ${ya} ${BX0 - 60} ${ia} ${BX0} ${ia} L${BX1} ${ob} C${BX1 + 60} ${ob} ${X2 - 80} ${yb} ${X2 - 9} ${yb}`
  }
  const feed = (a: number) => {
    const ya = yIn(a)
    const ia = MID + (ya - MID) * 0.32
    return `M${X1 + 7} ${ya} C${X1 + 80} ${ya} ${BX0 - 60} ${ia} ${BX0} ${ia}`
  }
  const same = st.rule === 'sq' && st.x !== 0 ? `x = ${n2(st.x)} and x = ${n2(-st.x)}` : st.rule === 'relu' && st.x <= 0 ? 'every x ≤ 0' : `only x = ${n2(st.x)}`
  return (
    <Figure
      no={no}
      title="A function is a machine: each input gets exactly one output"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\ca{x}\\text{ (input)}'} value={st.x} min={-3} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, x: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f(\\ca{${n2(st.x)}}) = ${R.sub(`\\ca{${par(st.x)}}`)} = ${undef(st.x) ? '\\text{undefined}' : `\\cd{${n2(y)}}`}`, true) }} />
          <Readout
            rows={[
              ['Domain (allowed inputs)', R.dom],
              ['Range (outputs reached)', R.rng],
              ['Inputs with this output', undef(st.x) ? 'none' : same],
            ]}
          />
          <div className="hint">{R.hint}</div>
        </>
      }
      foot={<Seg value={st.rule} label="Rule" options={KEYS.map((k) => ({ v: k, l: <M>{`f(x) = ${RT[k].tex}`}</M> }))} onChange={(v) => set((s) => ({ ...s, rule: v }))} />}
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Mapping diagram for f(x) = ${R.plain}; input ${n2(st.x)} gives ${undef(st.x) ? 'no output' : n2(y)}`} style={{ display: 'block', maxWidth: 560, margin: '0 auto' }}>
        <defs>
          {[
            ['f', 'var(--ink-4)'],
            ['s', 'var(--ink)'],
            ['m', 'var(--ca)'],
          ].map(([k, c]) => (
            <marker key={k} id={mk + k} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0 1 L9 5 L0 9 z" fill={c} />
            </marker>
          ))}
        </defs>
        <text x={X1} y={16} textAnchor="middle" style={MONO}>
          inputs x
        </text>
        <text x={X2} y={16} textAnchor="middle" style={MONO}>
          outputs f(x)
        </text>
        <line x1={X1} x2={X1} y1={yIn(3.4)} y2={yIn(-3.4)} stroke="var(--rule)" strokeWidth={1.5} />
        <line x1={X2} x2={X2} y1={yOut(9.6)} y2={yOut(-5.6)} stroke="var(--rule)" strokeWidth={1.5} />
        {[-4, -2, 0, 2, 4, 6, 8].map((v) => (
          <g key={v}>
            <line x1={X2 - 4} x2={X2 + 4} y1={yOut(v)} y2={yOut(v)} stroke="var(--ink-4)" />
            <text x={X2 + 10} y={yOut(v) + 4} style={MONO}>
              {String(v).replace('-', '−')}
            </text>
          </g>
        ))}
        {INS.map((a) =>
          undef(a) ? null : <path key={a} d={route(a, a)} fill="none" stroke="var(--ink-4)" strokeWidth={1.1} markerEnd={`url(#${mk}f)`} />,
        )}
        {st.rule === 'sq' && st.x !== 0 && <path d={route(-st.x, -st.x)} fill="none" stroke="var(--ca)" strokeWidth={1.6} strokeDasharray="5 4" markerEnd={`url(#${mk}m)`} />}
        {undef(st.x) ? <path d={feed(st.x)} fill="none" stroke="var(--ink)" strokeWidth={2} /> : <path d={route(st.x, st.x)} fill="none" stroke="var(--ink)" strokeWidth={2} markerEnd={`url(#${mk}s)`} />}
        <rect x={BX0} y={MID - 56} width={BX1 - BX0} height={112} rx={10} fill="var(--sheet)" stroke="var(--ink-3)" strokeWidth={1.2} />
        <text x={(BX0 + BX1) / 2} y={MID - 30} textAnchor="middle" style={{ ...MONO, fontSize: 10.5, letterSpacing: '0.08em' }}>
          MACHINE f
        </text>
        <text x={(BX0 + BX1) / 2} y={MID + 8} textAnchor="middle" style={SERIF}>
          {R.plain}
        </text>
        {undef(st.x) && (
          <text x={(BX0 + BX1) / 2} y={MID + 36} textAnchor="middle" style={{ ...MONO, fill: 'var(--ca)' }}>
            1/0: no output
          </text>
        )}
        {INS.map((a) => (
          <g key={a}>
            <circle cx={X1} cy={yIn(a)} r={4} fill={undef(a) ? 'var(--sheet)' : 'var(--cb)'} stroke="var(--cb)" strokeWidth={1.5} />
            <text x={X1 - 12} y={yIn(a) + 4} textAnchor="end" style={MONO}>
              {String(a).replace('-', '−')}
            </text>
          </g>
        ))}
        <circle cx={X1} cy={yIn(st.x)} r={7} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={2} />
        {!undef(st.x) && (
          <g>
            <circle cx={X2} cy={yOut(F(st.x))} r={7} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
            <text x={X2 - 14} y={yOut(F(st.x)) - 10} textAnchor="end" style={{ font: '600 13px var(--mono)', fill: 'var(--cd)' }}>
              {(y > 9.6 ? '↑ ' : y < -5.6 ? '↓ ' : '') + n2(y).replace('-', '−')}
            </text>
          </g>
        )}
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MachineFigure />
    <BalanceFigure />
  </>
)

/* ---------- Figure 2: an equation as a balance ---------- */
const EQS: Eq[] = [
  { a: 3, b: 4, c: 1, d: 10 },
  { a: 2, b: 7, c: 0, d: 15 },
  { a: 1, b: 9, c: 4, d: 0 },
]
const sideTex = (a: number, b: number) => {
  const xs = a === 0 ? '' : a === 1 ? 'x' : `${n2(a)}x`
  if (!xs) return n2(b)
  return b === 0 ? xs : `${xs} ${b > 0 ? '+' : '-'} ${n2(Math.abs(b))}`
}
const eqTex = (e: Eq) => `${sideTex(e.a, e.b)} = ${sideTex(e.c, e.d)}`
const moveWords = (m: { kind: string; k: number }) => (m.kind === 'subx' ? `Subtract ${m.k === 1 ? '' : m.k}x from both sides` : m.kind === 'subc' ? `Subtract ${m.k} from both sides` : `Divide both sides by ${m.k}`)
const moveTex = (m: { kind: string; k: number }, s: string) =>
  m.kind === 'div' ? `\\frac{${s}}{\\ca{${m.k}}}` : `${s} \\ca{\\,-\\,${m.kind === 'subx' ? (m.k === 1 ? 'x' : `${m.k}x`) : m.k}}`

/** Slot positions on a pan: unit weights in rows of 8 along the dish, x-blocks stacked above them. */
function slots(cx: number, py: number, nx: number, nu: number) {
  const ur = Math.ceil(nu / 8)
  const units = Array.from({ length: nu }, (_, i) => {
    const r = Math.floor(i / 8)
    const inRow = Math.min(8, nu - r * 8)
    return [cx - (inRow * 16) / 2 + (i % 8) * 16 + 1.5, py - 15 - r * 16]
  })
  const xs = Array.from({ length: nx }, (_, i) => [cx - (Math.min(5, nx) * 28) / 2 + (i % 5) * 28 + 2, py - ur * 16 - 27 - Math.floor(i / 5) * 28])
  return { units, xs }
}

export function BalanceFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('functions-fig2', { e: 0, guess: 1 })
  const [n, setN] = useState(0)
  const [fwd, setFwd] = useState(false)
  const moves = plan(EQS[st.e])
  const states = moves.reduce<Eq[]>((acc, m) => [...acc, apply(acc[acc.length - 1], m)], [EQS[st.e]])
  const k = Math.min(n, moves.length)
  const cur = states[k]
  const prev = k && fwd ? states[k - 1] : cur
  const next = k < moves.length ? states[k + 1] : null
  const [L, Rt] = sides(cur, st.guess)
  const diff = L - Rt
  const [th] = useGlide([Math.max(-10, Math.min(10, diff * 1.4))], 0.8, 520)
  const rad = (th * Math.PI) / 180
  const [PX, PY, HB, STR] = [260, 64, 176, 104]
  const ends = [
    [PX - HB * Math.cos(rad), PY + HB * Math.sin(rad)],
    [PX + HB * Math.cos(rad), PY - HB * Math.sin(rad)],
  ]
  const pans = [
    { e: ends[0], nx: cur.a, nu: cur.b, px: prev.a, pu: prev.b, qx: next?.a ?? cur.a, qu: next?.b ?? cur.b },
    { e: ends[1], nx: cur.c, nu: cur.d, px: prev.c, pu: prev.d, qx: next?.c ?? cur.c, qu: next?.d ?? cur.d },
  ]
  const level = Math.abs(diff) < 1e-9
  const sign = level ? '=' : diff > 0 ? '>' : '<'
  const pick = (e: number) => (setN(0), setFwd(false), set((s) => ({ ...s, e })))
  return (
    <Figure
      no={no}
      title="An equation is a balance: do the same to both sides"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setN(0), setFwd(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\text{try } \\ca{x} = '} value={st.guess} min={0} max={6} step={0.5} digits={1} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, guess: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} \\text{left} &= ${sideTex(cur.a, cur.b).replace(/x/g, `(\\ca{${n2(st.guess)}})`)} = ${n2(L)} \\\\ \\text{right} &= ${sideTex(cur.c, cur.d).replace(/x/g, `(\\ca{${n2(st.guess)}})`)} = ${n2(Rt)} \\end{aligned}`, true) }} />
          <div className="hint" style={{ color: level ? 'var(--cd)' : 'var(--ink-2)', fontSize: 13 }}>
            {level ? `Level. x = ${n2(st.guess)} makes both sides equal: it solves the equation.` : `The ${diff > 0 ? 'left' : 'right'} side is heavier, so x = ${n2(st.guess)} is not the solution.`}
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {states.slice(0, k + 1).map((q, i) => (
              <div key={i} style={{ display: 'flex', justifyContent: 'space-between', gap: 8, fontSize: 12, color: 'var(--ink-3)', alignItems: 'baseline' }}>
                <span style={{ color: i === k ? 'var(--ink)' : undefined }} dangerouslySetInnerHTML={{ __html: tex(eqTex(q)) }} />
                <span>{i ? moveWords(moves[i - 1]).replace(' from both sides', '').replace(' both sides', '') : 'start'}</span>
              </div>
            ))}
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button className="btn primary" disabled={!next} onClick={() => (setN(k + 1), setFwd(true))}>
              <Icon name="step" size={13} /> Next step
            </button>
            <button className="btn ghost" disabled={!k} onClick={() => (setN(k - 1), setFwd(false))}>
              Undo
            </button>
          </div>
        </>
      }
      foot={<Seg value={st.e} label="Equation" options={EQS.map((q, i) => ({ v: i, l: <M>{eqTex(q)}</M> }))} onChange={pick} />}
    >
      <div
        className="live"
        style={{ marginBottom: 6, textAlign: 'center' }}
        dangerouslySetInnerHTML={{
          __html: tex(next ? `\\begin{aligned} &${eqTex(cur)} \\\\ &${moveTex(moves[k], sideTex(cur.a, cur.b))} = ${moveTex(moves[k], sideTex(cur.c, cur.d))} \\end{aligned}` : `${eqTex(cur)} \\quad \\text{solved}`, true),
        }}
      />
      <div className="hint" style={{ textAlign: 'center', marginBottom: 4 }}>
        {next ? `Next: ${moveWords(moves[k]).toLowerCase()}. The blocks outlined in red will come off both pans.` : `x is alone on one side, so x = ${n2(cur.a ? cur.d : cur.b)}. Try that value with the slider.`}
      </div>
      <svg viewBox="0 0 520 292" width="100%" role="img" aria-label={`Balance: left ${n2(L)}, right ${n2(Rt)} at x = ${n2(st.guess)}`} style={{ display: 'block', maxWidth: 560, margin: '0 auto' }}>
        <style>{`@media (prefers-reduced-motion: no-preference) { .lm-leave { animation: lm-leave 650ms cubic-bezier(.2,.7,.2,1) forwards } }
@keyframes lm-leave { 0% { opacity: 1; transform: none } 100% { opacity: 0; transform: translateY(-34px) } }
@media (prefers-reduced-motion: reduce) { .lm-leave { opacity: 0 } }`}</style>
        <path d={`M${PX} ${PY} L${PX} 270 M${PX - 54} 272 L${PX + 54} 272`} stroke="var(--ink-3)" strokeWidth={2} strokeLinecap="round" />
        <line x1={ends[0][0]} y1={ends[0][1]} x2={ends[1][0]} y2={ends[1][1]} stroke="var(--ink)" strokeWidth={3} strokeLinecap="round" />
        <circle cx={PX} cy={PY} r={5} fill="var(--ink)" />
        <text x={PX} y={PY - 16} textAnchor="middle" style={{ font: '600 22px var(--serif)', fill: level ? 'var(--cd)' : 'var(--ca)' }}>
          {sign}
        </text>
        {pans.map((p, s) => {
          const [ex, ey] = p.e
          const py = ey + STR
          const now = slots(ex, py, Math.max(p.nx, p.px), Math.max(p.nu, p.pu))
          return (
            <g key={s}>
              <path d={`M${ex} ${ey} L${ex - 72} ${py} M${ex} ${ey} L${ex + 72} ${py}`} stroke="var(--ink-4)" strokeWidth={1} />
              <path d={`M${ex - 80} ${py} Q${ex} ${py + 16} ${ex + 80} ${py}`} fill="color-mix(in oklab, var(--ink) 6%, transparent)" stroke="var(--ink-3)" strokeWidth={1.5} />
              {now.units.map(([ux, uy], i) => {
                const gone = i >= p.nu
                const soon = !gone && i >= p.qu
                return gone ? (
                  i < p.pu && <rect key={`${k}u${i}`} className="lm-leave" x={ux} y={uy} width={13} height={13} rx={2} fill="var(--cb)" />
                ) : (
                  <rect key={`u${i}`} x={ux} y={uy} width={13} height={13} rx={2} fill="var(--cb)" stroke={soon ? 'var(--ca)' : 'none'} strokeWidth={2} strokeDasharray={soon ? '3 2' : undefined} fillOpacity={soon ? 0.45 : 1} />
                )
              })}
              {now.xs.map(([bx, by], i) => {
                const gone = i >= p.nx
                const soon = !gone && i >= p.qx
                const blk = (
                  <>
                    <rect x={bx} y={by} width={24} height={24} rx={3} fill="var(--ca)" fillOpacity={soon ? 0.4 : 1} stroke={soon ? 'var(--ca)' : 'none'} strokeWidth={2} strokeDasharray={soon ? '3 2' : undefined} />
                    <text x={bx + 12} y={by + 17} textAnchor="middle" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--sheet)' }}>
                      x
                    </text>
                  </>
                )
                return gone ? (
                  i < p.px && (
                    <g key={`${k}x${i}`} className="lm-leave">
                      {blk}
                    </g>
                  )
                ) : (
                  <g key={`x${i}`}>{blk}</g>
                )
              })}
              <text x={ex} y={py + 32} textAnchor="middle" style={MONO}>
                {s ? 'right' : 'left'} = {n2(s ? Rt : L)}
              </text>
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: inequalities on a number line ---------- */
const RELS: Rel[] = ['<', '<=', '>', '>=']
const RTEX: Record<Rel, string> = { '<': '<', '<=': '\\le', '>': '>', '>=': '\\ge' }
function IneqFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('functions-fig3', { a: 2, b: 1, c: 5, rel: '<' as Rel, t: -1 })
  const { a, b, c, rel, t } = st
  const sol = solveIneq(a, b, c, rel)
  const bound = sol.kind === 'bound' ? sol.x : 0
  const [gx] = useGlide([Math.max(-6.5, Math.min(6.5, bound))], 0.3)
  const right = sol.kind === 'bound' && (sol.rel === '>' || sol.rel === '>=')
  const strict = sol.kind === 'bound' && (sol.rel === '<' || sol.rel === '>')
  const ok = holds(a * t + b, c, rel)
  const lhs = sideTex(a, b)
  const zero = `0x ${b < 0 ? '-' : '+'} ${n2(Math.abs(b))}`
  const rows: string[] = [`${lhs} &${RTEX[rel]} ${n2(c)}`]
  if (sol.kind === 'bound') {
    if (b !== 0) rows.push(`${sideTex(a, 0)} &${RTEX[rel]} ${n2(c - b)} && \\text{${b > 0 ? 'subtract' : 'add'} ${n2(Math.abs(b))}}`)
    if (a !== 1) rows.push(`x &${sol.flipped ? `\\ca{${RTEX[sol.rel]}}` : RTEX[sol.rel]} ${n2(sol.x)} && \\text{divide by ${n2(a).replace("-", "−")}${sol.flipped ? ': flip!' : ''}}`)
  }
  const lines = sol.kind !== 'bound' ? `${zero} ${RTEX[rel]} ${n2(c)} \\quad \\text{${sol.kind === 'all' ? 'true for every x' : 'false for every x'}}` : `\\begin{aligned} ${rows.join(' \\\\ ')} \\end{aligned}`
  return (
    <Figure
      no={no}
      title="An inequality picks out a whole stretch of the number line"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="a\ \text{(multiplies } x)" value={a} min={-3} max={3} step={0.5} digits={1} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, a: v }))} />
          <Slider label="b\ \text{(added on)}" value={b} min={-5} max={5} step={1} digits={0} onChange={(v) => set((s) => ({ ...s, b: v }))} />
          <Slider label="c\ \text{(right-hand side)}" value={c} min={-5} max={5} step={1} digits={0} onChange={(v) => set((s) => ({ ...s, c: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(lines, true) }} />
          <div className="hint">{sol.kind === 'bound' && sol.flipped ? 'a is negative, so dividing by it reverses the inequality: the shaded side jumps across the boundary.' : 'Drag a below zero and watch the shaded side flip. Drag the test point to check any x.'}</div>
        </>
      }
      foot={<Seg value={rel} label="Relation" options={RELS.map((r) => ({ v: r, l: <M>{`${RTEX[r]}`}</M> }))} onChange={(v) => set((s) => ({ ...s, rel: v }))} />}
    >
      <div className="live" style={{ marginBottom: 6 }} dangerouslySetInnerHTML={{ __html: tex(`\\text{test } x = \\ca{${n2(t)}}:\\quad ${sideTex(a, b).replace(/x/g, `(\\ca{${n2(t)}})`)} = ${n2(a * t + b)} ${RTEX[rel]} ${n2(c)} \\;\\text{ is }\\; ${ok ? '\\cd{\\text{true}}' : '\\text{false}'}`) }} />
      <Plot dom={[-6.5, 6.5, -1, 1]} aspect={4.6} axes={false} grid={false} label={`Solution set of the inequality, test point ${n2(t)} is ${ok ? 'inside' : 'outside'}`}>
        {(s) => (
          <>
            <line x1={s.x(-6.4)} x2={s.x(6.4)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" strokeWidth={1.2} />
            {Array.from({ length: 13 }, (_, i) => i - 6).map((v) => (
              <g key={v}>
                <line x1={s.x(v)} x2={s.x(v)} y1={s.y(0) - 5} y2={s.y(0) + 5} stroke="var(--ink-4)" />
                <text x={s.x(v)} y={s.y(0) + 22} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
                  {String(v).replace('-', '−')}
                </text>
              </g>
            ))}
            {sol.kind === 'all' && <line x1={s.x(-6.4)} x2={s.x(6.4)} y1={s.y(0)} y2={s.y(0)} stroke="var(--cd)" strokeWidth={7} strokeOpacity={0.55} strokeLinecap="round" />}
            {sol.kind === 'bound' && (
              <>
                <line x1={s.x(gx)} x2={s.x(right ? 6.5 : -6.5)} y1={s.y(0)} y2={s.y(0)} stroke="var(--cd)" strokeWidth={7} strokeOpacity={0.55} />
                {Math.abs(bound) <= 6.5 && (
                  <>
                    <circle cx={s.x(gx)} cy={s.y(0)} r={7} fill={strict ? 'var(--sheet)' : 'var(--cd)'} stroke="var(--cd)" strokeWidth={2.2} />
                    <text x={s.x(gx)} y={s.y(0) - 16} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: 'var(--cd)' }}>
                      {n2(bound).replace('-', '−')}
                    </text>
                  </>
                )}
              </>
            )}
            <Handle s={s} x={t} y={0} r={6} shape="diamond" color={ok ? 'var(--cd)' : 'var(--ink-3)'} label="Test point" onMove={(x) => set((q) => ({ ...q, t: Math.round(x * 4) / 4 }))} />
          </>
        )}
      </Plot>
      <div className="hint" style={{ textAlign: 'center' }}>
        Green: every x that makes the statement true. {strict ? 'Open circle: the boundary itself is not included.' : sol.kind === 'bound' ? 'Filled circle: the boundary is included.' : ''}
      </div>
    </Figure>
  )
}

/* ---------- Figure 4: composition as two machines in series ---------- */
const PK: PieceKey[] = ['add1', 'dbl', 'sq', 'sub3']
const PT: Record<PieceKey, { plain: string; sub: (a: string) => string }> = {
  add1: { plain: 'x + 1', sub: (a) => `${a} + 1` },
  dbl: { plain: '2x', sub: (a) => (a === 'x' ? '2x' : `2(${a})`) },
  sq: { plain: 'x²', sub: (a) => (a === 'x' ? 'x^2' : `(${a})^2`) },
  sub3: { plain: 'x − 3', sub: (a) => `${a} - 3` },
}
function ComposeFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('functions-fig4', { g: 'add1' as PieceKey, f: 'sq' as PieceKey, x: 2 })
  const f = PIECES[st.f]
  const g = PIECES[st.g]
  const fg = compose(f, g)
  const gf = compose(g, f)
  const commute = [-2.5, -1, 0, 0.5, 1.7, 3].every((v) => Math.abs(fg(v) - gf(v)) < 1e-9)
  const row = (y0: number, [first, n1]: [PieceKey, string], [second, n2nd]: [PieceKey, string], mid: number, out: number, name: string, col: string) => {
    const box = (x0: number, k: PieceKey, nm: string) => (
      <g>
        <rect x={x0} y={y0 - 22} width={104} height={44} rx={8} fill="var(--sheet)" stroke="var(--ink-3)" strokeWidth={1.2} />
        <text x={x0 + 52} y={y0 + 6} textAnchor="middle" style={{ ...SERIF, fontSize: 15 }}>
          {nm}: {PT[k].plain}
        </text>
      </g>
    )
    const arr = (x0: number, x1: number) => <path d={`M${x0} ${y0} L${x1 - 6} ${y0} M${x1 - 12} ${y0 - 5} L${x1 - 4} ${y0} L${x1 - 12} ${y0 + 5}`} fill="none" stroke="var(--ink-4)" strokeWidth={1.4} />
    const val = (x0: number, v: number, c: string) => (
      <text x={x0} y={y0 + 6} textAnchor="middle" style={{ font: '600 16px var(--mono)', fill: c }}>
        {n2(v).replace('-', '−')}
      </text>
    )
    return (
      <g>
        {val(28, st.x, 'var(--ca)')}
        {arr(48, 86)}
        {box(86, first, n1)}
        {arr(190, 228)}
        {val(252, mid, 'var(--ce)')}
        {arr(276, 304)}
        {box(304, second, n2nd)}
        {arr(408, 440)}
        {val(470, out, col)}
        <text x={470} y={y0 + 28} textAnchor="middle" style={{ ...MONO, fontSize: 10.5 }}>
          {name}
        </text>
      </g>
    )
  }
  return (
    <Figure
      no={no}
      title="Composition: the output of one machine feeds the next"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\ca{x}\\text{ (input)}'} value={st.x} min={-3} max={3} step={0.1} digits={1} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, x: v }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned} f(g(x)) &= ${PT[st.f].sub(PT[st.g].sub('x'))} \\\\ g(f(x)) &= ${PT[st.g].sub(PT[st.f].sub('x'))} \\end{aligned}`, true),
            }}
          />
          <div style={{ fontSize: 12.5, color: 'var(--ink-3)' }}>g, the first machine</div>
          <Seg value={st.g} label="g" options={PK.map((k) => ({ v: k, l: <M>{PT[k].sub('x')}</M> }))} onChange={(v) => set((s) => ({ ...s, g: v }))} />
          <div style={{ fontSize: 12.5, color: 'var(--ink-3)' }}>f, the second machine</div>
          <Seg value={st.f} label="f" options={PK.map((k) => ({ v: k, l: <M>{PT[k].sub('x')}</M> }))} onChange={(v) => set((s) => ({ ...s, f: v }))} />
          <div className="hint">{commute ? 'These two happen to commute: both orders give the same function. That is the exception, not the rule.' : 'Different results: order matters. f(g(x)) runs g first, the innermost brackets.'}</div>
        </>
      }
    >
      <svg viewBox="0 0 520 168" width="100%" role="img" aria-label={`f(g(${n2(st.x)})) = ${n2(fg(st.x))}, g(f(${n2(st.x)})) = ${n2(gf(st.x))}`} style={{ display: 'block', maxWidth: 560, margin: '0 auto' }}>
        {row(42, [st.g, 'g'], [st.f, 'f'], g(st.x), fg(st.x), 'f(g(x))', 'var(--cd)')}
        {row(124, [st.f, 'f'], [st.g, 'g'], f(st.x), gf(st.x), 'g(f(x))', 'var(--cb)')}
      </svg>
      <Plot dom={[-3, 3, -5, 10]} aspect={2.3} maxH={250} label="Graphs of f(g(x)) and g(f(x))" xlabel="x">
        {(s) => (
          <>
            <line x1={s.x(st.x)} x2={s.x(st.x)} y1={s.y(-5)} y2={s.y(10)} stroke="var(--ca)" strokeOpacity={0.35} strokeDasharray="3 4" />
            <path d={fnPath(s, gf)} fill="none" stroke="var(--cb)" strokeWidth={2} strokeDasharray={commute ? '6 5' : undefined} />
            <path d={fnPath(s, fg)} fill="none" stroke="var(--cd)" strokeWidth={2} />
            {[
              [fg, 'var(--cd)', 'f(g(x))', -14],
              [gf, 'var(--cb)', 'g(f(x))', 18],
            ].map(([fn, c, lab, dy]) => {
              const h = fn as (x: number) => number
              const xl = [2.7, 2.2, 1.6, 1.1, 0.6, -0.6, -1.4, -2.2].find((v) => h(v) > -4.4 && h(v) < 9.2) ?? 0
              return (
                <g key={lab as string}>
                  <circle cx={s.x(st.x)} cy={s.y(h(st.x))} r={4.5} fill={c as string} />
                  <text x={s.x(xl)} y={s.y(h(xl)) + (dy as number)} textAnchor="middle" style={{ font: 'italic 500 13px var(--serif)', fill: c as string }}>
                    {lab as string}
                  </text>
                </g>
              )
            })}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export default function Functions() {
  return (
    <>
      <Question>People say a trained neural network is “just a function”. What does that mean, and what can you actually do with a function?</Question>

      <Section id="intuition" no="§1" title="Intuition: a machine with one rule">
        <p>
          A <em>variable</em> is a name for a number that can change, like <M>x</M> or <M>{'\\text{price}'}</M>. A <em>function</em> is a machine with a fixed rule: drop in a number, and
          exactly one number comes out. The rule <M>{'f(x) = 2x + 1'}</M> says “double the input, then add 1”.
        </p>
        <MB>{'f(\\ca{3}) = 2(\\ca{3}) + 1 = \\cd{7}'}</MB>
        <p>
          Read <M>{'f(3)'}</M> as “f of 3”: the output of machine <M>f</M> when the input is 3. It does not mean <M>f</M> times 3. To evaluate, replace every <M>x</M> in the rule with the{' '}
          <span className="c-a">input</span> (in brackets, so negatives behave) and work out the <span className="c-d">output</span>.
        </p>
      </Section>

      <Predict prompt={<>For <M>{'f(x) = x^2'}</M>, how many different inputs produce the output 4?</>} answer={1} options={['Exactly one', 'Exactly two', 'None']} reveal="Pick x², then set the input to 2 and to −2. Both arrows land on 4. A function may share outputs; what it may never do is give one input two outputs." />
      <MachineFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Formally, a function <M>{'f: A \\to B'}</M> assigns to <em>every</em> input in the set <M>A</M> <em>exactly one</em> output in the set <M>B</M>. Read the arrow as “goes from A to
          B”. The allowed inputs are the <strong>domain</strong>; the outputs actually reached are the <strong>range</strong>. In Figure 1, every blue input dot has one arrow, except 0 for{' '}
          <M>{'1/x'}</M>, which is outside the domain.
        </p>
        <p>
          In <M>{'f(x) = 2x + 1'}</M>, <M>x</M> is the input variable and 2 and 1 are constants. An <strong>equation</strong> is different: it is a statement that two expressions are
          equal, such as <M>{'2x + 1 = 7'}</M>. It is true for some values of <M>x</M> and false for others. <em>Solving</em> means finding the values that make it true: here, which input
          makes the machine output 7?
        </p>
      </Section>

      <Section id="solve" no="§3" title="Solving an equation: keep the balance">
        <p>
          Think of the equals sign as a balance that is level. Each <M>x</M> is a box of unknown weight and each number is that many unit weights. You may do anything you like as long
          as you do it to <em>both</em> pans and could undo it afterwards: the balance stays level and the solution does not change. The goal is a pan holding a single <M>x</M>.
        </p>
        <p>
          The slider tries a weight for <M>x</M>. Only the solution levels the beam, and it stays the solution after every step.
        </p>
      </Section>
      <BalanceFigure no="2" />

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Solve <M>{'3x + 4 = x + 10'}</M>, the first equation in Figure 2.
          </p>
          <ol>
            <li>
              Subtract <M>x</M> from both sides: <M>{'2x + 4 = 10'}</M>. Now <M>x</M> appears on one side only.
            </li>
            <li>
              Subtract 4 from both sides: <M>{'2x = 6'}</M>.
            </li>
            <li>
              Divide both sides by 2: <M>{'x = 3'}</M>.
            </li>
            <li>
              Check by substituting into the original: left <M>{'3(3) + 4 = 13'}</M>, right <M>{'3 + 10 = 13'}</M>. Equal, so <M>{'x = 3'}</M> is correct.
            </li>
          </ol>
          <p style={{ margin: 0 }}>In Figure 2, set the slider to 3: the beam is level at every step. Set it to 2 and the right side is heavier at every step.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§5" title="The general recipe for a linear equation">
        <p>
          A <em>linear</em> equation has <M>x</M> only to the first power. Every one can be rearranged into <M>{'\\ca{a}x + \\cb{b} = \\cb{c}'}</M> and solved once and for all:
        </p>
        <Steps
          rows={[
            ['\\ca{a}x + \\cb{b} = \\cb{c}', 'The equation, with a ≠ 0.'],
            ['\\ca{a}x + \\cb{b} - \\cb{b} = \\cb{c} - \\cb{b}', 'Subtract b from both sides. The balance stays level.'],
            ['\\ca{a}x = \\cb{c} - \\cb{b}', 'Simplify: b − b = 0.'],
            ['\\dfrac{\\ca{a}x}{\\ca{a}} = \\dfrac{\\cb{c} - \\cb{b}}{\\ca{a}}', 'Divide both sides by a. Allowed because a ≠ 0.'],
            ['x = \\dfrac{\\cb{c} - \\cb{b}}{\\ca{a}}', 'a/a = 1, leaving x alone. For 2x + 4 = 10 this gives (10 − 4)/2 = 3.'],
          ]}
        />
        <Deeper title="Why you may never multiply both sides by 0">
          <p>
            Multiplying both sides of <M>{'2x = 6'}</M> by 0 gives <M>{'0 = 0'}</M>, which is true for every <M>x</M>. The step is legal, but it throws away the information you needed. A
            step is only safe if it can be undone: subtracting 4 is undone by adding 4, dividing by 2 is undone by multiplying by 2. Multiplying by 0 cannot be undone, and dividing by
            an expression that might be 0 can silently lose a solution.
          </p>
        </Deeper>
      </Section>

      <Section id="inequalities" no="§6" title="Inequalities">
        <p>
          An inequality like <M>{'2x + 1 < 5'}</M> is true for a whole stretch of numbers, not just one. You solve it with the same balance moves, with one twist: multiplying or dividing
          both sides by a <em>negative</em> number reverses the direction of the sign.
        </p>
        <p>
          The reason is that multiplying by <M>{'-1'}</M> mirrors the number line. <M>{'2 < 3'}</M>, but <M>{'-2 > -3'}</M>: the order flips. Test it by dragging <M>a</M> below zero.
        </p>
      </Section>
      <IneqFigure no="3" />

      <Section id="compose" no="§7" title="Composition: machines in series">
        <p>
          Plug one machine’s output into another and you get a new function, the <strong>composition</strong> <M>{'f(g(x))'}</M>, also written <M>{'(f \\circ g)(x)'}</M>. Work from the
          inside out: first <M>g</M>, then <M>f</M>. With <M>{'g(x) = x + 1'}</M> and <M>{'f(x) = x^2'}</M>:
        </p>
        <MB>{'f(g(\\ca{2})) = f(\\ce{3}) = \\cd{9} \\qquad g(f(\\ca{2})) = g(\\ce{4}) = \\cd{5}'}</MB>
        <p>Same two machines, different order, different answer. The violet number is the value passed between the machines.</p>
      </Section>
      <ComposeFigure no="4" />

      <Section id="ml" no="§8" title="Where this appears in ML">
        <InML>
          <p>
            <strong>A model is a function.</strong> A trained model is a machine, for example <M>{'f: \\R^n \\to \\R'}</M>: <M>n</M> features in, one prediction out. Its <Term t="parameter">parameters</Term> are the
            constants in the rule. During training they are the unknowns we solve for; during prediction they are fixed.
          </p>
          <p>
            <strong>A network is a composition.</strong> A deep network is <M>{'f_3(f_2(f_1(\\vx)))'}</M>: each layer is a machine whose output feeds the next. ReLU, from Figure 1, sits
            between layers. Backpropagation is the chain rule applied to exactly this composition.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Decisions are inequalities.</strong> A linear classifier predicts class 1 when <M>{'\\vw\\cdot\\vx + b > 0'}</M>. The set of inputs that satisfy the inequality is the
            region assigned to class 1.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§9" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading f(x) as f times x.</strong> The brackets hold the input. <M>{'f(2)'}</M> is “f evaluated at 2”.
            </>,
            <>
              <strong>Dropping brackets on negatives.</strong> For <M>{'f(x) = x^2'}</M>, <M>{'f(-3) = (-3)^2 = 9'}</M>. Writing <M>{'-3^2'}</M> gives <M>{'-9'}</M>, because the square
              happens before the minus.
            </>,
            <>
              <strong>Doing a step to one term instead of one side.</strong> Dividing <M>{'2x + 4 = 10'}</M> by 2 gives <M>{'x + 2 = 5'}</M>, not <M>{'x + 4 = 5'}</M>. Every term on both
              sides is divided.
            </>,
            <>
              <strong>Forgetting the flip.</strong> From <M>{'-3x > 6'}</M>, dividing by <M>{'-3'}</M> gives <M>{'x < -2'}</M>. Keeping <M>{'>'}</M> gives <M>{'x > -2'}</M>, the wrong side of the boundary.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§10" title="Check your understanding">
        <NumQ id="eval" prompt={<>For <M>{'f(x) = 3x - 2'}</M>, compute <M>{'f(-4)'}</M>.</>} answer={-14} tol={0} hint="Replace x with (−4): 3 × (−4) − 2." solution={<M>{'3(-4) - 2 = -12 - 2 = -14'}</M>} />
        <NumQ
          id="solve"
          prompt={<>Solve <M>{'5x - 3 = 2x + 9'}</M> for <M>x</M>.</>}
          answer={4}
          tol={0}
          hint="Subtract 2x from both sides, then add 3 to both sides, then divide."
          solution={<M>{'3x - 3 = 9 \\Rightarrow 3x = 12 \\Rightarrow x = 4'}</M>}
        />
        <MCQ
          id="flip"
          prompt={<>Which set of numbers satisfies <M>{'-3x > 6'}</M>?</>}
          choices={[
            { t: <M>{'x > -2'}</M>, why: 'This forgets to flip. Test x = 0: −3(0) = 0, which is not greater than 6.' },
            { t: <M>{'x < -2'}</M>, ok: true, why: 'Dividing by −3 flips > to <. Check x = −3: −3(−3) = 9 > 6, true.' },
            { t: <M>{'x > 2'}</M>, why: 'The sign of the bound is wrong too. Test x = 3: −9 > 6 is false.' },
          ]}
        />
        <MCQ
          id="compose"
          prompt={<>With <M>{'f(x) = 2x'}</M> and <M>{'g(x) = x - 3'}</M>, what is <M>{'f(g(5))'}</M>?</>}
          choices={[
            { t: '4', ok: true, why: 'Inside first: g(5) = 2. Then f(2) = 4.' },
            { t: '7', why: 'That is g(f(5)) = 10 − 3: you ran f first. The inner function runs first.' },
            { t: '10', why: 'That is f(5) alone; g was never applied.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        A function can also be drawn. Plot every input against its output and the rule becomes a curve, with a slope you can measure and a shape you can shift and stretch.
      </Callout>
    </>
  )
}
