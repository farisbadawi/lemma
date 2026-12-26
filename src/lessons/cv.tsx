import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { cvCurve, cvFold, cvScores, fitOn, foldsOf, leakTrial, makeData, mseOn, pickDegree, splitIdx } from '../math/cv'
import { polyEval } from '../math/regularization'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, fnPath, pathOf, ticks } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

/* Colour key: blue = training data, violet = validation data, dark ink = test data and the truth,
   green = cross-validation scores and fitted curves, red = what you control, red = leaky estimates. */
const N = 40
const SEED = 3
const DEGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
const lbl = (fill: string, weight = 600, size = 11.5) => ({ font: `${weight} ${size}px var(--sans)`, fill })

function useWidth(min = 260) {
  const ref = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(600)
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(min, Math.floor(e.contentRect.width))))
    ro.observe(ref.current!)
    return () => ro.disconnect()
  }, [min])
  return [ref, W] as const
}

/* ---------------- Figure 1: one split ---------------- */

export function SplitFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cv-fig1', { fTrain: 0.6, fVal: 0.2, deg: 4, seed: 1, unlock: false })
  const pts = useMemo(() => makeData(SEED, N), [])
  const fresh = useMemo(() => makeData(SEED + 999, 1000), [])
  const freshIdx = useMemo(() => fresh.map((_, i) => i), [fresh])
  const fVal = Math.min(st.fVal, 0.95 - st.fTrain)
  const sp = splitIdx(N, st.fTrain, fVal, st.seed)
  const th = fitOn(pts, sp.train, st.deg)
  const [trE, vaE, teE] = [mseOn(pts, sp.train, th), mseOn(pts, sp.val, th), mseOn(pts, sp.test, th)]
  const actual = mseOn(fresh, freshIdx, th)
  // The same settings on 30 different random splits: how much does the validation score move?
  const strip = useMemo(
    () =>
      Array.from({ length: 30 }, (_, i) => {
        const s = splitIdx(N, st.fTrain, fVal, i + 1)
        const t = fitOn(pts, s.train, st.deg)
        return { seed: i + 1, val: mseOn(pts, s.val, t), actual: mseOn(fresh, freshIdx, t) }
      }),
    [pts, fresh, freshIdx, st.fTrain, fVal, st.deg],
  )
  const [ref, W] = useWidth()
  const sx = (v: number) => 14 + (Math.min(v, 0.6) / 0.6) * (W - 28)
  const blocks: [string, number, string][] = [['train', sp.train.length, 'var(--cb)'], ['validation', sp.val.length, 'var(--ce)'], ['test', sp.test.length, 'var(--ink-2)']]
  let at = 0
  return (
    <Figure
      no={no}
      title="One dataset, three jobs: train, validation, test"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{train share}" value={st.fTrain} min={0.3} max={0.8} step={0.05} color="var(--cb)" onChange={(v) => set((q) => ({ ...q, fTrain: v }))} />
          <Slider label="\text{validation share}" value={fVal} min={0.05} max={0.4} step={0.05} color="var(--ce)" onChange={(v) => set((q) => ({ ...q, fVal: v }))} />
          <Slider label="\text{degree } \ca{d}" value={st.deg} min={0} max={10} step={1} digits={0} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, deg: Math.round(v) }))} />
          <Readout
            rows={[
              [<Key c="cb">{'\\text{train MSE}'}</Key>, fmt(trE, 3)],
              [<Key c="ce">{'\\text{validation MSE}'}</Key>, fmt(vaE, 3)],
              [<M>{'\\text{test MSE}'}</M>, st.unlock ? fmt(teE, 3) : 'locked'],
            ]}
          />
          <Toggle checked={st.unlock} onChange={(b) => set((q) => ({ ...q, unlock: b }))}>Unlock the test set (once, at the end)</Toggle>
        </>
      }
      foot={
        <button className="btn" onClick={() => set((q) => ({ ...q, seed: (q.seed % 30) + 1 }))}>
          <Icon name="shuffle" size={13} /> Reshuffle the split
        </button>
      }
    >
      <div ref={ref} style={{ width: '100%' }}>
        <svg viewBox={`0 0 ${W} 34`} width={W} height={34} role="img" aria-label="Proportions of the train, validation and test sets">
          {blocks.map(([name, n, c]) => {
            const x = 2 + (at / N) * (W - 4)
            const w = (n / N) * (W - 4)
            at += n
            return (
              <g key={name}>
                <rect x={x} y={4} width={Math.max(0, w - 2)} height={26} rx={4} fill={c} opacity={0.88} style={{ transition: 'x .35s, width .35s' }} />
                {w > 70 && <text x={x + 8} y={21} style={lbl('var(--sheet)')}>{`${name} ${n}`}</text>}
              </g>
            )
          })}
        </svg>
      </div>
      <Plot dom={[-1, 1, -2, 2]} aspect={2} maxH={300} label="Data coloured by role, with the fit trained on the training set" xlabel="x" ylabel="y">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => polyEval(th, x))} fill="none" stroke="var(--cd)" strokeWidth={2.4} />
            {sp.test.map((i) => <rect key={'t' + i} x={s.x(pts[i].x) - 4} y={s.y(pts[i].y) - 4} width={8} height={8} rx={1.5} fill={st.unlock ? 'var(--ink-2)' : 'none'} stroke="var(--ink-3)" strokeWidth={1.3} opacity={st.unlock ? 1 : 0.5} style={{ transition: 'opacity .3s' }} />)}
            {sp.val.map((i) => <circle key={'v' + i} cx={s.x(pts[i].x)} cy={s.y(pts[i].y)} r={4.5} fill="var(--sheet)" stroke="var(--ce)" strokeWidth={2} />)}
            {sp.train.map((i) => <circle key={'r' + i} cx={s.x(pts[i].x)} cy={s.y(pts[i].y)} r={4.2} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.2} />)}
          </>
        )}
      </Plot>
      <svg viewBox={`0 0 ${W} 56`} width="100%" role="img" aria-label="Validation error on thirty different random splits">
        <text x={14} y={12} style={lbl('var(--ink-3)', 500, 11)}>validation MSE on 30 different random splits (same data, same model)</text>
        <line x1={14} x2={W - 14} y1={36} y2={36} stroke="var(--rule)" />
        {ticks(0, 0.6, 6).map((t) => <text key={t} x={sx(t)} y={52} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>{t}</text>)}
        {strip.map((d) => <circle key={d.seed} cx={sx(d.val)} cy={36} r={d.seed === st.seed ? 6 : 4} fill={d.seed === st.seed ? 'var(--ce)' : 'color-mix(in oklab, var(--ce) 40%, transparent)'} stroke={d.seed === st.seed ? 'var(--sheet)' : 'none'} strokeWidth={1.5} style={{ transition: 'cx .35s' }} />)}
        <line x1={sx(actual)} x2={sx(actual)} y1={24} y2={44} stroke="var(--ink)" strokeWidth={2} />
        <text x={sx(actual) + 5} y={27} style={lbl('var(--ink)', 500, 10.5)}>actual error of this fit</text>
      </svg>
    </Figure>
  )
}

/* ---------------- Figure 2: k-fold rotation ---------------- */

export function KFoldFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cv-fig2', { k: 5, deg: 4 })
  const [round, setRound] = useState(1)
  const [playing, setPlaying] = useState(false)
  const pts = useMemo(() => makeData(SEED, N), [])
  const folds = useMemo(() => foldsOf(N, st.k, SEED), [st.k])
  const res = useMemo(() => folds.map((_, i) => cvFold(pts, st.deg, folds, i)), [pts, folds, st.deg])
  const done = res.slice(0, round).map((r) => r.val)
  const mean = done.reduce((a, b) => a + b, 0) / done.length
  const cur = res[round - 1]
  const val = folds[round - 1]
  const step = () => setRound((r) => (r >= st.k ? (setPlaying(false), r) : r + 1))
  useLoop(step, playing, 1.2)
  const [ref, W] = useWidth()
  const rowH = st.k > 6 ? 16 : 22
  const gridW = W - 150
  const bw = gridW / N
  const maxS = Math.max(...res.map((r) => r.val), 0.05)
  return (
    <Figure
      no={no}
      title="k-fold cross-validation: every point takes one turn as validation"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cd{\\text{CV}} = \\frac{${done.map((v) => fmt(v, 3)).join(' + ')}}{${done.length}} = \\cd{${fmt(mean, 3)}}`, true) }} />
          <Slider label="\text{folds } \ca{k}" value={st.k} min={2} max={10} step={1} digits={0} color="var(--ca)" onChange={(v) => (setPlaying(false), setRound(1), set((q) => ({ ...q, k: Math.round(v) })))} />
          <Slider label="\text{degree } d" value={st.deg} min={0} max={10} step={1} digits={0} onChange={(v) => set((q) => ({ ...q, deg: Math.round(v) }))} />
          <Readout
            rows={[
              ['Round', `${round} of ${st.k}`],
              ['Trained on / scored on', `${cur.trainIdx.length} / ${val.length} points`],
              [<Key c="ce">{'\\text{MSE on this fold}'}</Key>, fmt(cur.val, 3)],
            ]}
          />
          <div className="hint">{round < st.k ? 'The final score is the average over all k rounds. Press Play to finish the rotation.' : `Done: all ${N} points were scored exactly once, by a model that had not seen them.`}</div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && round >= st.k && setRound(1), setPlaying(p))} onStep={step} onReset={() => (setPlaying(false), setRound(1), reset())} counter={`round ${round} of ${st.k}`} stepLabel="Next fold" />}
    >
      <div ref={ref} style={{ width: '100%' }}>
        <svg viewBox={`0 0 ${W} ${st.k * rowH + 26}`} width={W} height={st.k * rowH + 26} role="img" aria-label="Which fold is used for validation in each round, with its score">
          <text x={0} y={11} style={lbl('var(--ink-3)', 500, 11)}>round</text>
          <text x={gridW + 52} y={11} style={lbl('var(--cd)', 600, 11)}>fold MSE</text>
          {folds.map((_, r) => {
            const y = 18 + r * rowH
            const shown = r < round
            let off = 0
            return (
              <g key={r} style={{ opacity: shown ? 1 : 0.18, transition: 'opacity .35s' }}>
                <text x={14} y={y + rowH / 2 + 3} textAnchor="middle" style={lbl(r === round - 1 ? 'var(--ink)' : 'var(--ink-3)', 600, 11)}>{r + 1}</text>
                {folds.map((f, j) => {
                  const x = 32 + off * bw
                  off += f.length
                  return <rect key={j} x={x} y={y + 2} width={f.length * bw - 2} height={rowH - 5} rx={3} fill={j === r ? 'var(--ce)' : 'color-mix(in oklab, var(--cb) 55%, transparent)'} />
                })}
                {r === round - 1 && <rect x={30} y={y} width={N * bw + 2} height={rowH - 1} rx={4} fill="none" stroke="var(--ca)" strokeWidth={1.6} />}
                <rect x={gridW + 52} y={y + 3} width={shown ? (res[r].val / maxS) * 70 : 0} height={rowH - 7} rx={2} fill="var(--cd)" style={{ transition: 'width .4s' }} />
                {shown && <text x={gridW + 56 + (res[r].val / maxS) * 70} y={y + rowH / 2 + 3} style={{ font: '10.5px var(--mono)', fill: 'var(--ink-2)' }}>{fmt(res[r].val, 3)}</text>}
              </g>
            )
          })}
        </svg>
      </div>
      <Plot dom={[-1, 1, -2, 2]} aspect={2.1} maxH={280} label="The current round: fit on the training folds, residuals on the validation fold" xlabel="x" ylabel="y">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => polyEval(cur.th, x))} fill="none" stroke="var(--cd)" strokeWidth={2.4} />
            {val.map((i) => <line key={'e' + i} x1={s.x(pts[i].x)} x2={s.x(pts[i].x)} y1={s.y(pts[i].y)} y2={s.y(polyEval(cur.th, pts[i].x))} stroke="var(--ce)" strokeWidth={1.4} />)}
            {cur.trainIdx.map((i) => <circle key={'r' + i} cx={s.x(pts[i].x)} cy={s.y(pts[i].y)} r={4} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.2} />)}
            {val.map((i) => <circle key={'v' + i} cx={s.x(pts[i].x)} cy={s.y(pts[i].y)} r={4.8} fill="var(--sheet)" stroke="var(--ce)" strokeWidth={2} />)}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------------- Figure 3: choosing the degree ---------------- */

export function CurveFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cv-fig3', { k: 5, seed: SEED, truth: false })
  const pts = useMemo(() => makeData(st.seed, N), [st.seed])
  const fresh = useMemo(() => makeData(st.seed + 999, 2000), [st.seed])
  const curve = useMemo(() => cvCurve(pts, DEGS, foldsOf(N, st.k, st.seed), fresh), [pts, fresh, st.k, st.seed])
  const pick = pickDegree(curve)
  const trueBest = curve.reduce((b, r) => (r.test < b.test ? r : b)).deg
  const Y = 0.8
  const c = (v: number) => Math.min(v, Y * 1.2)
  return (
    <Figure
      no={no}
      title="Choosing the degree by cross-validation"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.k} label="Number of folds" options={[{ v: 2, l: 'k = 2' }, { v: 5, l: '5' }, { v: 10, l: '10' }, { v: N, l: 'n (leave one out)' }]} onChange={(k) => set((q) => ({ ...q, k }))} />
          <Readout
            rows={[
              ['Lowest CV error at degree', <span className="c-d">{pick.best}</span>],
              ['Simplest within one standard error', pick.oneSE],
              [<Key c="cd">{'\\text{CV error there}'}</Key>, fmt(curve[pick.best].cv, 3)],
              ['Actual error there (fresh data)', st.truth ? fmt(curve[pick.best].test, 3) : 'hidden'],
            ]}
          />
          <Toggle checked={st.truth} onChange={(b) => set((q) => ({ ...q, truth: b }))}>Show the actual error (normally unknowable)</Toggle>
          <div className="hint">Whiskers show one standard error of each CV mean.{st.truth ? ` On fresh data the best degree is ${trueBest}.` : ''}</div>
        </>
      }
      foot={
        <button className="btn" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
          <Icon name="shuffle" size={13} /> New dataset
        </button>
      }
    >
      <Plot dom={[-0.5, 10.5, 0, Y]} aspect={1.9} maxH={360} label="Cross-validation error against polynomial degree" xlabel="polynomial degree" ylabel="MSE">
        {(s) => (
          <>
            <rect x={s.x(pick.oneSE - 0.4)} y={s.y(Y)} width={s.x(pick.best + 0.4) - s.x(pick.oneSE - 0.4)} height={s.y(0) - s.y(Y)} fill="color-mix(in oklab, var(--cd) 8%, transparent)" />
            {st.truth && <path d={pathOf(s, curve.map((r) => [r.deg, c(r.test)]))} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeDasharray="5 4" />}
            <path d={pathOf(s, curve.map((r) => [r.deg, c(r.train)]))} fill="none" stroke="var(--cb)" strokeWidth={1.6} />
            {curve.map((r) => <line key={'se' + r.deg} x1={s.x(r.deg)} x2={s.x(r.deg)} y1={s.y(c(r.cv - r.se))} y2={s.y(c(r.cv + r.se))} stroke="var(--cd)" strokeWidth={1.2} />)}
            <path d={pathOf(s, curve.map((r) => [r.deg, c(r.cv)]))} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
            {curve.map((r) => <circle key={'cv' + r.deg} cx={s.x(r.deg)} cy={s.y(c(r.cv))} r={r.deg === pick.best ? 6 : 3.5} fill={r.deg === pick.best ? 'var(--sheet)' : 'var(--cd)'} stroke="var(--cd)" strokeWidth={2} />)}
            {curve.map((r) => r.cv > Y && <text key={'o' + r.deg} x={s.x(r.deg)} y={s.y(Y) + 12} textAnchor="middle" style={lbl('var(--cd)', 500, 10.5)}>↑{fmt(r.cv, 1)}</text>)}
            <text x={s.x(pick.best)} y={s.y(c(curve[pick.best].cv)) + 22} textAnchor="middle" style={lbl('var(--cd)')}>lowest CV</text>
            <text x={s.x(1.2)} y={s.y(c(curve[1].cv)) - 10} style={lbl('var(--cd)')}>cross-validation error</text>
            <text x={s.x(10.3)} y={s.y(c(curve[10].train)) - 7} textAnchor="end" style={lbl('var(--cb)')}>training error</text>
            {st.truth && <text x={s.x(10.3)} y={s.y(c(curve[10].test)) + 16} textAnchor="end" style={lbl('var(--ink)', 500)}>actual error</text>}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------------- Figure 4: leakage ---------------- */

type Kind = 'scale' | 'select'
const ROWS: { key: 'leaky' | 'clean' | 'actual'; label: string; color: string }[] = [
  { key: 'leaky', label: 'Leaky CV: preprocessing learned from all the data', color: 'var(--neg)' },
  { key: 'clean', label: 'Clean CV: preprocessing learned inside each fold', color: 'var(--cd)' },
  { key: 'actual', label: 'Actual error on fresh data', color: 'var(--ink)' },
]
const START = 12
const MAXRUNS = 60
const runs = (kind: Kind, n: number) => Array.from({ length: n }, (_, i) => leakTrial(kind, i + 1))

export function LeakFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('cv-fig4', { kind: 'select' as Kind })
  const [trials, setTrials] = useState(() => runs(st.kind, START))
  const [playing, setPlaying] = useState(false)
  const step = () => setTrials((t) => (t.length >= MAXRUNS ? (setPlaying(false), t) : [...t, leakTrial(st.kind, t.length + 1)]))
  useLoop(step, playing, 8)
  const avg = (f: (t: (typeof trials)[number]) => number) => trials.reduce((s, t) => s + f(t), 0) / trials.length
  const m = { leaky: avg((t) => t.leaky), clean: avg((t) => t.clean), actual: avg((t) => t.actual) }
  const base = avg((t) => t.baseline)
  const all = trials.flatMap((t) => [t.leaky, t.clean, t.actual])
  const lo = Math.min(...all) * 0.9
  const hi = Math.max(...all, base) * 1.06
  const [ref, W] = useWidth()
  const x = (v: number) => 14 + ((v - lo) / (hi - lo)) * (W - 28)
  const H = 3 * 58 + 30
  const beat = trials.filter((t) => t.leaky < t.baseline).length
  const switchKind = (k: Kind) => (setPlaying(false), set({ kind: k }), setTrials(runs(k, START)))
  return (
    <Figure
      no={no}
      title="Data leakage: preprocessing that peeks at the validation fold"
      actions={<Seg value={st.kind} label="Preprocessing step" options={[{ v: 'scale', l: 'Standardize features' }, { v: 'select', l: 'Select features' }]} onChange={switchKind} />}
      side={
        <>
          <Readout
            rows={[
              [<span style={{ color: 'var(--neg)' }}>Leaky CV estimate</span>, fmt(m.leaky, 3)],
              [<Key c="cd">{'\\text{Clean CV estimate}'}</Key>, fmt(m.clean, 3)],
              ['Actual error', fmt(m.actual, 3)],
              ['Always guess the average', fmt(base, 3)],
            ]}
          />
          <div className="hint">
            {st.kind === 'select' ? (
              <>The target is pure noise, so no model can beat guessing. Yet the leaky estimate claimed it did in <b>{beat} of {trials.length}</b> datasets.</>
            ) : (
              <>The leaky and clean dots sit on top of each other: a feature's mean and spread say almost nothing about the labels, so this leak barely moves the score.</>
            )}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && trials.length >= MAXRUNS && setTrials(runs(st.kind, START)), setPlaying(p))} onStep={step} onReset={() => (setPlaying(false), setTrials(runs(st.kind, START)))} counter={`${trials.length} datasets`} stepLabel="One more dataset" />}
    >
      <div ref={ref} style={{ width: '100%' }}>
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label="Leaky and clean cross-validation estimates against actual error, one dot per dataset">
          <line x1={x(base)} x2={x(base)} y1={8} y2={H - 26} stroke="var(--ink-4)" strokeDasharray="4 4" />
          <text x={x(base) + 4} y={H - 30} style={lbl('var(--ink-3)', 500, 10.5)}>always guess the average</text>
          {ROWS.map((row, r) => {
            const y = 40 + r * 58
            return (
              <g key={row.key}>
                <text x={14} y={y - 16} style={lbl(row.color, 600, 11.5)}>{row.label}</text>
                <line x1={14} x2={W - 14} y1={y} y2={y} stroke="var(--rule)" />
                {trials.map((t, i) => <circle key={i} cx={x(t[row.key])} cy={y + (((i * 7) % 11) - 5) * 1.4} r={3.4} fill={row.color} opacity={0.45} />)}
                <line x1={x(m[row.key])} x2={x(m[row.key])} y1={y - 11} y2={y + 11} stroke={row.color} strokeWidth={3} strokeLinecap="round" style={{ transition: 'x1 .3s, x2 .3s' }} />
              </g>
            )
          })}
          {ticks(lo, hi, 6).map((t) => <text key={t} x={x(t)} y={H - 8} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>{t}</text>)}
          <text x={W - 14} y={H - 8} textAnchor="end" style={{ font: 'italic 500 12px var(--serif)', fill: 'var(--ink-2)' }}>MSE</text>
        </svg>
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <KFoldFigure />
    <LeakFigure />
  </>
)

function WorkedNumbers() {
  const cv = useMemo(() => cvScores(makeData(SEED, N), 4, foldsOf(N, 5, SEED)), [])
  return (
    <p style={{ margin: 0 }}>
      Figure 2 at its defaults (k = 5, degree 4) produces fold scores <M>{cv.scores.map((v) => fmt(v, 3)).join(',\\ ')}</M>. Their mean is{' '}
      <M>{`\\cd{${fmt(cv.mean, 3)}}`}</M> and the standard error is <M>{fmt(cv.se, 3)}</M>. Step through all five rounds and compare with the live equation.
    </p>
  )
}

const Row = ({ children }: { children: ReactNode }) => <li>{children}</li>

export default function CrossValidation() {
  return (
    <>
      <Question>How can you tell how well a model will do on data it has never seen, using only the data you already have?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Error on the training data is a flattering score: a flexible model can memorize it (the bias and variance lesson showed training error falling forever). The honest move is to
          hide some data from the model and score it there. In practice the data get three jobs.
        </p>
        <p>
          The <span className="c-b">training set</span> fits the <Term t="parameter">parameters</Term>. The <span className="c-e">validation set</span> compares candidate models and
          picks <Term t="hyper">hyperparameters</Term> such as the degree. The <strong>test set</strong> is locked away and used once, at the very end, for the number you report.
        </p>
      </Section>

      <Predict
        prompt={<>Leave everything as it is and press Reshuffle a few times. Same data, same model type, same split sizes. How much will the violet validation error move?</>}
        answer={1}
        options={['Barely at all', 'Noticeably: one small validation set gives a noisy score', 'It cannot change, the data are the same']}
        reveal="It jumps around a lot: the strip under the plot shows 30 different splits. With only 8 validation points, which 8 you happen to get matters. Raise the validation share and the dots draw together, but the training set shrinks. Cross-validation is the way out of this trade."
      />
      <SplitFigure no="1" />

      <Section id="kfold" no="§2" title="k-fold cross-validation">
        <p>
          Instead of one split, cut the data into <M>{'\\ca{k}'}</M> equal folds. Train on <M>{'k - 1'}</M> of them, score on the one left out, and rotate until every fold has been left
          out once. Every point is used for validation exactly once and for training <M>{'k-1'}</M> times.
        </p>
        <MB>{'\\cd{\\text{CV}} = \\frac{1}{\\ca{k}}\\sum_{i=1}^{\\ca{k}} \\text{MSE}_i, \\qquad \\text{MSE}_i = \\frac{1}{|F_i|}\\sum_{j \\in F_i} \\big(\\hat f^{(-i)}(\\cb{x_j}) - \\cb{y_j}\\big)^2'}</MB>
        <p>
          Read it as: the cross-validation score is the average of the <M>k</M> fold scores. Each fold score is the <Term t="mse">mean squared error</Term> on fold <M>{'F_i'}</M> (the set
          of points in fold <M>i</M>, of size <M>{'|F_i|'}</M>), made by <M>{'\\hat f^{(-i)}'}</M>, the model trained on everything except fold <M>i</M>.
        </p>
        <KFoldFigure no="2" />
        <p>
          The spread of the fold scores matters too. Their standard deviation divided by <M>{'\\sqrt{k}'}</M> is the <strong>standard error</strong> of the CV mean: a rough size for how
          far the average could be off. To compare two models, score both on the same folds and look at the fold by fold differences: a small gap that shows up in every fold can be real.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>4-fold CV gives fold scores 0.12, 0.20, 0.09 and 0.15.</p>
          <ol>
            <Row>
              Mean: <M>{'(0.12 + 0.20 + 0.09 + 0.15)/4 = 0.56/4 = \\cd{0.14}'}</M>.
            </Row>
            <Row>
              Deviations from the mean: <M>{'-0.02,\\ 0.06,\\ -0.05,\\ 0.01'}</M>; squares <M>{'0.0004 + 0.0036 + 0.0025 + 0.0001 = 0.0066'}</M>.
            </Row>
            <Row>
              Standard deviation (dividing by <M>{'k - 1 = 3'}</M>): <M>{'\\sqrt{0.0066/3} = \\sqrt{0.0022} \\approx 0.047'}</M>.
            </Row>
            <Row>
              Standard error: <M>{'0.047/\\sqrt4 \\approx 0.023'}</M>. So the CV score is <M>{'0.14 \\pm 0.02'}</M>.
            </Row>
          </ol>
          <WorkedNumbers />
        </Worked>
      </Section>

      <Section id="choose" no="§4" title="Choosing a model, and why the test set stays locked">
        <p>
          To pick the degree, compute the CV score for each candidate and take the lowest. A popular, more cautious variant is the <strong>one-standard-error rule</strong>: take the
          simplest model whose score is within one standard error of the best (the shaded band). Then refit the winner on all the training data.
        </p>
        <CurveFigure no="3" />
        <p>
          Reveal the actual error and two things stand out. CV follows the real error down and its lowest point lands close to the real best degree. But it is pessimistic for flexible models, badly so at degree 10. A wiggly fit goes far wrong at a held-out point near the edge of the data, and each CV model trains on
          only <M>{'(k-1)/k'}</M> of the data. Try k = 2: half-size training sets make high degrees look much worse than they are.
        </p>
        <p>
          The score of the winner, though, is biased the other way: picking the lowest of several noisy scores favours whichever got lucky. Here is why, in four lines.
        </p>
        <Steps
          rows={[
            ['V_m = E_m + \\text{noise}_m', 'Each model m’s validation score is its true error E_m plus random noise from the particular validation data.'],
            ['\\E[V_m] = E_m', 'One score on its own is unbiased: the noise averages to zero.'],
            ['\\min_m V_m \\le V_{m^\\star}', 'm* is the truly best model. The smallest score is at most the score of any particular model, including m*.'],
            ['\\E[\\min_m V_m] \\le \\E[V_{m^\\star}] = \\min_m E_m', 'Average both sides: the winning score is, on average, lower than the best true error. Choosing made it optimistic.'],
          ]}
        />
        <p>That optimism is the reason for a separate test set. It plays no part in any choice, so its score stays an honest estimate. Use it once.</p>
      </Section>

      <Section id="leakage" no="§5" title="Data leakage">
        <p>
          <strong>Leakage</strong> means information from the validation or test data sneaks into training. A classic route is preprocessing: standardizing features, filling gaps or
          picking features using the <em>whole</em> dataset, and only then running CV. Every validation fold has then already been seen.
        </p>
        <p>
          Figure 4 runs both versions on many datasets. <strong>Standardize</strong>: five useful features on very different scales, then ridge regression. <strong>Select</strong>: 100
          features and a target that are all pure noise; keep the 10 features most correlated with the target, then fit. Each dot is one dataset.
        </p>
        <LeakFigure no="4" />
        <p>
          The two leaks are very different in size. Standardizing with all the data shares only each feature's mean and spread, which carry almost no information about the labels: the
          score barely moves. Selecting features with all the labels shares the labels themselves: the leaky CV says the model beats guessing, while on new data it is worse than guessing.
          The clean version, which redoes the selection inside every training fold, gets the truth. You rarely know in advance how big a leak is, so the rule is the same for both: every
          step that learns from data goes inside the fold.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Pipelines.</strong> Libraries bundle preprocessing and model into one object and cross-validate the whole thing, so scaling and feature selection are refitted inside
            each fold automatically. Hyperparameter search (grid or random search) is CV run over many candidates.
          </p>
          <p>
            <strong>Splits that respect structure.</strong> Time series are split by time (train on the past, validate on the future), never shuffled. Rows from the same patient, user or
            photo session go in the same fold, or the model is scored on near-copies of its training data.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Large models.</strong> When one training run is expensive, a single held-out validation set replaces k-fold CV, and benchmark test sets must be kept out of the
            training data, which is a live problem for models trained on web-scale text.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Peeking at the test set.</strong> Every decision made after looking at test error (another degree, another feature) turns it into a validation set, and it becomes
              optimistic.
            </>,
            <>
              <strong>Preprocessing before splitting.</strong> Fit scalers, imputers and feature selectors on the training part of each fold only. Figure 4 shows the worst case.
            </>,
            <>
              <strong>Shuffling data that has an order or groups.</strong> Random folds on time series or on repeated measurements of the same person put near-duplicates on both sides of
              the split.
            </>,
            <>
              <strong>Treating the CV score as exact.</strong> It has a standard error. A small difference between two models may be noise, so check whether it holds up fold by fold before you prefer one.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="cvmean"
          prompt={<>5-fold CV gives fold MSEs 0.30, 0.26, 0.34, 0.28 and 0.32. What is the CV score?</>}
          answer={0.3}
          tol={0.001}
          hint="The CV score is the plain average of the fold scores."
          solution={<M>{'(0.30 + 0.26 + 0.34 + 0.28 + 0.32)/5 = 1.50/5 = 0.30'}</M>}
        />
        <NumQ
          id="fits"
          prompt={<>You compare 6 polynomial degrees with 10-fold CV, then refit the winning degree on all the data. How many models are fitted in total?</>}
          answer={61}
          tol={0}
          hint="Each degree needs one fit per fold. Then add the final refit."
          solution={<M>{'6 \\times 10 + 1 = 61'}</M>}
        />
        <MCQ
          id="whytest"
          prompt={<>You already used CV to pick the degree. Why report the score on a separate test set instead of the best CV score?</>}
          choices={[
            { t: 'The CV score of the chosen model is optimistic, because it won a comparison', ok: true, why: 'The minimum of several noisy scores is biased low (§4). The test set took no part in the choice, so its score is unbiased.' },
            { t: 'CV scores are always pessimistic, so the test score is higher', why: 'CV can be slightly pessimistic for one fixed model, but selecting the minimum pushes the winner’s score the other way.' },
            { t: 'The test set is larger than the validation folds', why: 'Size is not the issue; it is whether the data took part in any decision.' },
          ]}
        />
        <MCQ
          id="leak"
          prompt={<>Which of these is data leakage?</>}
          choices={[
            { t: 'Standardizing each training fold with its own mean and spread, then applying those to the validation fold', why: 'That is the correct, leak-free way.' },
            { t: 'Choosing the 20 features most correlated with the target on the full dataset, then running 5-fold CV', ok: true, why: 'The selection used the labels of every validation fold. Figure 4 shows this can make pure noise look predictive.' },
            { t: 'Shuffling independent rows before cutting them into folds', why: 'For independent rows this is standard practice; it only breaks down for ordered or grouped data.' },
            { t: 'Using the validation score to choose λ', why: 'That is exactly what validation data are for. The leak would be choosing λ on the test set.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Cross-validation tells you how to estimate a score honestly. The next question is which score: for classifiers, accuracy can mislead, and metrics, thresholds, ROC curves and
        calibration each tell a different part of the story.
      </Callout>
    </>
  )
}
