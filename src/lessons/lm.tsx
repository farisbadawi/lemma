import { useState } from 'react'
import { CORPUS, VOCAB, clean, filterDist, nextDist, order, perplexity, sampleIndex, trainBigram } from '../math/lm'
import { entropy } from '../math/ml'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const MODEL = trainBigram(CORPUS)
const START = 'the light'
const V = VOCAB.length
const ix = (c: string) => VOCAB.indexOf(c)
const show = (c: string) => (c === ' ' ? '␣' : c)
const tch = (c: string) => (c === ' ' ? '\\text{space}' : `\\text{“${c}”}`)

/* Worked-example numbers, read straight from the counts so they always match the figure. */
const WK = (() => {
  const a = ix('t')
  const row = MODEL.counts[a]
  const N = MODEL.totals[a]
  const nh = row[ix('h')]
  const ns = row[ix(' ')]
  const sq = row.reduce((s, c) => s + c * c, 0)
  return { N, nh, ns, sq, distinct: row.filter((c) => c > 0).length }
})()

/** Sorted probabilities after temperature, with the T = 1 outline, the cumulative curve and the top-k / top-p cut. Bars are keyed by character, so they slide when the ranking changes. */
function SortedBars({ raw, f, k, P, pick }: { raw: number[]; f: ReturnType<typeof filterDist>; k: number; P: number; pick: number | null }) {
  const W = 560
  const H = 214
  const pl = 30
  const pr = 8
  const pt = 12
  const pb = 24
  const nz = f.sorted.filter((i) => f.tempered[i] > 1e-12)
  const n = Math.max(10, nz.length)
  const bw = (W - pl - pr) / n
  const y = (v: number) => pt + (1 - v) * (H - pt - pb)
  const kept = nz.filter((i) => f.final[i] > 0).length
  let c = 0
  const cum = nz.map((i) => (c += f.afterK[i]))
  const cumPts = [[pl, y(0)], ...cum.map((v, r) => [pl + (r + 1) * bw, y(v)])]
  const byK = kept === Math.min(k, nz.length) && k < nz.length
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }} role="img" aria-label={`Next-character probabilities, sorted. ${kept} of ${nz.length} kept.`}>
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={pl} x2={W - pr} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
          <text x={pl - 5} y={y(t) + 3.5} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
            {t}
          </text>
        </g>
      ))}
      {VOCAB.map((ch, i) => {
        const r = nz.indexOf(i)
        if (r < 0) return null
        const on = f.final[i] > 0
        return (
          <g key={ch} style={{ transform: `translateX(${pl + r * bw}px)`, transition: 'transform 420ms var(--ease)' }}>
            <rect
              x={bw * 0.16}
              y={pt}
              width={bw * 0.68}
              height={H - pt - pb}
              rx={2}
              fill={on ? 'var(--cb)' : 'var(--ink-4)'}
              fillOpacity={on ? 0.8 : 0.35}
              style={{ transformBox: 'fill-box', transformOrigin: 'bottom', transform: `scaleY(${Math.max(0.004, f.tempered[i])})`, transition: 'transform 360ms var(--ease), fill-opacity 200ms' }}
            />
            <line x1={bw * 0.1} x2={bw * 0.9} y1={y(raw[i])} y2={y(raw[i])} stroke="var(--ink)" strokeWidth={1.2} strokeOpacity={0.55} />
            {pick === i && <path d={`M${bw / 2 - 5} ${y(f.tempered[i]) - 9}h10l-5 6z`} fill="var(--ink)" />}
            <text x={bw / 2} y={H - 8} textAnchor="middle" style={{ font: `${pick === i ? 700 : 500} 12px var(--mono)`, fill: on ? 'var(--ink)' : 'var(--ink-4)' }}>
              {show(ch)}
            </text>
          </g>
        )
      })}
      <path d={cumPts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('')} fill="none" stroke="var(--ce)" strokeWidth={1.5} />
      {cumPts.slice(1).map((p, r) => (
        <circle key={r} cx={p[0]} cy={p[1]} r={2} fill="var(--ce)" />
      ))}
      <text x={cumPts[Math.min(2, cumPts.length - 1)][0] + 4} y={y(cum[Math.min(1, cum.length - 1)] ?? 0) - 6} style={{ font: '10.5px var(--sans)', fill: 'var(--ce)' }}>
        running total
      </text>
      {P < 1 && (
        <g>
          <line x1={pl} x2={W - pr} y1={y(P)} y2={y(P)} stroke="var(--ca)" strokeDasharray="4 4" strokeWidth={1} />
          <text x={W - pr} y={y(P) - 4} textAnchor="end" style={{ font: '10.5px var(--sans)', fill: 'var(--ca)' }}>
            top-p = {fmt(P, 2)}
          </text>
        </g>
      )}
      {kept < nz.length && (
        <g style={{ transform: `translateX(${pl + kept * bw}px)`, transition: 'transform 300ms var(--ease)' }}>
          <line x1={0} x2={0} y1={pt - 4} y2={H - pb} stroke="var(--ca)" strokeWidth={1.6} />
          <text x={5} y={pt + 22} style={{ font: '600 10.5px var(--sans)', fill: 'var(--ca)' }}>
            {byK ? `top-k cut (k = ${k})` : 'top-p cut'}
          </text>
          <text x={5} y={pt + 35} style={{ font: '10px var(--sans)', fill: 'var(--ink-3)' }}>
            never sampled
          </text>
        </g>
      )}
    </svg>
  )
}

/** The final distribution laid end to end on [0, 1]. A uniform random number u is the needle; the segment it lands in is the next character. */
function Ribbon({ q, u, pick }: { q: number[]; u: number | null; pick: number | null }) {
  const W = 560
  const y0 = 20
  const h = 28
  const [gu] = useGlide([u ?? 0], 0.0005, 520)
  const o = order(q).filter((i) => q[i] > 0)
  let x = 0
  return (
    <svg viewBox={`0 0 ${W} 66`} width="100%" style={{ display: 'block', marginTop: 6 }} role="img" aria-label={u === null ? 'Sampling ribbon' : `u = ${u.toFixed(2)} lands on ${show(VOCAB[pick ?? 0])}`}>
      {o.map((i, r) => {
        const w = q[i] * W
        const el = (
          <g key={i}>
            <rect x={x} y={y0} width={Math.max(0.5, w - 1)} height={h} fill="var(--cb)" fillOpacity={pick === i ? 0.95 : r % 2 ? 0.45 : 0.65} stroke={pick === i ? 'var(--ink)' : 'none'} strokeWidth={1.5} style={{ transition: 'fill-opacity 250ms' }} />
            {w > 14 && (
              <text x={x + w / 2} y={y0 + h / 2 + 4.5} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: 'var(--sheet)' }}>
                {show(VOCAB[i])}
              </text>
            )}
          </g>
        )
        x += w
        return el
      })}
      <text x={0} y={y0 + h + 14} style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
        0
      </text>
      <text x={W} y={y0 + h + 14} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
        1
      </text>
      {u !== null && (
        <g style={{ transform: `translateX(${gu * W}px)` }}>
          <line x1={0} x2={0} y1={y0 - 6} y2={y0 + h + 4} stroke="var(--ca)" strokeWidth={2} />
          <path d="M-5 6h10l-5 7z" fill="var(--ca)" />
          <text x={gu > 0.85 ? -8 : 8} y={11} textAnchor={gu > 0.85 ? 'end' : 'start'} style={{ font: '600 11px var(--sans)', fill: 'var(--ca)' }}>
            u = {u.toFixed(3)}
          </text>
        </g>
      )}
    </svg>
  )
}

type Run = { text: string; ctx: string; u: number | null; pick: number | null }
const FRESH: Run = { text: START, ctx: START[START.length - 1], u: null, pick: null }
const SPRE: Record<string, { T: number; k: number; P: number }> = {
  Plain: { T: 1, k: V, P: 1 },
  Cold: { T: 0.3, k: V, P: 1 },
  Hot: { T: 1.6, k: V, P: 1 },
  'Top-3': { T: 1, k: 3, P: 1 },
  'Nucleus 0.8': { T: 1, k: V, P: 0.8 },
}

export function SamplerFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lm-sampler', { T: 1, k: V, P: 1, seed: 1 })
  const [run, setRun] = useState<Run>(FRESH)
  const [playing, setPlaying] = useState(false)
  const raw = nextDist(MODEL, run.ctx)
  const f = filterDist(raw, st.T, st.k, st.P)
  const step = () =>
    setRun((r) => {
      const ctx = r.text[r.text.length - 1]
      const q = filterDist(nextDist(MODEL, ctx), st.T, st.k, st.P).final
      const u = mulberry32(st.seed * 7919 + r.text.length)()
      const pick = sampleIndex(q, u)
      return { text: r.text + VOCAB[pick], ctx, u, pick }
    })
  useLoop(() => (run.text.length > 400 ? setPlaying(false) : step()), playing, 6)
  const tune = (patch: Partial<typeof st>) => (set((s) => ({ ...s, ...patch })), setRun((r) => ({ ...r, u: null, pick: null })))
  const gen = run.text.length - START.length
  const pp = gen > 0 ? perplexity(MODEL, run.text.slice(START.length - 1)) : null
  const from = Math.max(0, run.text.length - 190)
  const ctxAt = run.u === null ? run.text.length - 1 : run.text.length - 2
  const nzCount = raw.filter((v) => v > 0).length
  return (
    <Figure
      no={no}
      title="Generate text one character at a time"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset(), setRun(FRESH))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="T\ \text{(temperature)}" value={st.T} min={0.1} max={2} step={0.05} color="var(--ca)" onChange={(T) => tune({ T })} />
          <Slider label="\text{top-}k" value={st.k} min={1} max={V} step={1} digits={0} color="var(--ca)" onChange={(k) => tune({ k })} />
          <Slider label="\text{top-}p" value={st.P} min={0.05} max={1} step={0.01} color="var(--ca)" onChange={(P) => tune({ P })} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}p(x\\mid ${tch(run.ctx)}) &= \\frac{N(${tch(run.ctx)}\\,x)}{${MODEL.totals[ix(run.ctx)]}}\\\\ q_i &= \\frac{p_i^{1/T}}{\\sum_j p_j^{1/T}},\\quad T = ${fmt(st.T, 2)}\\\\ \\text{kept} &= ${f.kept} \\text{ of } ${nzCount}\\text{ seen}${run.u !== null && run.pick !== null ? `\\\\ u &= ${fmt(run.u, 3)} \\Rightarrow ${tch(VOCAB[run.pick])},\\ q = ${fmt(f.final[run.pick], 3)}` : ''}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              ['Characters generated', gen],
              [<>Entropy of <M>q</M></>, `${fmt(entropy(f.final), 2)} bits`],
              ['Perplexity of the generated text', pp ? fmt(pp.pp, 2) : '…'],
            ]}
          />
          <div className="hint">Perplexity is scored by the unfiltered model. Cold sampling earns a low score by repeating the model’s favourite path, which is not the same as writing well.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} stepLabel="Draw one" onReset={() => (setPlaying(false), setRun(FRESH))} counter={`seed ${st.seed}`} />
          <Seg value="" label="Sampling presets" options={Object.keys(SPRE).map((x) => ({ v: x, l: x }))} onChange={(x) => tune(SPRE[x])} />
          <button className="btn ghost" onClick={() => (set((s) => ({ ...s, seed: s.seed + 1 })), setRun(FRESH))}>
            <Icon name="shuffle" size={13} /> New seed
          </button>
        </>
      }
    >
      <div style={{ font: '500 16px/1.65 var(--mono)', whiteSpace: 'pre-wrap', wordBreak: 'break-all', minHeight: 58, padding: '10px 12px', background: 'var(--paper-2)', borderRadius: 6 }} aria-live="polite">
        {run.text
          .slice(from)
          .split('')
          .map((ch, j) => {
            const i = from + j
            const isCtx = i === ctxAt
            const isNew = run.u !== null && i === run.text.length - 1
            return (
              <span
                key={i}
                style={{
                  color: i < START.length ? 'var(--ink-3)' : 'var(--ink)',
                  background: isNew ? 'color-mix(in oklab, var(--ca) 22%, transparent)' : isCtx ? 'color-mix(in oklab, var(--cb) 18%, transparent)' : undefined,
                  borderBottom: isCtx ? '2px solid var(--cb)' : undefined,
                  borderRadius: 2,
                }}
              >
                {ch}
              </span>
            )
          })}
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', margin: '12px 0 2px', fontSize: 13 }}>
        <span>
          Next character after <b className="c-b">“{show(run.ctx)}”</b>, sorted. Black ticks: the raw counts (T = 1).
        </span>
      </div>
      <SortedBars raw={raw} f={f} k={st.k} P={st.P} pick={run.pick} />
      <div style={{ fontSize: 13, marginTop: 10 }}>{run.u === null ? 'Sampling ribbon: the kept probabilities laid end to end. Press Draw one.' : 'The needle u is a uniform random number; the segment it lands in is the character drawn.'}</div>
      <Ribbon q={f.final} u={run.u} pick={run.pick} />
    </Figure>
  )
}

/* ---------- Chain rule and perplexity of any text ---------- */
const TPRE: Record<string, string> = { 'Like the story': 'the keeper lit the lamp.', Reversed: 'eht repeek til eht pmal.', 'Rare pairs': 'the quiz was fuzzy.' }

export function PerplexityFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lm-ppl', { text: TPRE['Like the story'], alpha: 0.1 })
  const txt = clean(st.text).slice(0, 44)
  const r = perplexity(MODEL, txt, st.alpha)
  const bits = r.steps.map((s) => -Math.log2(s.p))
  const fin = bits.filter(Number.isFinite)
  const ymax = Math.max(6, Math.ceil(Math.max(0, ...fin) + 0.5))
  const W = 560
  const H = 210
  const pl = 30
  const pb = 26
  const pt = 12
  const n = txt.length
  const cw = (W - pl - 6) / Math.max(n, 12)
  const y = (v: number) => pt + (1 - Math.min(v, ymax) / ymax) * (H - pt - pb)
  const terms = r.steps.slice(0, 3).map((s) => `\\log_2 p(${tch(s.ch)}\\mid ${tch(s.prev)})`)
  const vals = bits.slice(0, 3).map((b) => (Number.isFinite(b) ? fmt(-b, 2) : '-\\infty'))
  const total = bits.reduce((a, b) => a + b, 0)
  return (
    <Figure
      no={no}
      title="The chain rule, one prediction at a time"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <label style={{ fontSize: 13, display: 'block', marginBottom: 4 }} htmlFor="lm-text">
            Text to score
          </label>
          <input
            id="lm-text"
            value={st.text}
            maxLength={44}
            onChange={(e) => set((s) => ({ ...s, text: e.target.value }))}
            style={{ width: '100%', font: '14px var(--mono)', padding: '6px 8px', border: '1px solid var(--rule)', borderRadius: 6, background: 'var(--sheet)', color: 'var(--ink)', boxSizing: 'border-box' }}
          />
          <Slider label="\alpha\ \text{(smoothing)}" value={st.alpha} min={0} max={1} step={0.01} color="var(--ca)" onChange={(alpha) => set((s) => ({ ...s, alpha }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\log_2 P &= ${terms.join(' + ')} + \\dots\\\\ &= ${vals.join(' + ').replace(/\+ -/g, '- ')} - \\dots\\\\ &= ${Number.isFinite(total) ? fmt(-total, 1) : '-\\infty'}\\text{ bits}\\\\ \\text{PP} &= 2^{${Number.isFinite(total) ? fmt(total, 1) : '\\infty'}/${r.n}} = ${fmt(r.pp, 2)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              ['Predictions scored', r.n],
              ['Bits per character', Number.isFinite(r.bits) ? fmt(r.bits, 2) : '∞'],
              [<b>Perplexity</b>, <b>{Number.isFinite(r.pp) ? fmt(r.pp, 2) : '∞'}</b>],
              ['Uniform guessing', `${V}`],
            ]}
          />
        </>
      }
      foot={
        <>
          <Seg value="" label="Example texts" options={Object.keys(TPRE).map((x) => ({ v: x, l: x }))} onChange={(x) => set((s) => ({ ...s, text: TPRE[x] }))} />
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }} role="img" aria-label={`Surprisal of each character. Perplexity ${fmt(r.pp, 2)}.`}>
        {[0, ymax / 2, ymax].map((t) => (
          <g key={t}>
            <line x1={pl} x2={W - 6} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
            <text x={pl - 5} y={y(t) + 3.5} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
              {t}
            </text>
          </g>
        ))}
        <text x={pl + 2} y={pt - 2} style={{ font: '10px var(--sans)', fill: 'var(--ink-3)' }}>
          bits of surprise
        </text>
        {txt.split('').map((ch, i) => {
          const b = i === 0 ? null : bits[i - 1]
          const inf = b !== null && !Number.isFinite(b)
          const x = pl + i * cw
          return (
            <g key={i}>
              {b !== null && (
                <rect
                  x={x + cw * 0.14}
                  y={inf ? pt : y(b)}
                  width={cw * 0.72}
                  height={inf ? H - pb - pt : H - pb - y(b)}
                  rx={1.5}
                  fill={inf ? 'none' : 'var(--cb)'}
                  fillOpacity={0.75}
                  stroke={inf ? 'var(--neg)' : 'none'}
                  strokeDasharray="3 2"
                  style={{ transition: 'y 300ms var(--ease), height 300ms var(--ease)' }}
                />
              )}
              {inf && (
                <text x={x + cw / 2} y={pt + 12} textAnchor="middle" style={{ font: '600 11px var(--sans)', fill: 'var(--neg)' }}>
                  ∞
                </text>
              )}
              <text x={x + cw / 2} y={H - 8} textAnchor="middle" style={{ font: `${i === 0 ? 400 : 600} 12px var(--mono)`, fill: i === 0 ? 'var(--ink-3)' : 'var(--ink)' }}>
                {show(ch)}
              </text>
            </g>
          )
        })}
        {Number.isFinite(r.bits) && (
          <g style={{ transform: `translateY(${y(r.bits)}px)`, transition: 'transform 300ms var(--ease)' }}>
            <line x1={pl} x2={W - 6} y1={0} y2={0} stroke="var(--cd)" strokeWidth={1.4} strokeDasharray="5 4" />
            <text x={W - 8} y={-5} textAnchor="end" style={{ font: '600 11px var(--sans)', fill: 'var(--cd)' }}>
              average {fmt(r.bits, 2)} bits, so PP = 2^{fmt(r.bits, 2)} = {fmt(r.pp, 2)}
            </text>
          </g>
        )}
      </svg>
      <div className="hint" style={{ marginTop: 6 }}>
        Each bar sits over the character it predicts and measures <M>{'-\\log_2 p(x_t\\mid x_{t-1})'}</M>. The first character is given, so it has no bar. Type anything; set <M>\alpha</M> to 0 to
        see what one unseen pair does.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SamplerFigure />
    <PerplexityFigure />
  </>
)

export default function LanguageModels() {
  const pTh = WK.nh / WK.N
  const pTs = WK.ns / WK.N
  return (
    <>
      <Question>A language model only ever predicts the next symbol. How does that one skill produce whole paragraphs, and how do we score how good the model is?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          An autoregressive model writes one symbol at a time. Given everything written so far, it outputs a probability for every possible next symbol; we draw one, append it, and repeat.
          “Autoregressive” means its own outputs become its next inputs.
        </p>
        <p>
          The simplest such model looks back just one character, and it is trained by counting. Our built-in story about a lighthouse keeper has {CORPUS.length.toLocaleString('en-US')} characters;
          after “t” comes “h” {WK.nh} times out of {WK.N}. Everything else in this lesson (temperature, top-k, top-p, perplexity) works unchanged for GPT-sized transformers predicting tokens.
        </p>
      </Section>

      <Predict
        prompt="Choose the Cold preset (temperature 0.3) and press Play. What will the generated text look like?"
        answer={1}
        options={['Like the story, only more varied', 'The same few words over and over', 'Random letters']}
        reveal="Low temperature piles almost all probability onto the single most likely next character, so the model keeps retracing its favourite path. Then try Hot."
      />
      <SamplerFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write a text as symbols <M>{'x_1, x_2, \\dots, x_N'}</M> and <M>{'x_{<t}'}</M> for everything before position <M>t</M>. Any probability of a whole sequence splits exactly into next-symbol
          predictions (derived in §4):
        </p>
        <MB>{'P(x_1,\\dots,x_N) = \\prod_{t=1}^{N} P(x_t \\mid x_{<t})'}</MB>
        <p>
          Read: “the chance of the whole text is the chance of the first symbol, times the chance of the second given the first, and so on”. <M>{'\\prod'}</M> multiplies the terms the way{' '}
          <M>{'\\sum'}</M> adds them, and <M>{'P(a\\mid b)'}</M> is a <Term t="conditional">conditional probability</Term>.
        </p>
        <p>
          <strong>The bigram model</strong> assumes only the previous character matters and estimates it by counting pairs:
        </p>
        <MB>{'P(x_t\\mid x_{<t}) \\approx p(x_t\\mid x_{t-1}) = \\frac{N(x_{t-1}\\,x_t)}{N(x_{t-1}\\,\\cdot\\,)}'}</MB>
        <p>
          Read: “of all the times the previous character appeared, what fraction was followed by this one”. A transformer drops the one-character assumption and reads the whole context, but it
          still ends in a probability for every next token, so everything below applies to it.
        </p>
        <p>
          <strong>Temperature</strong> reshapes the distribution before drawing. With <M>{'\\ca{T}>0'}</M>:
        </p>
        <MB>{'q_i = \\frac{p_i^{1/\\ca{T}}}{\\sum_j p_j^{1/\\ca{T}}} = \\text{softmax}\\Big(\\frac{\\log p_i}{\\ca{T}}\\Big)'}</MB>
        <p>
          Read: “raise every probability to the power <M>{'1/T'}</M>, then rescale so they add to 1”. <M>{'T<1'}</M> exaggerates the gaps (the leader grows), <M>{'T>1'}</M> shrinks them, and{' '}
          <M>{'T\\to 0'}</M> always picks the top symbol. The order never changes. Written on logits, this is the same <Term t="temperature">temperature</Term> as in softmax.
        </p>
        <p>
          <strong>Top-k</strong> keeps the <M>k</M> most probable symbols. <strong>Top-p</strong> (nucleus sampling) sorts the symbols and keeps the shortest run from the top whose probabilities add
          to at least <M>p</M>. Both then rescale the survivors to sum to 1. Top-p adapts: after “q” the nucleus may be one letter, after a space it holds many.
        </p>
        <p>
          <strong>Drawing</strong> uses one uniform random number <M>{'u\\in[0,1)'}</M>: lay the kept probabilities end to end and take the symbol whose segment contains <M>u</M> (the ribbon). A
          symbol with probability 0.3 owns 30% of the ribbon, so it is drawn 30% of the time.
        </p>
        <p>
          <strong>Perplexity</strong> scores a model on a text of <M>n</M> predictions:
        </p>
        <MB>{'\\text{PP} = \\exp\\!\\Big(-\\frac1n\\sum_{t} \\ln p(x_t\\mid x_{t-1})\\Big) = \\Big(\\prod_t p(x_t\\mid x_{t-1})\\Big)^{-1/n}'}</MB>
        <p>
          Read: “the average surprise per symbol, turned back into a count of options”. A model with perplexity 7 is as unsure, on average, as someone choosing uniformly among 7 symbols.
          Guessing uniformly among all {V} symbols gives exactly {V}.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Reset Figure 1. The text ends in “t”, so the bars show what follows “t”.</p>
          <ol>
            <li>
              Counts: “t” is followed by something {WK.N} times; by “h” {WK.nh} times and by a space {WK.ns} times. So <M>{`p(\\text{h}\\mid\\text{t}) = ${WK.nh}/${WK.N} = ${fmt(pTh, 3)}`}</M> and{' '}
              <M>{`p(\\text{space}\\mid\\text{t}) = ${WK.ns}/${WK.N} = ${fmt(pTs, 3)}`}</M>. These are the two tallest bars.
            </li>
            <li>
              Top-k = 2 keeps those two and rescales: <M>{`${WK.nh}/${WK.nh + WK.ns} = ${fmt(WK.nh / (WK.nh + WK.ns), 3)}`}</M> and <M>{`${WK.ns}/${WK.nh + WK.ns} = ${fmt(WK.ns / (WK.nh + WK.ns), 3)}`}</M>.
            </li>
            <li>
              Top-p = 0.7 instead: the running total is <M>{fmt(pTh, 3)}</M> after “h” and <M>{fmt(pTh + pTs, 3)}</M> after the space, which first reaches 0.7. Same two survivors.
            </li>
            <li>
              Temperature 0.5 instead: square every count and rescale. The squares of the {WK.distinct} counts add to {WK.sq.toLocaleString('en-US')}, so “h” rises to{' '}
              <M>{`${WK.nh}^2/${WK.sq} = ${fmt((WK.nh * WK.nh) / WK.sq, 3)}`}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Set each control in turn and compare with the bar heights and the “kept” line.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the chain rule is exact">
        <p>Start from the definition of conditional probability, <M>{'P(B\\mid A) = P(A, B)/P(A)'}</M>, and peel off one symbol at a time.</p>
        <Steps
          rows={[
            ['P(A, B) = P(A)\\,P(B\\mid A)', 'Multiply the definition through by P(A).'],
            ['P(x_1,x_2,x_3) = P(x_1,x_2)\\,P(x_3\\mid x_1,x_2)', 'Use A = (x₁, x₂) and B = x₃.'],
            ['= P(x_1)\\,P(x_2\\mid x_1)\\,P(x_3\\mid x_1,x_2)', 'Apply the same rule to P(x₁, x₂).'],
            ['P(x_1,\\dots,x_N) = \\prod_{t=1}^{N} P(x_t\\mid x_{<t})', 'Repeat N times. No assumption has been made yet: this holds for any sequence.'],
            ['\\log P(x_1,\\dots,x_N) = \\sum_{t=1}^{N} \\log P(x_t\\mid x_{<t})', 'Logs turn the product into a sum. A product of 1,400 numbers near 0.15 is about 10⁻¹¹⁵³, too small for a computer; the sum of logs is fine.'],
            ['\\approx \\sum_{t} \\log p(x_t\\mid x_{t-1})', 'The bigram assumption is the only approximation: forget everything but the previous symbol.'],
          ]}
        />
        <p>
          Divide that sum by <M>n</M>, flip the sign and exponentiate, and you have perplexity. Figure 2 draws each term as a bar: the bars are the <Term t="surprisal">surprisals</Term>{' '}
          <M>{'-\\log_2 p'}</M>, their sum is <M>{'-\\log_2 P'}</M>, and their average sets the perplexity.
        </p>
        <PerplexityFigure no="2" />
        <Deeper title="Why counting is the best fit">
          <p>
            Training maximizes the log-probability of the corpus. For the rows after one character <M>a</M>, that is <M>{'\\sum_b N(ab)\\log p_b'}</M> with the constraint{' '}
            <M>{'\\sum_b p_b = 1'}</M>. Add the constraint with a multiplier <M>\lambda</M> and set each derivative to zero:
          </p>
          <Steps
            rows={[
              ['\\mathcal J = \\sum_b N(ab)\\log p_b + \\lambda\\Big(1 - \\sum_b p_b\\Big)', 'Objective plus the constraint (a Lagrange multiplier).'],
              ['\\frac{\\partial \\mathcal J}{\\partial p_b} = \\frac{N(ab)}{p_b} - \\lambda = 0 \\;\\Rightarrow\\; p_b = \\frac{N(ab)}{\\lambda}', 'The derivative of log p is 1/p.'],
              ['\\sum_b p_b = 1 \\;\\Rightarrow\\; \\lambda = N(a\\,\\cdot\\,) \\;\\Rightarrow\\; p_b = \\frac{N(ab)}{N(a\\,\\cdot\\,)}', 'Sum both sides over b. The best probabilities are the observed fractions.'],
            ]}
          />
          <p>
            A transformer maximizes the same log-probability, which means minimizing the cross-entropy. It uses gradient descent because there is no closed-form solution. Smoothing adds a small number <M>\alpha</M> to every count, which trades a little fit for never
            assigning probability exactly 0.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Almost every chat model runs Figure 1’s loop.</strong> The context is thousands of tokens and the vocabulary has tens to hundreds of thousands of entries, but each step is still: distribution, filter,
            draw, append. Temperature and top-p are the knobs exposed by model APIs.
          </p>
          <p>
            <strong>Training is next-token prediction.</strong> The loss is the average of <M>{'-\\ln p(x_t\\mid x_{<t})'}</M> over a huge corpus, the <Term t="ce">cross-entropy</Term>. Its
            exponential is the perplexity, so lowering the loss and lowering perplexity are the same goal.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Greedy decoding loops.</strong> Always taking the top token tends to fall into repetitions much like the Cold preset’s “the the the”. Sampling with moderate temperature or
            a nucleus avoids this.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>“Temperature changes what the model knows.”</strong> It only reshapes the output at drawing time. The counts are untouched and the ranking of symbols never changes.
            </>,
            <>
              <strong>“Top-p = 0.9 keeps 90% of the symbols.”</strong> It keeps the most likely symbols until their probabilities add to 0.9. When the model is confident that can be a single
              symbol.
            </>,
            <>
              <strong>Comparing perplexities across tokenizers.</strong> Perplexity per token depends on what a token is. Compare models with different vocabularies in bits per character or per byte.
            </>,
            <>
              <strong>Reading low perplexity on generated text as quality.</strong> Cold samples score low because they repeat the model’s favourite path. Perplexity is meant for real, held-out text.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="lm-temp"
          prompt={<>A model gives <M>{'p = (0.5, 0.3, 0.2)'}</M>. At temperature <M>{'T = 0.5'}</M>, what is the new probability of the first symbol? Three decimals.</>}
          answer={0.658}
          tol={0.003}
          hint="1/T = 2, so square each probability, then divide by the total of the squares."
          solution={<M>{'\\frac{0.25}{0.25 + 0.09 + 0.04} = \\frac{0.25}{0.38} \\approx 0.658'}</M>}
        />
        <NumQ
          id="lm-ppl"
          prompt="A model assigns probabilities 0.5, 0.25 and 0.125 to the three characters it had to predict. What is its perplexity on this text?"
          answer={4}
          tol={0.002}
          hint="Multiply the three probabilities, then raise the product to the power −1/3."
          solution={<M>{'(0.5\\cdot0.25\\cdot0.125)^{-1/3} = (1/64)^{-1/3} = 4'}</M>}
        />
        <MCQ
          id="lm-topp"
          prompt={<>Top-p = 0.7 is applied to <M>{'p = (0.5, 0.3, 0.2)'}</M>. What distribution is sampled?</>}
          choices={[
            { t: '(0.5, 0.3, 0.2), nothing removed', why: 'The running total reaches 0.8 ≥ 0.7 after two symbols, so the third is cut.' },
            { t: '(0.625, 0.375, 0)', ok: true, why: 'Keep 0.5 and 0.3 (total 0.8, the first total to reach 0.7), then rescale: 0.5/0.8 and 0.3/0.8.' },
            { t: '(1, 0, 0)', why: 'One symbol only reaches 0.5, short of 0.7.' },
            { t: '(0.5, 0.2, 0)', why: 'Top-p keeps the most probable symbols in order and rescales them to sum to 1.' },
          ]}
        />
        <MCQ
          id="lm-chain"
          prompt="Which statement about P(x₁, …, x_N) = ∏ P(x_t | x_<t) is true?"
          choices={[
            { t: 'It is exact for any sequence; the bigram model’s approximation comes later', ok: true, why: 'The chain rule follows from the definition of conditional probability alone. Approximation enters only when P(x_t | x_<t) is replaced by p(x_t | x_{t−1}).' },
            { t: 'It assumes each symbol is independent of the others', why: 'Independence would give ∏ P(x_t) with no conditioning. The chain rule keeps all the dependence.' },
            { t: 'It holds only for language, not for other sequences', why: 'It holds for any sequence of random variables: audio samples, pixels in order, stock prices.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The bigram model rests on a Markov assumption: the next step depends only on the current state. Markov decision processes keep that assumption and add actions and rewards, which starts
        the reinforcement-learning track.
      </Callout>
    </>
  )
}
