import { useMemo, useState, type CSSProperties } from 'react'
import { XBANK, ZBANK, dLogitDx, dProb, dStar, dStep, gStep, ganInit, genPdf, genX, histogram, realPdf, round, valueAtOptimum, type GanState, type GenKind, type RealKind } from '../math/gan'
import { normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const LO = -5
const HI = 5
const BINS = 50
const LR_D = 1
const LR_G = 0.05
const lbl = (c: string, size = 13): CSSProperties => ({ font: `italic 600 ${size}px var(--serif)`, fill: c })
const small: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }

/** Histogram as one closed step outline, so overlapping histograms stay readable. */
function stepPath(s: Scale, h: number[]) {
  const w = (HI - LO) / h.length
  let d = `M${s.x(LO)} ${s.y(0)}`
  h.forEach((v, i) => (d += `L${s.x(LO + i * w)} ${s.y(v)}L${s.x(LO + (i + 1) * w)} ${s.y(v)}`))
  return d + `L${s.x(HI)} ${s.y(0)}Z`
}

type Init = { real: RealKind; kind: GenKind; seed: number }

/* ---------- Figures 1 and 3: the live game ---------- */
export function GameFigure({ no, store, init, title }: { no?: string; store: string; init: Init; title: string }) {
  const [st, set, reset] = usePersistent(store, { ...init, k: 2, dstar: false })
  const [game, setGame] = useState<GanState>(() => ganInit(st.kind, st.seed))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(15)
  const restart = (kind = st.kind, seed = st.seed) => (setPlaying(false), setGame(ganInit(kind, seed)))
  const step = () => setGame((g) => round(g, st.real, st.k, LR_D, LR_G, true))
  useLoop(step, playing, speed)
  const real = useMemo(() => XBANK(st.real), [st.real])
  const fake = ZBANK.slice(0, 900).map((z) => genX(game.kind, game.th, z))
  const hr = useMemo(() => histogram(real, LO, HI, BINS), [real])
  const hf = histogram(fake, LO, HI, BINS)
  const kde = fake.slice(0, 250)
  const pdReal = (x: number) => realPdf(st.real, x)
  const meanD = (xs: number[]) => xs.reduce((s, x) => s + dProb(game.D, x), 0) / xs.length
  const last = game.hist[game.hist.length - 1]
  const probes = ZBANK.slice(0, 16).map((z, i) => ({ x: genX(game.kind, game.th, z), y: -0.05 - 0.06 * ((i * 7) % 4) }))
  const left = fake.filter((x) => x < 0).length / fake.length
  return (
    <Figure
      no={no}
      title={title}
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart(init.kind, init.seed))}>
          <Icon name="reset" size={13} /> Defaults
        </button>
      }
      side={
        <>
          <Readout
            rows={[
              ['Round', String(game.t)],
              [<Key c="cb">{'\\overline{D(x_{\\text{real}})}'}</Key>, fmt(meanD(real.slice(0, 300)), 3)],
              [<Key c="ca" name="Average score given to fakes">{'\\overline{D(G(z))}'}</Key>, fmt(meanD(fake.slice(0, 300)), 3)],
              [<Key c="ce">{'D\\text{ loss}'}</Key>, last ? fmt(last.d, 3) : '…'],
              [<Key c="ca">{'G\\text{ loss}'}</Key>, last ? fmt(last.g, 3) : '…'],
              ['Fakes with x < 0', `${Math.round(left * 100)}%`],
            ]}
          />
          <Plot dom={[0, Math.max(40, game.hist.length), 0, 2]} aspect={1.7} maxH={150} label="Discriminator and generator losses" xlabel="D step" grid={false}>
            {(s) => (
              <>
                {[2 * Math.log(2), Math.log(2)].map((v) => (
                  <line key={v} x1={s.x(0)} x2={s.x(s.dom[1])} y1={s.y(v)} y2={s.y(v)} stroke="var(--ink-4)" strokeDasharray="3 4" />
                ))}
                <path d={pathOf(s, game.hist.map((h, i) => [i, h.d]))} fill="none" stroke="var(--ce)" strokeWidth={1.4} />
                <path d={pathOf(s, game.hist.map((h, i) => [i, h.g]))} fill="none" stroke="var(--ca)" strokeWidth={1.4} />
                <text x={s.x(s.dom[1]) - 4} y={s.y(2 * Math.log(2)) - 4} textAnchor="end" style={small}>
                  2 ln 2
                </text>
                <text x={s.x(s.dom[1]) - 4} y={s.y(Math.log(2)) - 4} textAnchor="end" style={small}>
                  ln 2
                </text>
              </>
            )}
          </Plot>
          <div className="hint">
            Dashed lines: the losses at the ideal end point, where <M>{'D \\equiv \\tfrac12'}</M>. Each round is {st.k} discriminator step{st.k > 1 ? 's' : ''} then one generator step, each on a
            fresh batch of 64.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => restart()} speed={speed} onSpeed={setSpeed} counter={`round ${game.t}`} stepLabel="Round" />
          <button className="btn" disabled={playing} onClick={() => setGame((g) => dStep(g, st.real, LR_D))}>
            D step
          </button>
          <button className="btn" disabled={playing} onClick={() => setGame((g) => gStep(g, LR_G, true))}>
            G step
          </button>
          <Seg value={st.real} label="Real data" options={[{ v: 'one', l: 'One bump' }, { v: 'two', l: 'Two bumps' }]} onChange={(real) => (set((s) => ({ ...s, real })), restart())} />
          <Seg value={st.kind} label="Generator" options={[{ v: 'linear', l: 'G = a·z + b' }, { v: 'mlp', l: 'Small MLP' }]} onChange={(kind) => (set((s) => ({ ...s, kind })), restart(kind))} />
          <Seg value={st.k} label="D steps per round" options={[1, 2, 5].map((k) => ({ v: k, l: `k = ${k}` }))} onChange={(k) => set((s) => ({ ...s, k }))} />
          <button className="btn ghost" onClick={() => (set((s) => ({ ...s, seed: s.seed + 1 })), restart(st.kind, st.seed + 1))}>
            <Icon name="shuffle" size={13} /> New initialization
          </button>
          <Toggle checked={st.dstar} onChange={(dstar) => set((s) => ({ ...s, dstar }))}>
            Optimal D*
          </Toggle>
        </>
      }
    >
      <Plot dom={[LO, HI, -0.3, 1.08]} aspect={1.75} maxH={430} label="Real and generated histograms with the discriminator curve" xlabel="x" grid={false}>
        {(s) => {
          const xD = HI - 0.6
          return (
            <>
              <path d={stepPath(s, hr)} fill="color-mix(in oklab, var(--cb) 16%, transparent)" stroke="var(--cb)" strokeWidth={1} />
              <path d={stepPath(s, hf)} fill="color-mix(in oklab, var(--ca) 16%, transparent)" stroke="var(--ca)" strokeWidth={1} />
              <line x1={s.x(LO)} x2={s.x(HI)} y1={s.y(0.5)} y2={s.y(0.5)} stroke="var(--ink-4)" strokeDasharray="2 4" />
              <text x={s.x(LO) + 6} y={s.y(0.5) - 5} style={small}>
                D = ½: cannot tell
              </text>
              {st.dstar && <path d={fnPath(s, (x) => dStar(pdReal(x), genPdf(game.kind, game.th, x, kde)))} fill="none" stroke="var(--ce)" strokeWidth={1.2} strokeDasharray="5 4" />}
              <path d={fnPath(s, (x) => dProb(game.D, x))} fill="none" stroke="var(--ce)" strokeWidth={2.4} />
              <text x={s.x(xD)} y={s.y(dProb(game.D, xD)) - 8} textAnchor="middle" style={lbl('var(--ce)', 14)}>
                D(x)
              </text>
              <line x1={s.x(LO)} x2={s.x(HI)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
              <text x={s.x(LO) + 6} y={s.y(-0.27)} style={small}>
                fakes, pushed along D's slope
              </text>
              {probes.map((p, i) => {
                const pr = dProb(game.D, p.x)
                const len = Math.max(-0.9, Math.min(0.9, 0.35 * (1 - pr) * dLogitDx(game.D, p.x)))
                return (
                  <g key={i}>
                    {Math.abs(len) > 0.03 && <Arrow s={s} from={[p.x, p.y]} to={[p.x + len, p.y]} color="var(--cc)" width={1.4} head={6} />}
                    <circle cx={s.x(p.x)} cy={s.y(p.y)} r={3} fill="var(--ca)" />
                  </g>
                )
              })}
              <text x={s.x(st.real === 'one' ? 1.5 : 2)} y={s.y(Math.max(...hr) + 0.05)} textAnchor="middle" style={lbl('var(--cb)')}>
                real
              </text>
              {(() => {
                const i = hf.indexOf(Math.max(...hf))
                const x = LO + (i + 0.5) * ((HI - LO) / BINS)
                return (
                  <text x={s.x(x)} y={Math.max(s.y(1.03), s.y(hf[i]) - 8)} textAnchor="middle" style={lbl('var(--ca)')}>
                    generated
                  </text>
                )
              })()}
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: the optimal discriminator and what the generator really minimises ---------- */
export function OptimalFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('gan-fig2', { m: 0.5, s: 0.6, x: 1.5 })
  const pd = (x: number) => realPdf('one', x)
  const pg = (x: number) => normalPdf(x, st.m, st.s)
  const a = pd(st.x)
  const b = pg(st.x)
  const D = dStar(a, b)
  const V = valueAtOptimum(pd, pg)
  const curve = useMemo(() => Array.from({ length: 81 }, (_, i) => -5 + i / 8).map((m) => [m, valueAtOptimum(pd, (x) => normalPdf(x, m, st.s), -10, 10, 1200).jsd]), [st.s]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Figure
      no={no}
      title="The best discriminator, and the distance the generator is really shrinking"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="m\ \text{(generator mean)}" value={st.m} min={-4.5} max={4.5} step={0.05} color="var(--ca)" onChange={(m) => set((q) => ({ ...q, m }))} />
          <Slider label="s\ \text{(generator spread)}" value={st.s} min={0.25} max={2} step={0.05} color="var(--ca)" onChange={(s) => set((q) => ({ ...q, s }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\ce{D^*(${fmt(st.x)})} = \\frac{\\cb{p_{\\text{data}}}}{\\cb{p_{\\text{data}}} + \\ca{p_g}} = \\frac{\\cb{${fmt(a, 3)}}}{\\cb{${fmt(a, 3)}} + \\ca{${fmt(b, 3)}}} = \\ce{${fmt(D, 3)}}`, true),
            }}
          />
          <Readout
            rows={[
              [<>Value of the game <M>{'V(D^*, G)'}</M></>, fmt(V.V, 3)],
              [<>Its lowest possible value <M>{'-\\log 4'}</M></>, fmt(-Math.log(4), 3)],
              [<Key c="cd">{'\\mathrm{JSD}(p_{\\text{data}}\\|p_g)'}</Key>, fmt(Math.max(0, V.jsd), 3)],
            ]}
          />
          <div className="hint">
            <M>{'V = -\\log 4 + 2\\,\\mathrm{JSD}'}</M>. Match the bumps (<M>{'m = 1.5,\\ s = 0.6'}</M>) and JSD hits 0. Drag the grey probe to read <M>{'D^*'}</M> anywhere.
          </div>
        </>
      }
    >
      <Plot dom={[-5, 5, -0.04, 1.08]} aspect={1.9} maxH={330} label="Data and generator densities with the optimal discriminator" xlabel="x" grid={false}>
        {(s) => {
          const area = (f: (x: number) => number) => pathOf(s, [[-5, 0], ...Array.from({ length: 241 }, (_, i) => [-5 + i / 24, f(-5 + i / 24)]), [5, 0]])
          return (
            <>
              <path d={area(pd)} fill="color-mix(in oklab, var(--cb) 16%, transparent)" stroke="var(--cb)" strokeWidth={1.2} />
              <path d={area(pg)} fill="color-mix(in oklab, var(--ca) 16%, transparent)" stroke="var(--ca)" strokeWidth={1.2} />
              <path d={fnPath(s, (x) => dStar(pd(x), pg(x)))} fill="none" stroke="var(--ce)" strokeWidth={2.2} />
              <text x={s.x(4.6)} y={s.y(dStar(pd(4.6), pg(4.6))) - 7} textAnchor="end" style={lbl('var(--ce)', 14)}>
                D*(x)
              </text>
              <text x={s.x(1.5)} y={s.y(pd(1.5)) - 7} textAnchor="middle" style={lbl('var(--cb)')}>
                real data
              </text>
              <text x={s.x(st.m)} y={Math.max(s.y(1.04), s.y(pg(st.m)) - 7)} textAnchor="middle" style={lbl('var(--ca)')}>
                generated data
              </text>
              <line x1={s.x(st.x)} x2={s.x(st.x)} y1={s.y(0)} y2={s.y(D)} stroke="var(--ink-3)" strokeDasharray="3 3" />
              <Handle s={s} x={st.m} y={Math.min(1.02, pg(st.m))} color="var(--ca)" label="Generator bump: drag to move and reshape" onMove={(x, y) => set((q) => ({ ...q, m: +x.toFixed(2), s: +Math.max(0.25, Math.min(2, 1 / (Math.max(0.2, y) * Math.sqrt(2 * Math.PI)))).toFixed(2) }))} />
              <Handle s={s} x={st.x} y={D} color="var(--ink-3)" r={6} shape="diamond" label="Probe position" onMove={(x) => set((q) => ({ ...q, x: Math.round(x * 20) / 20 }))} />
            </>
          )
        }}
      </Plot>
      <Plot dom={[-5, 5, 0, 0.78]} aspect={3.6} maxH={170} label="Jensen-Shannon divergence as the generator's centre moves" xlabel="generator centre m" grid={false}>
        {(s) => (
          <>
            <line x1={s.x(-5)} x2={s.x(5)} y1={s.y(Math.log(2))} y2={s.y(Math.log(2))} stroke="var(--ink-4)" strokeDasharray="3 4" />
            <text x={s.x(-4.9)} y={s.y(Math.log(2)) - 5} style={small}>
              ln 2: no overlap, flat, no gradient
            </text>
            <path d={pathOf(s, curve)} fill="none" stroke="var(--cd)" strokeWidth={2} />
            <circle cx={s.x(st.m)} cy={s.y(Math.max(0, V.jsd))} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={s.x(1.5)} y={s.y(0.04)} textAnchor="middle" style={lbl('var(--cd)', 12)}>
              JSD
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <GameFigure store="gan-lab" init={{ real: 'one', kind: 'linear', seed: 1 }} title="A 1D GAN trained live" />

export default function GAN() {
  return (
    <>
      <Question>Can a network learn to produce realistic data without ever writing down how probable any data point is?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Picture a forger and a detective. The forger (the <em>generator</em> <M>G</M>) turns random noise into fake data. The detective (the <em>discriminator</em> <M>D</M>) looks at one
          example and outputs the probability that it is real. The detective trains to tell real from fake; the forger trains to fool the detective. Neither ever computes a likelihood.
        </p>
        <p>
          Here the data are single numbers, so we can see everything. Real data are the <span className="c-b">blue</span> histogram. The generator takes{' '}
          <M>{'z \\sim N(0,1)'}</M> and outputs <M>{'x = G(z)'}</M>; its samples make the <span className="c-a">red</span> histogram. The <span className="c-e">violet</span> curve is{' '}
          <M>{'D(x)'}</M>, the detective's verdict at every position.
        </p>
      </Section>

      <Predict
        prompt="Press Play. Once the generator matches the data, what does the violet D(x) curve look like?"
        answer={1}
        why="When fakes look exactly like real data, every point is equally likely to be either. The best the detective can do is say one half everywhere."
        options={['Close to 1 everywhere', 'Flat at ½', 'Close to 0 everywhere']}
        reveal="Watch the gold arrows too: each fake sample is pushed in the direction D rises."
      />
      <GameFigure no="1" store="gan-fig1" init={{ real: 'one', kind: 'linear', seed: 1 }} title="A 1D GAN trained live: real vs generated, and the discriminator" />
      <p>
        At the start the bumps sit apart, so <M>D</M> is high over the real bump and low over the fake one. The fakes slide uphill on <M>D</M> (the gold arrows) until the two histograms
        coincide. Then <M>D</M> has nothing to go on and flattens to <M>{'\\tfrac12'}</M>: a coin flip.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Both players share one score, the value <M>{'V(D, G)'}</M>. The discriminator wants it high, the generator wants it low, which is why it is called a <em>minimax</em> game:
        </p>
        <MB>{'\\min_{\\ca{G}}\\;\\max_{\\ce{D}}\\; V(D, G) = \\E_{\\cb{x}\\sim p_{\\text{data}}}\\big[\\log \\ce{D}(\\cb{x})\\big] + \\E_{z\\sim N(0,1)}\\big[\\log\\big(1 - \\ce{D}(\\ca{G(z)})\\big)\\big]'}</MB>
        <p>
          Read aloud: "the discriminator wants a high log-probability of saying real on real data, and a high log-probability of saying fake on generated data; the generator wants the
          opposite". <M>{'\\E'}</M> is an average, estimated with a batch of samples. The first term is the reward for spotting real data, the second for spotting fakes. For{' '}
          <M>D</M> alone this is exactly logistic regression with <Term t="ce">cross-entropy</Term>: real examples labelled 1, fakes labelled 0.
        </p>
        <p>Training alternates gradient steps on the two players' parameters:</p>
        <Steps
          rows={[
            ['\\text{D step: } \\phi \\leftarrow \\phi + \\eta_D\\,\\nabla_\\phi V', 'Gradient ascent for the discriminator on a fresh batch of real and fake samples (usually k of these per round).'],
            ['\\text{G step: } \\theta \\leftarrow \\theta - \\eta_G\\,\\nabla_\\theta \\big[-\\log D(G_\\theta(z))\\big]', 'Gradient descent for the generator. In practice it maximises log D(G(z)) rather than minimising log(1 − D(G(z))); see the box below.'],
            ['\\nabla_\\theta = \\frac{\\partial(\\cdot)}{\\partial x}\\,\\frac{\\partial G}{\\partial \\theta}', 'Chain rule: the generator only learns through D\u2019s slope at its own samples. These are the gold arrows.'],
          ]}
        />
        <p>
          In our toy, <M>{'D(x) = \\sigma(\\vw\\cdot\\varphi(x) + c)'}</M>: a <Term t="sigmoid">sigmoid</Term> of a weighted sum of 13 smooth bump features <M>{'\\varphi(x)'}</M>{' '}
          spread along the axis. The generator is either <M>{'G(z) = \\ca{a}z + \\ca{b}'}</M> (which can only make bell curves) or a small network with 6 tanh units.
        </p>
        <Deeper title="Why the generator maximises log D(G(z)) instead">
          <p>
            Early on, fakes are easy to spot, so <M>{'D(G(z)) \\approx 0'}</M>. The minimax term <M>{'\\log(1 - D)'}</M> is nearly flat there: its gradient carries a factor{' '}
            <M>{'D(G(z))'}</M>, which is tiny, so the generator barely moves. The <em>non-saturating</em> loss <M>{'-\\log D(G(z))'}</M> has the same goal but its gradient carries a
            factor <M>{'1 - D(G(z))'}</M>, which is close to 1 exactly when the generator is losing. Figure 1 uses this version, as almost every GAN does.
          </p>
        </Deeper>
      </Section>

      <Section id="optimal" no="§3" title="The optimal discriminator">
        <p>
          Freeze the generator. What is the best possible detective? Write <M>V</M> as one integral over <M>x</M>, using <M>{'p_g'}</M> for the density of generated samples:
        </p>
        <Steps
          rows={[
            ['V = \\int \\big[p_{\\text{data}}(x)\\log D(x) + p_g(x)\\log(1 - D(x))\\big]\\,dx', 'Both averages are integrals over x; the second one is over the generator\u2019s outputs x = G(z).'],
            ['f(D) = a\\log D + b\\log(1 - D),\\quad a = p_{\\text{data}}(x),\\ b = p_g(x)', 'D(x) can be chosen separately at every x, so maximise the integrand point by point.'],
            ["f'(D) = \\frac{a}{D} - \\frac{b}{1 - D} = 0", 'Set the derivative to zero (f is concave, so this is the maximum).'],
            ['\\ce{D^*(x)} = \\frac{p_{\\text{data}}(x)}{p_{\\text{data}}(x) + p_g(x)}', 'Solve: a(1 − D) = bD, so D = a/(a + b).'],
          ]}
        />
        <p>
          Read aloud: "the best verdict at <M>x</M> is the fraction of the probability there that is real". Where only real data live it is 1, where only fakes live it is 0, and where
          the two densities are equal it is <M>{'\\tfrac12'}</M>. Turn on "Optimal D*" in Figure 1 to compare the trained curve with this ideal.
        </p>
        <OptimalFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>Default settings of Figure 2: data <M>{'N(1.5, 0.6^2)'}</M>, generator <M>{'N(0.5, 0.6^2)'}</M>, probe at <M>{'x = 1.5'}</M>.</p>
          <ol>
            <li>
              Data density at its own peak: <M>{'p_{\\text{data}}(1.5) = \\frac{1}{0.6\\sqrt{2\\pi}} = 0.665'}</M>.
            </li>
            <li>
              Generator density one unit from its centre: <M>{'p_g(1.5) = 0.665\\,e^{-1^2/(2\\cdot 0.36)} = 0.665 \\times 0.249 = 0.166'}</M>.
            </li>
            <li>
              Optimal verdict: <M>{'D^* = 0.665 / (0.665 + 0.166) = 0.800'}</M>. Four fifths of the probability at this point is real.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Now drag the red handle onto the blue peak: <M>{'D^*'}</M> becomes 0.500 everywhere and JSD becomes 0.</p>
        </Worked>
      </Section>

      <Section id="jsd" no="§4" title="What the generator is really minimising">
        <p>
          Plug <M>{'D^*'}</M> back into <M>V</M>. Let <M>{'m = \\tfrac12(p_{\\text{data}} + p_g)'}</M> be the half-and-half mixture of the two densities.
        </p>
        <Steps
          rows={[
            ['V(D^*, G) = \\E_{p_{\\text{data}}}\\Big[\\log\\frac{p_{\\text{data}}}{p_{\\text{data}} + p_g}\\Big] + \\E_{p_g}\\Big[\\log\\frac{p_g}{p_{\\text{data}} + p_g}\\Big]', 'Substitute D* and 1 − D* = p_g/(p_data + p_g).'],
            ['= \\E_{p_{\\text{data}}}\\Big[\\log\\frac{p_{\\text{data}}}{2m}\\Big] + \\E_{p_g}\\Big[\\log\\frac{p_g}{2m}\\Big]', 'The denominator p_data + p_g equals 2m.'],
            ['= -\\log 4 + \\mathrm{KL}(p_{\\text{data}}\\|m) + \\mathrm{KL}(p_g\\|m)', 'Pull out log ½ from each term (twice gives −log 4); what remains are two KL divergences.'],
            ['= -\\log 4 + 2\\,\\mathrm{JSD}(p_{\\text{data}}\\|p_g)', 'The Jensen-Shannon divergence is defined as the average of those two KLs.'],
          ]}
        />
        <p>
          Read aloud: "against a perfect detective, the generator is minimising the Jensen-Shannon divergence between real and fake". JSD is zero only when the two densities are equal,
          so the global optimum of the game is <M>{'p_g = p_{\\text{data}}'}</M>, with <M>{'D^* = \\tfrac12'}</M> and <M>{'V = -\\log 4'}</M>.
        </p>
        <p>
          The lower panel of Figure 2 also shows the catch. Slide the generator’s mean (the slider labelled <M>m</M>, not the mixture above) far from the data: once the bumps stop overlapping, JSD is stuck at <M>{'\\ln 2'}</M> and the curve is flat,
          so its gradient is zero and gives no hint which way to move. This is why GANs need the non-saturating loss, a discriminator that is not trained to perfection, or other distances
          (the Wasserstein GAN).
        </p>
      </Section>

      <Section id="collapse" no="§5" title="Mode collapse">
        <p>
          Now make the real data two bumps and let the 6-unit network play. That network can produce two bumps. Press Play and see what it actually does.
        </p>
        <GameFigure no="3" store="gan-fig3" init={{ real: 'two', kind: 'mlp', seed: 1 }} title="Two real bumps: the generator covers only one" />
        <p>
          From this initialization every fake ends up on the left bump. <M>D</M> stays near 1 over the right bump (only real data there) and dips over the left one, yet no fake moves
          right. The reason is in the chain rule: the generator only feels <M>D</M>'s slope <em>where its own samples are</em>, and there <M>D</M> is nearly flat, at about one third. It climbs only further right, where there are no fakes to feel it.
        </p>
        <p>
          The full game does reward variety: its best outcome is an exact match with the data. A single generator step does not. It only asks each fake, one at a time, to look real to the current <M>D</M>. Press "New initialization": some seeds cover both bumps, some collapse. Real GANs suffer the same lottery at scale, producing one face, one pose or one
          digit over and over.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Image synthesis.</strong> StyleGAN (2018) produced photorealistic faces years before diffusion models did, and GANs are still among the fastest generators: one forward pass per image, no
            iterative sampling.
          </p>
          <p>
            <strong>Adversarial losses inside other models.</strong> The autoencoder behind Stable Diffusion is trained with a discriminator on image patches so that its reconstructions are
            sharp instead of blurry. Super-resolution and image-to-image translation (pix2pix, CycleGAN) use the same trick.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Why diffusion took over.</strong> The instability and mode collapse you saw are the main reasons most large image generators now use diffusion, which is trained with a
            plain regression loss and usually covers more of the data.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading the losses like a normal training curve.</strong> In a game neither loss has to go down. A healthy GAN hovers near <M>{'2\\ln 2'}</M> for <M>D</M>; a D loss
              near 0 means the detective has won and the generator is getting no useful signal.
            </>,
            <>
              <strong>Judging only by sample quality.</strong> A collapsed generator can produce perfect-looking samples. Always check diversity, as the share of fakes below 0 in the readout does here.
            </>,
            <>
              <strong>Using the minimax generator loss literally.</strong> <M>{'\\log(1 - D(G(z)))'}</M> saturates when the generator is bad, which is exactly when it needs gradient. Use{' '}
              <M>{'-\\log D(G(z))'}</M>.
            </>,
            <>
              <strong>Thinking D = ½ means the discriminator is broken.</strong> At the optimum it is the correct answer: real and fake are indistinguishable, so a coin flip is the best
              possible verdict.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="dstar"
          prompt={
            <>
              At some <M>x</M>, <M>{'p_{\\text{data}}(x) = 0.3'}</M> and <M>{'p_g(x) = 0.1'}</M>. What does the optimal discriminator output?
            </>
          }
          answer={0.75}
          tol={0.001}
          hint="D* is the real share of the density at x: p_data divided by the sum of both densities."
          solution={<M>{'D^* = 0.3/(0.3 + 0.1) = 0.75'}</M>}
        />
        <NumQ
          id="dloss-eq"
          prompt={
            <>
              At the equilibrium <M>{'D \\equiv \\tfrac12'}</M>. What is the discriminator loss <M>{'-[\\log D(x_{\\text{real}}) + \\log(1 - D(G(z)))]'}</M>? Three decimals.
            </>
          }
          answer={1.3863}
          tol={0.001}
          hint="Both terms are log ½ = −0.693."
          solution={
            <>
              <M>{'-[\\log\\tfrac12 + \\log\\tfrac12] = 2\\ln 2 \\approx 1.386'}</M>, the upper dashed line in the loss chart.
            </>
          }
        />
        <MCQ
          id="collapse"
          prompt="Why can a generator that is capable of making both bumps still collapse onto one?"
          choices={[
            { t: 'The discriminator does not know the second bump is real', why: 'It does: D stays close to 1 over the uncovered bump, because only real data are there.' },
            { t: 'It only feels the slope of D at its own samples', ok: true, why: 'Right. The update is ∂(loss)/∂x · ∂G/∂θ evaluated at generated points. If D is flat where the samples sit, nothing moves them across.' },
            { t: 'Its learning rate is too small', why: 'A larger step does not create a gradient where there is none; it mostly adds instability.' },
            { t: 'The minimax objective has its optimum at one mode', why: 'The optimum of the game is p_g = p_data, both modes. Collapse is a failure of the training dynamics, not of the objective.' },
          ]}
        />
        <MCQ
          id="nonsat"
          prompt="Early in training the discriminator rejects every fake with D(G(z)) ≈ 0.01. Which generator loss still learns quickly?"
          choices={[
            { t: 'log(1 − D(G(z))), the minimax version', why: 'Its gradient is scaled by D(G(z)) ≈ 0.01, so the generator barely moves.' },
            { t: '−log D(G(z)), the non-saturating version', ok: true, why: 'Its gradient is scaled by 1 − D(G(z)) ≈ 0.99: strongest exactly when the generator is losing.' },
            { t: 'Both equally, since they share the same optimum', why: 'Same optimum, very different gradients along the way. Training speed depends on the gradients.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        GANs never compute a likelihood, and VAEs only bound it. Normalizing flows compute it exactly, by building the generator from invertible maps and tracking how each one stretches
        space.
      </Callout>
    </>
  )
}
