# Writing a Lemma lesson

A lesson is two files in `src/lessons/`: `<id>.tsx` and `<id>.meta.ts`. Their presence marks the topic ready (ids are in `src/content/curriculum.ts`; never edit shared files). Put non-trivial maths in `src/math/<id>.ts` with tests in `src/math/<id>.test.ts`. Read `src/lessons/vectors.tsx` once as the reference for structure and tone.

## The learner (design for them)
Visual learner, rusty on algebra. Learns from **explanation + visual + maths + interaction together**, never a wall of text.
- No paragraph longer than ~4 sentences. After at most 2 paragraphs, show something: a figure, an equation, a worked number.
- Every equation is read aloud in plain words right after it, and every symbol is defined at first use.
- Colours mean the same thing in prose, equations (`\ca{}`…) and figures. Say "the vermilion arrow" only if it is vermilion.
- Every figure is an instrument: the learner changes something and the maths visibly responds (live equation with the current numbers in a `.live` box, readouts, charts). Real computation, never canned animation.
- Each lesson has a "Predict first" before the main figure, a worked example whose numbers the learner can reproduce in a figure, and derivations as `Steps` rows (each row: equation + why it follows). No "it can be shown"; no filler; no emoji; **no em or en dashes**.

## Lesson skeleton (default export)
`Question` → §1 Intuition → `Predict` + main `Figure` → §2 The mathematics (symbols defined) → worked example (`Worked`) → derivation (`Steps`, optional depth in `Deeper`) → second figure where it helps → §N "Where this appears in ML" (`InML`) → "Common mistakes" (`Mistakes`, 3–4) → "Check your understanding" (2 `NumQ` + 2 `MCQ`, every wrong choice explains why) → `Callout label="Where this leads"`. Sections: `<Section id="kebab" no="§1" title="...">`. Figures numbered locally: `no="1"`, `no="2"`. Also `export const Lab = () => <MainFigure />` (may render several figures). Aim for ~350–450 lines.

**AI literacy, Inside the computer and Software use a shorter skeleton.** Call `guide({...})` from `src/ui/guide.tsx`: question, the idea, predict, figure, how it works, worked example, an optional extra section, why it matters for AI, mistakes, checks, and one quiz from `src/content/games.ts`. These three tracks have no derivations, so `NO_PROOF` in `src/lib/mastery.ts` leaves the proof task out. The same file has `Flow` (boxes and arrows), `HBars` (labelled bars, optionally in steps of ten) and `Cells` (a block of squares). `mcq`, `num` and the quiz are the lesson's three checks.

## Meta file
```ts
export default { minutes: 25, keywords: 'search words synonyms', lab: { title: 'Short instrument name', desc: 'One sentence on what you can do in it.' }, thumb: 'M10 50 C 40 50, 60 10, 110 10' }
```
`thumb` is stroked SVG path data in a 120×64 box that echoes the main figure (line drawing, 1 to 3 subpaths).

## APIs
**Maths text** (`../ui/Tex`): `<M>{'tex'}</M>` inline, `<MB>{'tex'}</MB>` display, `tex(src, display?)` → HTML string (use with `dangerouslySetInnerHTML`, e.g. `<div className="live" dangerouslySetInnerHTML={{ __html: tex(\`...\`, true) }} />`), `fmt(x, digits)` → TeX-safe number. Macros: `\ca{} \cb{} \cc{} \cd{} \ce{}` (vermilion = what you control, blue = data/second operand, ochre = gradients/derivatives, green = results, violet = auxiliary), `\R \vx \vw \vu \vv \E`. In JS strings escape backslashes: `'\\frac{a}{b}'`.

**Lesson blocks** (`../ui/lesson`): `Question`, `Section{id,no,title}`, `Figure{no?,title,side?,foot?,actions?}` (children = stage; `side` = 280px panel for controls/readouts; `foot` = playback/presets row), `Predict{prompt,options:string[],answer,why?,reveal}` (`answer` is the index of the right option; `why` says why it is right in plain words; `reveal` says what to try in the figure. Leave `why` out only when `reveal` already explains the answer), `Steps{rows:[texString, ReactNode][]}`, `Worked{title?}`, `Deeper{title,tag?}`, `InML`, `Mistakes{items:ReactNode[]}`, `MCQ{id,prompt,choices:{t,ok?,why}[]}`, `NumQ{id,prompt,answer,tol (relative, 0 = exact),hint,solution,unit?}`, `Callout{label}`, `Term{t:glossaryId}` (dotted-underline definition), `Key{c:'ca',children:tex}` (colour swatch + symbol for readout labels). Check ids must be unique within the lesson.

**Controls** (`../ui/controls`): `Slider{label (TeX string), value,min,max,step?,digits?,color?,onChange,log?}`, `Seg{value,options:{v,l}[],onChange,label}`, `Toggle{checked,onChange,children}`, `PlayBar{playing,onPlay,onStep?,onReset,speed?,onSpeed?,counter?,stepLabel?}`, `useLoop(tick, playing, stepsPerSecond)`, `Readout{rows:[label, value][]}`, `Icon{name: play|pause|step|reset|shuffle|plus|trash|arrow|check|target}`.

**Plotting** (`../ui/Plot`): `<Plot dom={[x0,x1,y0,y1]} equal? aspect? maxH? xlabel? ylabel? label="aria" heat?={{key, f:(x,y)=>0..1, colors?:['--cb','--ca','--paper'], alpha?}} onBackground?={(x,y)=>...}>{(s) => svg}</Plot>`; `s.x(v)`, `s.y(v)` data→pixels. `Handle{s,x,y,onMove(x,y),color?,r?,label,shape?: circle|square|diamond}` (draggable, keyboard accessible), `Arrow{s,from,to,color?,width?,dash?}`, `pathOf(s, [[x,y]...])`, `fnPath(s, f)`. Contours (`../ui/contour`): `contours(f, dom, levels)`, `segPath(s, segs)`, `geoLevels(min,max,k)`.

**Shared visuals** (`../ui/viz`): `MatrixView{A,color?,rows?,cols?,digits?,cell?,highlight?,onCell?,label?}` heat-coloured matrix; `BarChart{values,labels?,colors?,max?,height?,onChange?,ariaLabel,marks?}` (draggable bars when `onChange`); `GridTransform{A (2×2), extent?, vectors?, showUnitSquare?, showCircle?, label}` the plane under a linear map. For custom diagrams write inline SVG with `viewBox` and `width="100%"`.

**State** (`../lib/store`): `const [st, set, reset] = usePersistent('<id>-fig1', {...object})` persists figure settings. Transient run state (paths, playing) uses `useState`.

**Existing maths** (`src/math/`): `linalg` (dot, add, sub, scale, norm, dist, cosine, angle, project, transpose, matvec, matmul, det2, solve, eigSym2, mean, covariance), `ml` (sigmoid, logSumExp, softmax(z,T), softmaxNaive, mse, bce, bceFromLogit, entropy, crossEntropy, kl, normalize, fitLine, lineMSE, lineGrad, fitPoly(pts,deg,lambda), logit/logisticLoss/logisticGrad, pca2, assign, updateCentroids, inertia), `optim` (numDeriv, numGrad, relErr, FNS1, SURFACES, initOpt, optStep, optimize), `nn` (ACT, initNet, forward, backward, loss, accuracy, trainStep, dataset('xor'|'circle'|'moons'|'linear')), `prob` (mulberry32(seed), randn(r), normalPdf, bayesTest), `attention`. Use seeded `mulberry32` for any randomness so Reset is reproducible.

**CSS helpers**: `.live` (equation box), `.hint`, `.badge`, `.badge ok|warn`, `.c-a`…`.c-e` (coloured text), `.swatch`, `.btn`, `.btn ghost`, `.btn primary`, `.matrix-grid`. Theme colours: `var(--ca)`…`var(--ce)`, `var(--ink)`, `var(--ink-2..4)`, `var(--paper)`, `var(--sheet)`, `var(--rule)`.

**Glossary ids for `Term`**: scalar vector component norm dot cosine orthogonal projection matrix tensor derivative limit partial gradient directional chain loss residual mse parameter hyper lr convex saddle momentum adam logit odds sigmoid softmax temperature boundary ce entropy kl surprisal neuron activation backprop epoch covariance eigenvector pc explained centroid inertia prior likelihood posterior conditional query mask lse overfit.

## Done means
`npx tsc --noEmit` shows no errors in your files, `npx vitest run src/math/<id>.test.ts` passes, no em dashes or en dashes in anything a reader sees. Do not take screenshots and do not edit any file you did not create.

## Clarity rule: no unnamed symbols on a figure

A figure must be readable by someone who has not read the prose yet.

- Never label a control, readout row or axis with a bare symbol. Write the plain-words name with it: `\eta\ \text{(learning rate)}`, `<>Steepness <M>{'\\|\\nabla f\\|'}</M></>`, `xlabel="slope w"`.
- Never introduce a letter in a figure that does not appear in that figure's own formula. If the formula sums over `i`, the sliders say "i starts at" and "i stops at", not `m` and `n`.
- Keep slider labels short (about 22 characters). Put anything longer in the slider's `hint` prop, one plain sentence shown under it.
- Every `Seg` needs a `label`; it is shown next to the options.
- `node scripts/audit-labels.mjs` (dev server on port 5199) lists any readout row that is still symbol-only.

## Truth rule: every claim is checkable

- Every lesson opens with "In plain words" from `src/content/plain.json`: two short paragraphs anyone can follow, one example with small numbers, the main equation with how to read it aloud, and every symbol and new word in the lesson. Its arithmetic goes in `src/content/plain.checks.json`. Do not give away the answer to a question that comes later.
- Name colours in everyday words: red, blue, gold, green, violet.
- Every lesson needs an entry in `src/content/extras.json` (idea, model answer, points, a wrong argument with its bad line, sources) and its arithmetic in `src/content/extras.checks.json`. `npm test` recomputes the numbers.
- Sources are papers, textbooks or official documentation, opened and read before they are cited.
- If prose or a figure note states what a simulation does ("diverges above 0.2", "about 290 steps"), pin it with a test that runs that simulation.
- Lessons sit on several paths, so never write "the next lesson" or "the previous lesson". Name the lesson.
- In multiple choice, keep the right answer about as long as the others. Put the reasoning in `why`.

## Layout: what fits itself

`src/ui/fit.ts` shrinks wide equations, scales diagrams on phones and moves free labels apart. Short wide figures put their controls underneath. Check a new lesson at 390 px and 1280 px anyway: a label can only move so far.

## Quizzes

Add a quiz as one entry in `src/content/games.ts`. Every wrong option needs a reason a learner can use, group words must fit one group only, and a name quiz needs the other spellings people will type. `npm test` checks the shape, and `npm run e2e` wins one quiz of every kind.
