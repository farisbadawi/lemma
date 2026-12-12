<p align="center">
  <img src="docs/home.png" alt="Lemma home screen" width="100%" />
</p>

<h1 align="center">Lemma</h1>
<p align="center"><b>The mathematics of machine learning, built to be touched.</b><br/>
Drag the vector. Shrink the step. Watch the gradient. Then read the equation that describes what you just saw.</p>

---

## What it is

Lemma is an interactive textbook for the maths behind machine learning and deep learning. Every lesson follows the same loop:

**Understand → interact → connect to the maths → apply → check understanding.**

- **A question first.** Each lesson opens with the problem the concept solves, not a definition.
- **Instruments, not illustrations.** Every figure runs the real algorithm live in your browser: real gradients, real eigenvectors, real backpropagation. Nothing is a canned animation.
- **Equations that match the picture.** Colours are shared between diagrams and formulas, so the vermilion arrow is the vermilion symbol.
- **Derivations with reasons.** Each step of a derivation sits next to the sentence explaining why it follows. No “it can be shown”.
- **Checks that teach.** Numeric and multiple-choice questions with hints, worked solutions and an explanation for every wrong answer. A lesson only counts as complete when every check is solved.

<p align="center"><img src="docs/lesson.png" alt="A lesson page" width="100%" /></p>

## The instruments

| | |
|---|---|
| <img src="docs/fig-gd.png" alt="Optimizer race on a narrow valley" /> | **Optimizer playground.** Five landscapes (bowl, narrow valley, Rosenbrock, saddle, two valleys), four optimizers (gradient descent, momentum, RMSProp, Adam), any learning rate. Step, play, race them, and watch convergence, oscillation and divergence happen exactly where the derivation predicts. |
| <img src="docs/fig-backprop.png" alt="Network inspector" /> | **Network inspector.** A two-layer network on XOR, circles or moons. Flip between the forward pass (activations on every node) and the backward pass (gradients on every edge), click any data point to trace it through the full chain rule, and train it live. |
| <img src="docs/fig-logistic.png" alt="Logistic regression" /> | **Logistic classifier.** Weights, logits and probability shading on data you can drag and add to. The weight vector is drawn perpendicular to the boundary, with the 10% and 90% contours, alongside a softmax-with-temperature instrument. |
| <img src="docs/fig-pca.png" alt="PCA" /> | **Principal components.** Shape a point cloud and read its covariance, eigenvectors, explained variance and reconstruction error, and compare any direction you choose against the optimum. |
| <img src="docs/fig-attention.png" alt="Attention" /> | **Attention head.** Four tokens with draggable embeddings, editable projections, and every matrix of scaled dot-product attention: Q, K, V, scores, softmax weights and outputs, with causal masking. |

Every instrument is also available full width in the **Lab**, with settings saved between visits.

<p align="center"><img src="docs/fig-vectors.png" alt="Dot product figure" width="80%" /></p>

## A curriculum, not an encyclopedia

<p align="center"><img src="docs/map.png" alt="Prerequisite map" width="100%" /></p>

81 topics across 12 tracks, connected by explicit prerequisites and laid out as a map you can hover to trace what each idea depends on and unlocks. Essential lessons are distinguished from optional depth.

**Full lessons today (11):**

| Track | Lesson |
|---|---|
| Linear algebra | Vectors, norms and the dot product |
| Calculus | Derivatives and gradients |
| Core ML | Linear regression and loss |
| Optimization | Gradient descent (with momentum, RMSProp, Adam) |
| Core ML | Logistic regression and softmax |
| Deep learning | Neural networks and backpropagation |
| Core ML | Principal component analysis |
| Core ML | k-means clustering |
| Probability | Conditional probability and Bayes’ theorem |
| Information theory | Entropy, cross-entropy and KL divergence |
| Deep learning | Scaled dot-product attention |

The first six form the **core path**: from a vector to a trained neural network.

**Mapped and planned (70):** the rest of foundations, linear algebra (matrices, eigenvectors, SVD), calculus (chain rule, Jacobians, Taylor, autodiff), probability (distributions, MLE and MAP, CLT, MCMC), optimization (SGD, convexity, Lagrange multipliers, regularization), core ML (normal equation, kNN, naive Bayes, trees, ensembles, boosting, SVMs, GMMs, Gaussian processes, metrics), deep learning (activations, initialization, normalization, convolution, embeddings, transformers), network architectures (CNNs, ResNets, RNNs, LSTMs, autoencoders, GNNs, mixture of experts, contrastive learning), generative models (VAEs, GANs, flows, diffusion, language models), reinforcement learning (MDPs, value iteration, Q-learning, policy gradients) and numerical foundations. Planned topics are shown honestly as planned; nothing is marked complete before it exists.

## Also included

- **Search** across lessons, planned topics and notation (<kbd>⌘K</kbd> or <kbd>/</kbd>).
- **Glossary** of 55 terms with notation, linked from dotted-underlined terms in every lesson.
- **Progress tracking** that only counts solved checks, plus bookmarks and saved reading position.
- **Light and dark themes**, keyboard-draggable handles, visible focus states and reduced-motion support.
- **Responsive** from phone to ultrawide.

<p align="center"><img src="docs/lesson-dark.png" alt="Dark theme" width="70%" /> <img src="docs/mobile.png" alt="Mobile" width="24%" /></p>

## Run it

Requires Node 20 or newer. Everything runs locally; there are no accounts, APIs or paid services.

```bash
git clone https://github.com/farisbadawi/lemma.git
cd lemma
npm install
npm run dev        # open the printed URL (http://localhost:5173)
```

Other commands:

```bash
npm test           # unit tests for every mathematical routine (Vitest)
npm run build      # type-check and build static files into dist/
npm run preview    # serve the production build
npm run e2e        # end-to-end learning-flow checks (needs npm run dev on port 5199 and Chrome)
npm run shots      # regenerate the README screenshots into docs/
```

The production build is a static site (hash routing, relative paths), so `dist/` can be opened from any static host, including GitHub Pages.

## How it is built

React, TypeScript and Vite. KaTeX for typesetting. Hand-written SVG and canvas for every chart, so each figure is exactly as complex as it needs to be. Fonts (Source Serif 4, IBM Plex Sans and Mono) are bundled, so it works offline.

```
src/
  math/        pure, framework-free maths: linear algebra, optimizers, network + backprop,
               PCA, k-means, softmax/log-sum-exp, information theory, attention, Bayes
  ui/          design system: Plot (scales, axes, draggable handles, heatmaps), contours,
               controls (sliders, playback), lesson blocks (derivation steps, checks, glossary terms)
  content/     curriculum graph with prerequisites, glossary
  lessons/     one file per lesson; each exports the lesson and its Lab instrument
  pages/       home, lesson workspace, map, lab, glossary
```

Mathematics is separated from presentation, so every algorithm is unit tested on its own: hand-worked examples (the dot product of (1,2,3) and (4,5,6) is 32; gradient descent on x² with η = 0.1 shrinks by exactly 0.8 per step), edge cases (zero vectors, singular matrices, logits of 1000, empty clusters) and finite-difference gradient checks of every analytic derivative, including full backpropagation through all three activations.

## Adding a lesson

1. Add or update the topic in `src/content/curriculum.ts` and set `ready: true`.
2. Create `src/lessons/<id>.tsx` exporting a default lesson and a `Lab` instrument. Copy the structure of `vectors.tsx`: question, intuition, figure, mathematics, worked example, derivation, ML connection, mistakes, checks.
3. Register it in `src/lessons/index.ts`.
4. Put any new maths in `src/math/` with tests beside it.
