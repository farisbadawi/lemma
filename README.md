<p align="center">
  <img src="docs/home.png" alt="Lemma home screen" width="100%" />
</p>

<h1 align="center">Lemma</h1>
<p align="center"><b>The mathematics of machine learning, built to be touched.</b><br/>
Drag the vector. Shrink the step. Watch the gradient. Then read the equation that describes what you just saw.</p>
<p align="center"><a href="https://farisbadawi.github.io/lemma/"><b>Open Lemma live →</b></a></p>

---

## What it is

Lemma is an interactive textbook for the maths behind machine learning and deep learning, and for what lies on either side of it: how a computer works, how AI runs on one, and how to use AI well. Every lesson follows the same loop:

**Understand → interact → connect to the maths → apply → check understanding.**

- **A question first.** Each lesson opens with the problem the concept solves, not a definition.
- **Instruments, not illustrations.** Every figure runs the real algorithm live in your browser: real gradients, real eigenvectors, real backpropagation. Nothing is a canned animation.
- **Equations that match the picture.** Colours are shared between diagrams and formulas, so the vermilion arrow is the vermilion symbol.
- **Derivations with reasons.** Each step of a derivation sits next to the sentence explaining why it follows. No “it can be shown”.
- **Checks that teach.** Numeric and multiple-choice questions with hints, worked solutions and an explanation for every wrong answer. A lesson is finished when every question is right.
- **Quizzes that are games.** Fifty quizzes of ten kinds: name them all against the clock, four groups, put in order, true or trap, guess the number, translate the jargon, find what went wrong, match up, build a circuit and flip the switches.
- **Mastery tasks.** Each lesson ends with an explanation to write in your own words, a wrong argument to find the bad line in, and fresh problems. Sixteen lessons also have Python to write, run in the page and test.
- **One road to mastery.** The Practise page shows every step of every lesson on your path, and the one thing to do next. A lesson is mastered after its questions, its tasks and three spaced reviews.
- **Sources you can open.** Each lesson lists where its claims come from.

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

**109 interactive lessons**, across 15 tracks connected by explicit prerequisites and laid out as a map you can hover to trace what each idea depends on and unlocks. Essential lessons are distinguished from optional depth, and six lessons form the **core path**: from a vector to a trained neural network.

| # | Track | Lessons |
|---|---|---|
| 01 | **AI literacy** | AI, machine learning and deep learning, Tokens and context windows, How a chatbot is made, Why AI makes things up, Prompts that work, Giving AI your documents, Tools and agents, Judging AI claims, Using AI safely, From pressing send to reading the answer |
| 02 | **Inside the computer** | Bits, bytes and binary, Transistors and logic gates, How a processor runs a program, Memory from registers to disk, Why AI runs on GPUs, Fitting a model on a chip, Training runs, data centres and power |
| 03 | **Software** | What a program really is, The operating system, Algorithms and speed, The internet, servers and APIs, The AI software stack |
| 04 | **Foundations** | Notation, indices, sums and products, Variables, equations and functions, Graphs, slope and transformations, Exponents and logarithms |
| 05 | **Linear algebra** | Vectors, norms and the dot product, Matrices as transformations, Span, basis, rank and null space, Linear systems, inverses and determinants, Eigenvectors and PSD matrices, Singular value decomposition |
| 06 | **Calculus** | Derivatives and gradients, The chain rule in many dimensions, Jacobians and Hessians, Taylor approximations and curvature, Integrals and probability, Computational graphs and autodiff |
| 07 | **Probability and statistics** | Conditional probability and Bayes' theorem, Random variables and distributions, Joint, marginal and conditional distributions, Expectation, variance and covariance, Sampling and the central limit theorem, Likelihood, MLE and MAP, Markov chains and MCMC, Uncertainty, correlation and causation, Hypothesis tests and power, Bootstrap confidence intervals |
| 08 | **Optimization** | Gradient descent, Batch, stochastic and mini-batch, Convexity, saddles and conditioning, Feature scaling, Constraints and Lagrange multipliers, Regularization and early stopping |
| 09 | **Information theory** | Entropy, cross-entropy and KL divergence, Mutual information |
| 10 | **Core machine learning** | Linear regression and loss, Least squares and the normal equation, Logistic regression and softmax, k-nearest neighbours, k-means clustering, Principal component analysis, Naive Bayes, Bagging and random forests, Gradient boosting, Train, validation, test and cross-validation, Gaussian processes, Gaussian mixtures and EM, Support vector machines, Decision trees and information gain, Bias, variance and generalization, L1 and L2 regularization, Metrics, thresholds, ROC and calibration, Preparing messy data, Distribution shift, Fairness and group errors, Interpreting predictions |
| 11 | **Deep learning** | Neural networks and backpropagation, Activation functions, Tensor shapes in networks, Initialization and vanishing gradients, Normalization, dropout and residuals, Convolution, padding, stride and pooling, Embeddings and position, Scaled dot-product attention, The transformer block |
| 12 | **Network architectures** | Convolutional networks, Residual networks, Recurrent networks, LSTMs and GRUs, Sequence-to-sequence models, Autoencoders, Graph neural networks, Mixture of experts, Contrastive and self-supervised learning |
| 13 | **Generative models** | Variational autoencoders, Generative adversarial networks, Normalizing flows, Diffusion models, Autoregressive language models |
| 14 | **Reinforcement learning** | Markov decision processes, Value and policy iteration, Q-learning and deep Q-networks, Policy gradients and actor-critic |
| 15 | **Numerical foundations** | Floating-point numbers, Stability and the log-sum-exp trick, Conditioning and sensitivity, Broadcasting and tensor dimensions, Finite-difference gradient checking |

Lessons pair interactive instruments with derivations, worked examples and graded checks.

## Make it yours

- **Thirteen paths**, plus one you build yourself: complete AI literacy, understand and use AI, how computers run AI, from zero to a neural network, the short version, language models, computer vision, image generators, practical data science, a university course, reinforcement learning, just the maths, or the whole book. Each path puts prerequisites first and ends with a twelve-question final test.
- **Three levels**, changeable at any time. Intuition shows figures and plain words. Working adds formulas, worked examples and calculations. Rigorous opens every optional proof.
- **A placement check** finds a starting point from a few questions.
- **Settings** for theme, text size, motion, daily goal and whether you try the figure before reading the explanation.

## Live models

Three small models run in the page with no server. A word-level transformer trained on TinyStories writes one word at a time and shows its probabilities. A convolutional network trained on MNIST reads digits you draw. A small network trains from scratch while you watch.

## Quizzes

<p align="center"><img src="docs/quizzes.png" alt="The Quizzes page" width="100%" /></p>

AI literacy, Inside the computer and Software have 34 quizzes between them, and the older subjects share 16. Each of the 22 newer lessons ends with one, and the Quizzes page holds them all, with a quiz of the day. Matching decks are made from the glossary, so new terms join by themselves. The quizzes live in `src/content/games.ts`; tests check that each one has a single right answer.

## Study

Independent practice cycles through recall, reasoning and application. The Practise page offers scheduled reviews or a shuffled set from the subject you choose. A first independent success schedules another review in one day, followed by intervals of 3, 7, 14 and 30 days. A miss resets the interval. A review pass measures one skill, not mastery of an entire lesson.

Three projects include editable NumPy notebooks for use with Jupyter. Notes, progress and lab snapshots stay in this browser. Export a backup from Practise to move them to another browser. Restoring a lab snapshot replaces persistent lab settings across lessons. Live simulations restart.

## Also included

- **Search** across lessons, planned topics and notation (<kbd>⌘K</kbd> or <kbd>/</kbd>).
- **Glossary** of 139 terms, from everyday AI jargon to notation, linked from dotted-underlined terms in every lesson.
- **Progress tracking** for lesson completion and independent review, plus bookmarks and saved reading position.
- **A habit loop that serves learning**: a daily ring (answer 5 questions to close it, or set your own goal), a streak counter, a soft chime and confetti for real progress, and **Play**, a vertical one-per-screen feed of every instrument, shuffled fresh each visit.
- **3D where it helps**: every loss landscape and probability field turns into a sunlit 3D block you can rotate, with real shadows, contour lines, and the optimizer's path lying on it. The renderer is hand-written WebGL2 (`src/ui/relief.ts`), with no 3D library; without WebGL the flat map stays.
- **Liquid figures**: every mark eases to its new state, curves draw themselves in, and readout numbers roll.
- **Motion with purpose**: values glide to new states, controls slide, content rises in as you read, answers pop or shake, and switching between light and dark spreads as a wave from the toggle.
- **Light and dark themes**, keyboard-draggable handles, visible focus states and reduced-motion support.
- **Responsive** from phone to ultrawide.

<p align="center"><img src="docs/lesson-dark.png" alt="Dark theme" width="70%" /> <img src="docs/mobile.png" alt="Mobile" width="24%" /></p>

## Run it

The fastest way is the live site: **https://farisbadawi.github.io/lemma/** (every push to `main` redeploys it automatically). To run it locally:

Requires Node 20 or newer. There are no accounts or paid services. Everything runs in the browser. The one download from elsewhere is Python itself (Pyodide, from the jsDelivr CDN), fetched the first time you run a code task.

```bash
git clone https://github.com/farisbadawi/lemma.git
cd lemma
npm install
npm run dev        # open the printed URL (http://localhost:5173)
```

Other commands:

```bash
npm test           # unit tests for the maths, the grading, the paths and every worked number (Vitest)
npm run build      # type-check and build static files into dist/
npm run preview    # serve the production build
npm run e2e        # add `-- --quick` for the learning flows alone; end-to-end checks: learning flows plus every lesson and lab rendering without errors (needs npm run dev on port 5199 and Chrome)
node scripts/depth.mjs # guided lessons and independent progression
node scripts/study.mjs # mobile practice, project and backup flow (same server as e2e)
python3 scripts/check-code.py # every code task: the solution passes, the starter does not (needs NumPy)
npm run shots      # regenerate the README screenshots into docs/
```

The production build is a static site (hash routing, relative paths), so `dist/` can be opened from any static host, including GitHub Pages.

## How it is built

React, TypeScript and Vite. KaTeX for typesetting. Hand-written SVG and canvas for every chart, so each figure is exactly as complex as it needs to be. The Geist font is bundled.

```
src/
  math/        pure, framework-free maths: linear algebra, optimizers, network + backprop,
               PCA, k-means, softmax/log-sum-exp, information theory, attention, Bayes
  ui/          design system: Plot (scales, axes, draggable handles, heatmaps), contours,
               controls (sliders, playback), lesson blocks (derivation steps, checks, glossary terms)
  content/     curriculum graph, paths, levels, code tasks, glossary, and extras.json: the mastery
               material and sources for every lesson, with extras.checks.json recomputing its numbers
  lessons/     one file per lesson; each exports the lesson and its Lab instrument
  pages/       home, start (choose a path), lesson workspace, map, lab, live models, study, final test, glossary
```

Mathematics is separated from presentation, so every algorithm is unit tested on its own: hand-worked examples (the dot product of (1,2,3) and (4,5,6) is 32; gradient descent on x² with η = 0.1 shrinks by exactly 0.8 per step), edge cases (zero vectors, singular matrices, logits of 1000, empty clusters) and finite-difference gradient checks of every analytic derivative, including full backpropagation through all three activations.

## Retraining the live models

`scripts/train-lm.py` reads `data_ts/train.txt` and `data_ts/valid.txt` (TinyStories V2, licence CDLA-Sharing-1.0). `scripts/train-digits.py` reads the four MNIST `.gz` files from `data_mnist/`. Both need PyTorch. The data is not in this repository. The exported weights are in `public/models/`.

## Adding a lesson

1. Add or update the topic in `src/content/curriculum.ts` and set `ready: true`.
2. Create `src/lessons/<id>.tsx` exporting a default lesson and a `Lab` instrument. Copy the structure of `vectors.tsx`: question, intuition, figure, mathematics, worked example, derivation, ML connection, mistakes, checks.
3. Register it in `src/lessons/index.ts`.
4. Put any new maths in `src/math/` with tests beside it.
5. Add its mastery material and sources to `src/content/extras.json` and the arithmetic behind it to `src/content/extras.checks.json`. The tests fail until both exist.
