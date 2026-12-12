// The curriculum graph. Lessons marked `ready` have full content; the rest are planned and shown honestly as such.
export type TrackId = 'found' | 'linalg' | 'calc' | 'prob' | 'opt' | 'info' | 'ml' | 'dl' | 'arch' | 'gen' | 'rl' | 'num'
export type Topic = { id: string; title: string; track: TrackId; summary: string; prereqs: string[]; essential: boolean; ready?: boolean; minutes?: number; keywords?: string }

export const TRACKS: { id: TrackId; no: string; title: string; blurb: string }[] = [
  { id: 'found', no: '01', title: 'Foundations', blurb: 'The language everything else is written in: notation, functions, graphs, exponents and logs.' },
  { id: 'linalg', no: '02', title: 'Linear algebra', blurb: 'Data as vectors, models as matrices. How similarity, projection and transformation are computed.' },
  { id: 'calc', no: '03', title: 'Calculus', blurb: 'How outputs respond to inputs. The machinery behind every gradient a network computes.' },
  { id: 'prob', no: '04', title: 'Probability and statistics', blurb: 'Reasoning under uncertainty, and the likelihoods that loss functions are secretly built from.' },
  { id: 'opt', no: '05', title: 'Optimization', blurb: 'Turning "make the loss small" into an algorithm, and understanding when it struggles.' },
  { id: 'info', no: '06', title: 'Information theory', blurb: 'Measuring surprise. Why cross-entropy is the loss for classification.' },
  { id: 'ml', no: '07', title: 'Core machine learning', blurb: 'Classical models where each piece of maths above shows up in a working algorithm.' },
  { id: 'dl', no: '08', title: 'Deep learning', blurb: 'Stacked differentiable layers, trained end to end, up to the transformer block.' },
  { id: 'arch', no: '09', title: 'Network architectures', blurb: 'The major families of networks, each a different answer to what structure the data has.' },
  { id: 'gen', no: '10', title: 'Generative models', blurb: 'Models that learn a distribution well enough to sample new data from it.' },
  { id: 'rl', no: '11', title: 'Reinforcement learning', blurb: 'Learning from reward instead of labels: values, policies and the Bellman equation.' },
  { id: 'num', no: '12', title: 'Numerical foundations', blurb: 'What changes when real numbers become 32-bit floats on a GPU.' },
]

const T = (id: string, title: string, track: TrackId, summary: string, prereqs: string[], essential = true, extra: Partial<Topic> = {}): Topic => ({ id, title, track, summary, prereqs, essential, ...extra })

export const TOPICS: Topic[] = [
  T('notation', 'Notation, indices, sums and products', 'found', 'Reading Σ, Π, subscripts and the shorthand used in every ML paper.', []),
  T('functions', 'Variables, equations and functions', 'found', 'Inputs, outputs and the idea of a mapping.', []),
  T('graphs', 'Graphs, slope and transformations', 'found', 'Seeing functions as curves; shifting, stretching and reflecting them.', ['functions']),
  T('explog', 'Exponents and logarithms', 'found', 'Growth, decay, and why logs turn products into sums.', ['functions']),

  T('vectors', 'Vectors, norms and the dot product', 'linalg', 'Length, distance, angle and similarity, from one operation.', ['notation', 'graphs'], true, { ready: true, minutes: 25, keywords: 'dot product cosine similarity norm projection orthogonal embedding' }),
  T('matrices', 'Matrices as transformations', 'linalg', 'Matrix multiplication is composition of linear maps.', ['vectors']),
  T('span', 'Span, basis, rank and null space', 'linalg', 'Which outputs a matrix can reach, and which inputs it erases.', ['matrices'], false),
  T('systems', 'Linear systems, inverses and determinants', 'linalg', 'Solving Ax = b, and when no unique solution exists.', ['matrices']),
  T('eigen', 'Eigenvectors and PSD matrices', 'linalg', 'Directions a matrix only stretches; the geometry of covariance.', ['systems']),
  T('svd', 'Singular value decomposition', 'linalg', 'Every matrix as rotate, scale, rotate.', ['eigen'], false),

  T('derivatives', 'Derivatives and gradients', 'calc', 'Rates of change in one dimension, then the gradient in many.', ['graphs', 'vectors'], true, { ready: true, minutes: 30, keywords: 'derivative slope tangent limit gradient partial directional steepest ascent' }),
  T('chain', 'The chain rule in many dimensions', 'calc', 'How sensitivities multiply through a composition.', ['derivatives']),
  T('jacobian', 'Jacobians and Hessians', 'calc', 'All first and second derivatives of a vector function, as matrices.', ['chain', 'matrices'], false),
  T('taylor', 'Taylor approximations and curvature', 'calc', 'Local polynomial models of a function, and what curvature means for steps.', ['derivatives'], false),
  T('integrals', 'Integrals and probability', 'calc', 'Area under a curve as accumulated probability.', ['derivatives'], false),
  T('autodiff', 'Computational graphs and autodiff', 'calc', 'How frameworks compute exact gradients mechanically.', ['chain']),

  T('bayes', 'Conditional probability and Bayes’ theorem', 'prob', 'Updating beliefs with evidence, and why base rates dominate.', ['notation'], true, { ready: true, minutes: 20, keywords: 'probability conditional prior posterior likelihood base rate false positive' }),
  T('randvars', 'Random variables and distributions', 'prob', 'Bernoulli, categorical, Gaussian and friends.', ['bayes']),
  T('joint', 'Joint, marginal and conditional distributions', 'prob', 'Independence and conditional independence.', ['randvars']),
  T('expectation', 'Expectation, variance and covariance', 'prob', 'Averages, spread and how two quantities move together.', ['randvars']),
  T('clt', 'Sampling and the central limit theorem', 'prob', 'Why averages of noisy things look Gaussian.', ['expectation'], false),
  T('mle', 'Likelihood, MLE and MAP', 'prob', 'Where squared error and cross-entropy losses come from.', ['expectation', 'explog']),
  T('markov', 'Markov chains and MCMC', 'prob', 'Stationary distributions and sampling by random walks.', ['joint'], false),
  T('causation', 'Uncertainty, correlation and causation', 'prob', 'What data can and cannot tell you.', ['expectation'], false),

  T('gradient-descent', 'Gradient descent', 'opt', 'Learning rates, convergence, oscillation, divergence, and momentum and Adam.', ['derivatives', 'linear-regression'], true, { ready: true, minutes: 30, keywords: 'learning rate convergence divergence momentum adam rmsprop optimizer step trajectory' }),
  T('sgd', 'Batch, stochastic and mini-batch', 'opt', 'Trading gradient accuracy for speed.', ['gradient-descent']),
  T('convexity', 'Convexity, saddles and conditioning', 'opt', 'The shapes that make optimization easy or hard.', ['gradient-descent', 'eigen'], false),
  T('scaling', 'Feature scaling', 'opt', 'Why standardizing inputs speeds up training.', ['gradient-descent']),
  T('lagrange', 'Constraints and Lagrange multipliers', 'opt', 'Optimizing on a surface; the maths behind SVMs.', ['derivatives'], false),
  T('regularization', 'Regularization and early stopping', 'opt', 'Penalizing complexity to generalize better.', ['gradient-descent']),

  T('entropy', 'Entropy, cross-entropy and KL divergence', 'info', 'Measuring surprise, and why classifiers minimize cross-entropy.', ['bayes', 'explog'], true, { ready: true, minutes: 25, keywords: 'entropy cross-entropy kl divergence bits surprise information' }),
  T('mutual-info', 'Mutual information', 'info', 'How much knowing one variable tells you about another.', ['entropy', 'joint'], false),

  T('linear-regression', 'Linear regression and loss', 'ml', 'Fitting a line by minimizing squared error; the loss as a surface.', ['vectors', 'derivatives'], true, { ready: true, minutes: 30, keywords: 'least squares mse residual loss fit slope intercept normal equation' }),
  T('normal-eq', 'Least squares and the normal equation', 'ml', 'The closed-form solution and its geometry.', ['linear-regression', 'systems']),
  T('logistic-regression', 'Logistic regression and softmax', 'ml', 'Logits, sigmoid, decision boundaries, cross-entropy, softmax and temperature.', ['linear-regression', 'gradient-descent'], true, { ready: true, minutes: 35, keywords: 'sigmoid logit odds decision boundary classification softmax temperature cross-entropy' }),
  T('knn', 'k-nearest neighbours', 'ml', 'Classification by proximity, and the choice of distance.', ['vectors']),
  T('kmeans', 'k-means clustering', 'ml', 'Alternating assignment and update steps; sensitivity to initialization.', ['vectors'], true, { ready: true, minutes: 20, keywords: 'clustering centroid inertia unsupervised assignment' }),
  T('pca', 'Principal component analysis', 'ml', 'Covariance, principal directions, explained variance and reconstruction.', ['vectors'], true, { ready: true, minutes: 30, keywords: 'pca principal components covariance eigenvector dimensionality reduction variance projection' }),
  T('naive-bayes', 'Naive Bayes', 'ml', 'Classification with Bayes’ theorem and an independence assumption.', ['bayes']),
  T('ensembles', 'Bagging and random forests', 'ml', 'Averaging many high-variance models.', ['trees', 'bias-variance'], false),
  T('boosting', 'Gradient boosting', 'ml', 'Fitting each new model to the previous models’ errors.', ['trees', 'gradient-descent'], false),
  T('cv', 'Train, validation, test and cross-validation', 'ml', 'Estimating performance on data the model has not seen.', ['bias-variance']),
  T('gp', 'Gaussian processes', 'ml', 'Distributions over functions; kernels as similarity.', ['expectation', 'svm'], false),
  T('gmm', 'Gaussian mixtures and EM', 'ml', 'Soft clustering with probabilities.', ['kmeans', 'mle'], false),
  T('svm', 'Support vector machines', 'ml', 'Margins and the kernel idea.', ['logistic-regression', 'lagrange'], false),
  T('trees', 'Decision trees and information gain', 'ml', 'Choosing splits by impurity reduction.', ['entropy'], false),
  T('bias-variance', 'Bias, variance and generalization', 'ml', 'Underfitting, overfitting and what test error measures.', ['linear-regression']),
  T('l1l2', 'L1 and L2 regularization', 'ml', 'Shrinkage, sparsity and their geometry.', ['regularization']),
  T('metrics', 'Metrics, thresholds, ROC and calibration', 'ml', 'Evaluating classifiers beyond accuracy.', ['logistic-regression']),

  T('backprop', 'Neural networks and backpropagation', 'dl', 'A small network you can inspect: forward values, backward gradients, training.', ['logistic-regression', 'derivatives'], true, { ready: true, minutes: 40, keywords: 'neural network mlp perceptron layer activation forward backward chain rule weights bias hidden' }),
  T('activations', 'Activation functions', 'dl', 'ReLU, tanh, sigmoid, GELU and their derivatives.', ['backprop']),
  T('shapes', 'Tensor shapes in networks', 'dl', 'Tracking dimensions through layers and batches.', ['backprop', 'matrices']),
  T('init', 'Initialization and vanishing gradients', 'dl', 'Keeping signal variance stable through depth.', ['backprop']),
  T('norm-dropout', 'Normalization, dropout and residuals', 'dl', 'Tools that make deep networks trainable.', ['init']),
  T('conv', 'Convolution, padding, stride and pooling', 'dl', 'Weight sharing over space.', ['shapes']),
  T('embeddings', 'Embeddings and position', 'dl', 'Learned vectors for discrete tokens.', ['vectors']),
  T('attention', 'Scaled dot-product attention', 'dl', 'Queries, keys, values, the score matrix, scaling and masking.', ['vectors', 'logistic-regression'], true, { ready: true, minutes: 35, keywords: 'attention transformer query key value softmax mask causal scaled dot product self-attention' }),
  T('transformer', 'The transformer block', 'dl', 'Attention, MLP, residuals and normalization together.', ['attention', 'norm-dropout']),

  T('cnn', 'Convolutional networks', 'arch', 'Stacking convolutions into feature hierarchies; receptive fields.', ['conv']),
  T('resnet', 'Residual networks', 'arch', 'Skip connections and why very deep networks train.', ['cnn', 'norm-dropout']),
  T('rnn', 'Recurrent networks', 'arch', 'Hidden state over time and backpropagation through time.', ['backprop', 'shapes']),
  T('lstm', 'LSTMs and GRUs', 'arch', 'Gates that control what to remember, and why they fix vanishing gradients.', ['rnn', 'init']),
  T('seq2seq', 'Sequence-to-sequence models', 'arch', 'Encoders, decoders and the origin of attention.', ['lstm', 'attention'], false),
  T('autoencoder', 'Autoencoders', 'arch', 'Compress and reconstruct; nonlinear PCA.', ['backprop', 'pca']),
  T('gnn', 'Graph neural networks', 'arch', 'Message passing over nodes and edges.', ['backprop', 'matrices'], false),
  T('moe', 'Mixture of experts', 'arch', 'Routing tokens to specialised sub-networks.', ['transformer'], false),
  T('contrastive', 'Contrastive and self-supervised learning', 'arch', 'Learning embeddings without labels.', ['embeddings', 'entropy'], false),

  T('vae', 'Variational autoencoders', 'gen', 'Latent variables, the ELBO and the reparameterization trick.', ['autoencoder', 'entropy', 'mle']),
  T('gan', 'Generative adversarial networks', 'gen', 'A generator and a discriminator playing a minimax game.', ['backprop', 'entropy']),
  T('flows', 'Normalizing flows', 'gen', 'Invertible maps and the change-of-variables formula.', ['jacobian', 'mle'], false),
  T('diffusion', 'Diffusion models', 'gen', 'Learning to reverse gradual noising.', ['vae', 'clt']),
  T('lm', 'Autoregressive language models', 'gen', 'Next-token prediction, sampling and perplexity.', ['transformer', 'entropy']),

  T('mdp', 'Markov decision processes', 'rl', 'States, actions, rewards, discounting and the Bellman equation.', ['expectation']),
  T('value-iter', 'Value and policy iteration', 'rl', 'Dynamic programming when the model is known.', ['mdp']),
  T('qlearning', 'Q-learning and deep Q-networks', 'rl', 'Learning action values from experience.', ['value-iter', 'gradient-descent']),
  T('policy-grad', 'Policy gradients and actor-critic', 'rl', 'Differentiating expected reward directly.', ['qlearning', 'mle']),

  T('floats', 'Floating-point numbers', 'num', 'Precision, overflow and underflow.', ['explog']),
  T('lse', 'Stability and the log-sum-exp trick', 'num', 'Computing softmax and cross-entropy without overflow.', ['floats', 'logistic-regression']),
  T('conditioning', 'Conditioning and sensitivity', 'num', 'When small input errors become large output errors.', ['systems'], false),
  T('broadcasting', 'Broadcasting and tensor dimensions', 'num', 'Implicit shape expansion and its traps.', ['shapes']),
  T('gradcheck', 'Finite-difference gradient checking', 'num', 'Verifying backprop numerically.', ['derivatives', 'backprop']),
]

export const byId = Object.fromEntries(TOPICS.map((t) => [t.id, t])) as Record<string, Topic>
export const READY = TOPICS.filter((t) => t.ready)

/** The recommended first path, in teaching order. */
export const CORE_PATH = ['vectors', 'derivatives', 'linear-regression', 'gradient-descent', 'logistic-regression', 'backprop']
/** Suggested order for everything that has a full lesson. */
export const READY_ORDER = [...CORE_PATH, 'pca', 'kmeans', 'bayes', 'entropy', 'attention']

/** Lessons that list `id` as a prerequisite. */
export const unlocks = (id: string) => TOPICS.filter((t) => t.prereqs.includes(id))
