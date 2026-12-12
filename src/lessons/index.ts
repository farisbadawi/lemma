import type { ComponentType } from 'react'

type Mod = { default: ComponentType; Lab: ComponentType }

/** Full lessons, code-split so each loads only when opened. Each module also exports its main instrument as `Lab`. */
export const LESSONS: Record<string, () => Promise<Mod>> = {
  vectors: () => import('./vectors'),
  derivatives: () => import('./derivatives'),
  'linear-regression': () => import('./linreg'),
  'gradient-descent': () => import('./gd'),
  'logistic-regression': () => import('./logistic'),
  backprop: () => import('./backprop'),
  pca: () => import('./pca'),
  kmeans: () => import('./kmeans'),
  bayes: () => import('./bayes'),
  entropy: () => import('./entropy'),
  attention: () => import('./attention'),
}

export const LABS: { id: string; title: string; desc: string }[] = [
  { id: 'vectors', title: 'Dot product and projection', desc: 'Drag two vectors. Watch the dot product, angle, cosine similarity and projection update.' },
  { id: 'derivatives', title: 'Gradient field', desc: 'Move a point on a surface and see the gradient, level sets and directional derivatives.' },
  { id: 'linear-regression', title: 'Least squares', desc: 'Drag data and the line. Residual squares make the loss literal.' },
  { id: 'gradient-descent', title: 'Optimizer playground', desc: 'Five landscapes, four optimizers, any learning rate. Step, play and compare.' },
  { id: 'logistic-regression', title: 'Logistic classifier', desc: 'Weights, logits and probabilities on a 2D dataset you can edit and train.' },
  { id: 'backprop', title: 'Network inspector', desc: 'A 2-layer network on XOR, circles or moons, with every forward value and gradient visible.' },
  { id: 'pca', title: 'Principal components', desc: 'Shape a 2D cloud and read its covariance, eigenvectors and reconstruction error.' },
  { id: 'kmeans', title: 'k-means stepper', desc: 'Place centroids, then alternate assignment and update steps by hand.' },
  { id: 'bayes', title: 'Diagnostic test', desc: 'Prevalence, sensitivity and specificity as areas. The posterior is a ratio of rectangles.' },
  { id: 'entropy', title: 'Entropy and divergence', desc: 'Shape two distributions and read entropy, cross-entropy and KL in bits.' },
  { id: 'attention', title: 'Attention head', desc: 'Four tokens, editable projections, and the full Q, K, V, score and weight matrices.' },
]
