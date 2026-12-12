// Regularization and early stopping: noisy data, ridge-penalized polynomial fits, and gradient descent with a validation set.
import { fitPoly, type Pt } from './ml'
import { mulberry32, randn } from './prob'

/** The smooth curve the data come from. */
export const truth = (x: number) => Math.sin(Math.PI * x)

/** Seeded noisy samples of `truth` on [−1, 1]. Training x are spread out (jittered grid) so every region has data. */
export function makeSplit(seed: number, nTrain = 12, nVal = 40, noise = 0.3) {
  const r = mulberry32(seed)
  const train: Pt[] = Array.from({ length: nTrain }, (_, i) => {
    const x = -1 + (2 * (i + 0.15 + 0.7 * r())) / nTrain
    return { x, y: truth(x) + noise * randn(r) }
  })
  const val: Pt[] = Array.from({ length: nVal }, () => {
    const x = -1 + 2 * r()
    return { x, y: truth(x) + noise * randn(r) }
  })
  return { train, val }
}

/** θ0 + θ1 x + … + θd x^d, evaluated with Horner's rule. */
export const polyEval = (theta: number[], x: number) => theta.reduceRight((acc, c) => acc * x + c, 0)

export const polyMSE = (pts: Pt[], theta: number[]) => pts.reduce((s, p) => s + (polyEval(theta, p.x) - p.y) ** 2, 0) / pts.length

/** n values spaced evenly on a log scale from a to b. */
export const logGrid = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a * Math.pow(b / a, i / (n - 1)))

/** Ridge fit for each λ: minimizes Σ(ŷ−y)² + λ Σ_{k≥1} θ_k², then measures mean squared error on both sets. */
export function lambdaSweep(train: Pt[], val: Pt[], deg: number, lambdas: number[]) {
  return lambdas.map((lambda) => {
    const th = fitPoly(train, deg, lambda) ?? Array(deg + 1).fill(0)
    return { lambda, train: polyMSE(train, th), val: polyMSE(val, th), theta: th }
  })
}

/* ---------- Early stopping: plain gradient descent on scaled polynomial features ---------- */

/** Standardization of the features x, x², …, x^d using training-set mean and spread. */
export function fitScaler(pts: Pt[], deg: number) {
  const mu: number[] = []
  const sd: number[] = []
  for (let k = 1; k <= deg; k++) {
    const v = pts.map((p) => p.x ** k)
    const m = v.reduce((a, b) => a + b, 0) / v.length
    mu.push(m)
    sd.push(Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) || 1)
  }
  return { mu, sd }
}
export type Scaler = ReturnType<typeof fitScaler>

/** Scaled feature vector z_k = (x^k − μ_k)/s_k for k = 1..d. */
export const features = (x: number, sc: Scaler) => sc.mu.map((m, k) => (x ** (k + 1) - m) / sc.sd[k])

/** Prediction with weights w = [b, w1..wd] on scaled features. */
export const predictScaled = (w: number[], x: number, sc: Scaler) => features(x, sc).reduce((s, z, k) => s + w[k + 1] * z, w[0])

export const scaledMSE = (pts: Pt[], w: number[], sc: Scaler) => pts.reduce((s, p) => s + (predictScaled(w, p.x, sc) - p.y) ** 2, 0) / pts.length

/**
 * Full-batch gradient descent on L(w) = (1/n) Σ (ŷ − y)², starting from w = 0.
 * Records train and validation loss and the weights after every epoch (epoch 0 = start).
 */
export function gdRun(train: Pt[], val: Pt[], deg: number, lr: number, epochs: number) {
  const sc = fitScaler(train, deg)
  const Zt = train.map((p) => [1, ...features(p.x, sc)])
  const Zv = val.map((p) => [1, ...features(p.x, sc)])
  const d = deg + 1
  const mseOf = (Z: number[][], pts: Pt[], w: number[]) => {
    let s = 0
    for (let i = 0; i < Z.length; i++) {
      let yh = 0
      for (let k = 0; k < d; k++) yh += Z[i][k] * w[k]
      s += (yh - pts[i].y) ** 2
    }
    return s / Z.length
  }
  const n = train.length
  let w: number[] = Array(d).fill(0)
  const ws: number[][] = [w]
  const tr: number[] = [mseOf(Zt, train, w)]
  const va: number[] = [mseOf(Zv, val, w)]
  for (let e = 0; e < epochs; e++) {
    const g: number[] = Array(d).fill(0)
    for (let i = 0; i < n; i++) {
      let r = -train[i].y
      for (let k = 0; k < d; k++) r += Zt[i][k] * w[k]
      for (let k = 0; k < d; k++) g[k] += (2 / n) * r * Zt[i][k]
    }
    w = w.map((wk, k) => wk - lr * g[k])
    ws.push(w)
    tr.push(mseOf(Zt, train, w))
    va.push(mseOf(Zv, val, w))
  }
  return { sc, ws, train: tr, val: va }
}

/**
 * Early stopping with patience: keep training while validation loss keeps reaching new lows;
 * stop once it has failed to improve for `patience` epochs and roll back to the best epoch.
 */
export function earlyStop(val: number[], patience: number) {
  let best = 0
  for (let e = 1; e < val.length; e++) {
    if (val[e] < val[best]) best = e
    else if (e - best >= patience) return { best, stop: e }
  }
  return { best, stop: val.length - 1 }
}
