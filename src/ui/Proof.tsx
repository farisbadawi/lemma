import { Icon } from './controls'
import { byId } from '../content/curriculum'
import { Steps } from './lesson'
import { Link } from 'react-router-dom'
import { useState } from 'react'

// Each proof ties several lessons in one track to an ML decision.
const proofs: Record<string, [string, string, string, string, string]> = {
  found: [
    'Why do logs preserve the best model?',
    'Compare models on the same observed sequence. Let pᵢ be the positive probability assigned to observation i given earlier observations.',
    String.raw`L=\prod_{i=1}^n p_i|The probability chain rule multiplies these conditional probabilities.
\ln L=\sum_{i=1}^n\ln p_i|Logs undo multiplication because adding exponents multiplies powers with the same base.
L_A>L_B\iff\ln L_A>\ln L_B|The natural logarithm increases everywhere on positive inputs.
\ell=-\frac1n\sum_i\ln p_i|Negation flips the ranking. Dividing by the same positive count keeps it. The best model now has the smallest loss.`,
    'A assigns 0.9 and 0.1. B assigns 0.4 twice. Products are 0.09 and 0.16, so B wins. Averaging raw probabilities would wrongly choose A.',
    'mle',
  ],
  linalg: [
    'Why is a least squares residual perpendicular?',
    'Let X map weights w to predictions. Let r be the target y minus those predictions. Can any small weight adjustment help?',
    String.raw`r=y-Xw|Each entry records what the fit missed.
r(t)=r-tXv|Move weights by t times any direction v. Linearity moves predictions by tXv.
\|r(t)\|^2=\|r\|^2-2t r^\top Xv+t^2\|Xv\|^2|Expand the dot product. The two cross terms are equal.
r^\top Xv=0|At a minimum the linear term must vanish. Otherwise a sufficiently small step of the right sign improves the fit.
X^\top Xw=X^\top y|Choose each coordinate direction for v. Then Xᵀr is zero. Substitute the residual and rearrange.`,
    'For X = [1,2]ᵀ and y = [3,1]ᵀ the fit is w = 5/5 = 1. Residual [2,−1] has dot product zero with X. Dependent columns can make weights nonunique.',
    'normal-eq',
  ],
  calc: [
    'Where does a layer gradient come from?',
    'A dense layer maps an input x to z = Wx + b. Assume later layers have already supplied g, the gradient of scalar loss L with respect to z.',
    String.raw`z_i=\sum_j W_{ij}x_j+b_i|One row computes one output.
\partial z_i/\partial W_{ij}=x_j|Changing one weight changes only its own output row, in proportion to the input.
\partial L/\partial W_{ij}=g_i x_j|Multiply that local slope by the sensitivity arriving at output i.
\nabla_W L=g x^\top|Stack every pair of output sensitivity and input. The resulting rectangle has exactly the shape of W.
\partial L/\partial x_j=\sum_i W_{ij}g_i|An input affects every row. Add all paths to get Wᵀg.`,
    'With x = [2,3] and g = [4,−1], the rows of the weight gradient are [8,12] and [−2,−3]. For a batch, combine these according to the loss reduction.',
    'backprop',
  ],
  prob: [
    'Why does Gaussian noise give squared loss?',
    'Assume independent residuals rᵢ = yᵢ − f(xᵢ) with zero mean and the same fixed Gaussian variance σ².',
    String.raw`p_i=(2\pi\sigma^2)^{-1/2}e^{-r_i^2/(2\sigma^2)}|The density at each target falls exponentially with squared distance.
-\ln p_i=\tfrac12\ln(2\pi\sigma^2)+r_i^2/(2\sigma^2)|Take negative logs to separate scale and error.
-\ln L=\tfrac n2\ln(2\pi\sigma^2)+\tfrac{1}{2\sigma^2}\sum_i r_i^2|Independence multiplies densities. Logs turn that product into a sum.
\arg\max L=\arg\min\sum_i r_i^2|Only the squared residuals depend on model weights. Their coefficient is positive.`,
    'A residual of 2 contributes four times the error of a residual of 1. If each case has a different known variance, its squared error receives its own inverse-variance weight.',
    'linear-regression',
  ],
  opt: [
    'How large can a learning rate be?',
    'Study one direction in a quadratic bowl with curvature λ > 0. Let e be the signed distance to the minimum.',
    String.raw`L(e)=\lambda e^2/2|The positive coefficient controls steepness.
L'(e)=\lambda e|The power rule cancels the half.
e_{t+1}=(1-\eta\lambda)e_t|Subtract the gradient times learning rate η and factor out e.
|1-\eta\lambda|<1|Repeated steps shrink every nonzero error precisely when this multiplier has magnitude below one.
0<\eta<2/\lambda|Solve both inequalities. For a positive definite quadratic the steepest eigenvalue imposes the tightest bound.`,
    'At curvature 4, rate 0.25 reaches zero immediately. Rate 0.4 shrinks while alternating signs. Rate 0.5 never shrinks. A changing landscape need not have this fixed boundary.',
    'convexity',
  ],
  info: [
    'Why is extra coding cost a KL divergence?',
    'Let p be the true distribution and q the predictor. Assume q is positive wherever p is positive. Measure ideal code lengths in bits.',
    String.raw`H(p,q)=-\sum_i p_i\log_2 q_i|Average predicted surprise using actual frequencies.
H(p)=-\sum_i p_i\log_2 p_i|Use the true probabilities for the reference cost.
H(p,q)-H(p)=\sum_i p_i\log_2(p_i/q_i)|Subtract and combine logarithms. The result is KL divergence.
-\ln u\ge 1-u|The curve for negative log lies above its tangent at one.
D_{KL}(p\Vert q)\ln 2\ge\sum_{p_i>0}(p_i-q_i)\ge0|Apply the bound with u = qᵢ/pᵢ. The included p values sum to one and the included q values sum to at most one.`,
    'If the true outcome is always heads and q assigns heads one half, the true entropy is zero and the wasted cost is one bit per toss.',
    'entropy',
  ],
  ml: [
    'Why does test error split into three parts?',
    'Fix one input. Write its true mean as m, the noisy target as m + ε, and a predictor trained on a random dataset as F. Assume independent zero-mean test noise.',
    String.raw`\mu=\mathbb E[F]|Average predictions across possible training datasets.
F-y=(F-\mu)+(\mu-m)-\varepsilon|Insert the average prediction and separate fluctuation, bias and noise.
\mathbb E[F-\mu]=\mathbb E[\varepsilon]=0|The fluctuation is centered by definition. Noise is centered by assumption.
\mathbb E[(F-y)^2]=\mathrm{Var}(F)+(\mu-m)^2+\mathbb E[\varepsilon^2]|Expand the square. Centering kills products with the fixed bias. Independence kills the remaining mixed term.`,
    'Suppose F is equally likely to be 2 or 4, m is 4 and noise variance is 2. The expected error is 1 + 1 + 2 = 4. Reducing bias alone leaves two other sources.',
    'bias-variance',
  ],
  dl: [
    'Why is the softmax gradient so simple?',
    'A classifier produces scores z. Let y be a target distribution whose entries sum to one, and p the predicted probabilities.',
    String.raw`S=\sum_j e^{z_j},\quad p_i=e^{z_i}/S|Normalize positive scores by their shared total.
L=-\sum_i y_i(z_i-\ln S)|Substitute log probabilities into cross-entropy.
L=\ln S-\sum_i y_i z_i|The normalizer occurs once because target mass sums to one.
\partial_{z_k}\ln S=e^{z_k}/S|Only the kth exponential changes. Apply the log derivative.
\partial_{z_k}L=p_k-y_k|The derivative of the linear term extracts its kth coefficient.`,
    'For probabilities [0.7,0.3] and second-class target, gradients are [0.7,−0.7]. They sum to zero because shifting all logits equally changes no probability.',
    'logistic-regression',
  ],
  arch: [
    'Why can gradients disappear through time?',
    'A scalar recurrent state reuses weight w. At step t the input contribution is xₜ and the activation is tanh.',
    String.raw`h_t=\tanh(wh_{t-1}+x_t)|The previous state passes through multiplication and a bounded activation.
\partial h_t/\partial h_{t-1}=w(1-h_t^2)|The local derivative of tanh is one minus its output squared.
\partial h_T/\partial h_0=\prod_{t=1}^T w(1-h_t^2)|The chain rule multiplies these local slopes through time.
|\partial h_T/\partial h_0|\le |w|^T|Every activation factor lies between zero and one. Large activations can shrink the product even further.`,
    'With |w| = 0.5 and ten steps, the bound is 1/1024. This concerns the initial-state gradient. A shared weight also receives shorter paths from later uses.',
    'lstm',
  ],
  gen: [
    'Where does the variational lower bound come from?',
    'For observation x and latent z, let q(z|x) approximate the true posterior. Assume positive densities and finite expectations. All averages below use q.',
    String.raw`p(x,z)=p(z|x)p(x)|Factor the joint into posterior times evidence.
\ln p(x)=\ln p(x,z)-\ln p(z|x)|Take logs and isolate the evidence.
\ln p(x)=\mathbb E_q\ln\frac{p(x,z)}{q(z|x)}+D_{KL}(q\Vert p(z|x))|Add and subtract log q and average. The evidence does not depend on z.
\ln p(x)\ge\mathbb E_q\ln p(x|z)-D_{KL}(q\Vert p(z))|Drop the nonnegative posterior gap. Factor the joint the other way to expose reconstruction and the prior penalty.`,
    'If expected log likelihood is −5 and the prior penalty is 2, the bound is −7. A posterior gap of 0.4 gives log evidence −6.6. The two KL terms compare different distributions.',
    'vae',
  ],
  rl: [
    'Why do Bellman updates converge?',
    'In a finite discounted decision process with bounded rewards, compare two value estimates V and W. Let δ be their largest absolute disagreement over states.',
    String.raw`Q_V(s,a)=\mathbb E[r+\gamma V(s')\mid s,a]|Back up the immediate reward and discounted next value for one action.
|Q_V-Q_W|\le\gamma\delta|Subtract the backups. Rewards cancel. An average cannot exceed the largest absolute difference.
|\max_a Q_V-\max_a Q_W|\le\gamma\delta|Every action shifts by at most this amount, so the winner cannot move farther even if it changes.
\|T^k V-T^k W\|_\infty\le\gamma^k\delta|Repeat the bound for the optimal backup T. For γ below one successive differences form a summable geometric bound, giving a unique limit.`,
    'With γ = 0.5 an initial gap of 8 shrinks to at most 1 after three sweeps. At γ = 1 this argument no longer guarantees convergence.',
    'value-iter',
  ],
  num: [
    'Why can a smaller gradient-check step hurt?',
    'Consider a smooth scalar function evaluated with small absolute numerical errors. Compare nearby values at distance h on either side.',
    String.raw`f(x\pm h)\approx f(x)\pm hf'(x)+h^2f''(x)/2\pm h^3f'''(x)/6|Expand to third order. Odd terms switch signs.
\frac{f(x+h)-f(x-h)}{2h}\approx f'(x)+h^2f'''(x)/6|Subtract the two expansions. Constant and even terms disappear.
E(h)\approx Ah^2+B/h|The first error shrinks quadratically. Evaluation noise gets divided by the small step. A and B model their magnitudes.
h=(B/(2A))^{1/3}|For positive A and B, set the derivative 2Ah−B/h² to zero and solve.`,
    'Halving h quarters the leading truncation error while doubling the noise term. Test several scales and avoid points where a derivative does not exist.',
    'gradcheck',
  ],
}
export const proofRows = (id: string) =>
  proofs[byId[id].track][2].split('\n').map((line) => {
    const k = line.lastIndexOf('|')
    return [line.slice(0, k), line.slice(k + 1)] as [string, string]
  })
export function Proof({ id }: { id: string }) {
  const [title, opening, , example, target] = proofs[byId[id].track]
  const rows = proofRows(id)
  const [count, set] = useState(1)
  return (
    <details className="studybox fold">
      <summary>
        <span>
          {title}
          <small>{target === id ? 'The key derivation behind this lesson' : 'A key derivation from this track'}, rebuilt one line at a time</small>
        </span>
        <span className="chev">
          <Icon name="chev" size={14} />
        </span>
      </summary>
      <p>{opening}</p>
      <Steps rows={rows.slice(0, count)} game={false} />
      {count < rows.length ? (
        <>
          <p>Before you reveal it, write the next line yourself and say why it follows.</p>
          <div className="studyrow">
            <button className="btn primary" onClick={() => set(count + 1)}>
              Reveal step {count + 1} of {rows.length}
            </button>
            <button className="btn ghost" onClick={() => set(rows.length)}>
              Show all steps
            </button>
          </div>
        </>
      ) : (
        <>
          <p>{example}</p>
          <div className="studyrow">
            {target !== id && (
              <Link className="tlink" to={'/learn/' + target}>
                {byId[target].title} <Icon name="arrow" size={14} />
              </Link>
            )}
            <button className="btn ghost" onClick={() => set(1)}>
              Start again
            </button>
          </div>
        </>
      )}
    </details>
  )
}
