// "Write the code" tasks. Each is plain Python with NumPy, checked by hidden tests that run in the learner's browser.
// scripts/check-code.py runs every solution against its tests, and confirms that each starter does not already pass.
export type CodeTask = { title: string; ask: string; starter: string; tests: string; solution: string; note: string }

const py = (s: TemplateStringsArray) => s.raw[0].replace(/^\n/, '').replace(/\s+$/, '\n')

export const CODE: Record<string, CodeTask> = {
  vectors: {
    title: 'Cosine similarity from scratch',
    ask: 'Write the similarity measure that search engines use to compare two pieces of text: the dot product divided by both lengths.',
    starter: py`
import numpy as np

def cosine(u, v):
    # 1. the dot product of u and v
    # 2. the length of each vector
    # 3. divide
    return 0.0

print(cosine(np.array([3., 1.]), np.array([1., 2.])))
`,
    tests: py`
check('same direction gives 1', cosine(np.array([1., 2.]), np.array([10., 20.])), 1)
check('right angle gives 0', cosine(np.array([1., 0.]), np.array([0., 5.])), 0)
check('opposite directions give -1', cosine(np.array([1., 1.]), np.array([-3., -3.])), -1)
check('works with 100 numbers', cosine(np.arange(100.), np.ones(100)), 0.8638, 1e-3)
`,
    solution: py`
import numpy as np

def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))

print(cosine(np.array([3., 1.]), np.array([1., 2.])))
`,
    note: 'Length cancels, so a long document and a short one about the same topic can still score close to 1.',
  },
  matrices: {
    title: 'Matrix multiplication with loops',
    ask: 'Compute AB yourself, using only loops, multiplication and addition. Every entry is one row of A dotted with one column of B.',
    starter: py`
import numpy as np

def matmul(A, B):
    rows, inner = A.shape
    inner2, cols = B.shape
    C = np.zeros((rows, cols))
    # fill in every C[i, j]
    return C

print(matmul(np.array([[1., 2.], [3., 4.]]), np.eye(2)))
`,
    tests: py`
A = np.array([[1., 2.], [3., 4.]]); B = np.array([[0., 1.], [1., 0.]])
check('2 by 2', matmul(A, B), [[2, 1], [4, 3]])
check('order matters', matmul(B, A), [[3, 4], [1, 2]])
R = np.arange(12.).reshape(3, 4); S = np.arange(8.).reshape(4, 2)
check('3 by 4 times 4 by 2', matmul(R, S), R.dot(S))
`,
    solution: py`
import numpy as np

def matmul(A, B):
    rows, inner = A.shape
    inner2, cols = B.shape
    C = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            for k in range(inner):
                C[i, j] += A[i, k] * B[k, j]
    return C

print(matmul(np.array([[1., 2.], [3., 4.]]), np.eye(2)))
`,
    note: 'Three nested loops means rows × inner × columns multiplications. That count is what a GPU is built to speed up.',
  },
  derivatives: {
    title: 'A derivative without any rules',
    ask: 'Estimate the gradient of any function numerically: nudge one input at a time up and down by h, and divide the change by 2h.',
    starter: py`
import numpy as np

def gradient(f, x, h=1e-5):
    g = np.zeros_like(x)
    # for each position i: nudge x[i] up and down, compare f
    return g

print(gradient(lambda x: x[0]**2 + 3*x[1], np.array([2., 1.])))
`,
    tests: py`
check('x squared plus 3y', gradient(lambda x: x[0]**2 + 3*x[1], np.array([2., 1.])), [4, 3], 1e-4)
check('a product', gradient(lambda x: x[0]*x[1]*x[2], np.array([1., 2., 3.])), [6, 3, 2], 1e-4)
p = np.array([1., 2.]); gradient(lambda x: x.sum(), p)
check('leaves x as it found it', p, [1, 2], 1e-12)
`,
    solution: py`
import numpy as np

def gradient(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g

print(gradient(lambda x: x[0]**2 + 3*x[1], np.array([2., 1.])))
`,
    note: 'This needs two function calls per input. Backpropagation gets every slope from one backward pass, which is why networks can be trained at all.',
  },
  bayes: {
    title: 'What a positive test really means',
    ask: 'Return the probability of having the condition after a positive test, from the prevalence, the sensitivity and the specificity.',
    starter: py`
def posterior(prevalence, sensitivity, specificity):
    # people with the condition who test positive
    # people without it who test positive anyway
    # what share of all positives really have it?
    return 0.0

print(posterior(0.01, 0.90, 0.91))
`,
    tests: py`
check('rare condition', posterior(0.01, 0.90, 0.91), 0.0917, 1e-3)
check('common condition', posterior(0.5, 0.90, 0.91), 0.9091, 1e-3)
check('a perfect test', posterior(0.01, 1.0, 1.0), 1)
check('a coin flip teaches nothing', posterior(0.2, 0.5, 0.5), 0.2)
`,
    solution: py`
def posterior(prevalence, sensitivity, specificity):
    true_positive = prevalence * sensitivity
    false_positive = (1 - prevalence) * (1 - specificity)
    return true_positive / (true_positive + false_positive)

print(posterior(0.01, 0.90, 0.91))
`,
    note: 'With 1% prevalence, about 9 in 100 positives are real. The healthy group is so large that its few mistakes outnumber the true cases.',
  },
  'linear-regression': {
    title: 'The loss and its slope',
    ask: 'For predictions w·x + b, return the mean squared error, and its slope with respect to w and b.',
    starter: py`
import numpy as np

def loss_and_slopes(w, b, x, y):
    # predictions, then errors (prediction minus target)
    loss, dw, db = 0.0, 0.0, 0.0
    return loss, dw, db

x = np.array([1., 2., 3.]); y = np.array([2., 4., 6.])
print(loss_and_slopes(0., 0., x, y))
`,
    tests: py`
x = np.array([1., 2., 3.]); y = np.array([2., 4., 6.])
check('a perfect fit has no loss and no slope', loss_and_slopes(2., 0., x, y), (0, 0, 0))
check('loss at w = 0, b = 0', loss_and_slopes(0., 0., x, y)[0], 56/3)
w, b, h = 0.7, -0.4, 1e-5
f = lambda w, b: np.mean((w*x + b - y)**2)
check('slope for w matches a nudge', loss_and_slopes(w, b, x, y)[1], (f(w+h, b) - f(w-h, b))/(2*h), 1e-4)
check('slope for b matches a nudge', loss_and_slopes(w, b, x, y)[2], (f(w, b+h) - f(w, b-h))/(2*h), 1e-4)
`,
    solution: py`
import numpy as np

def loss_and_slopes(w, b, x, y):
    error = w * x + b - y
    loss = np.mean(error ** 2)
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    return loss, dw, db

x = np.array([1., 2., 3.]); y = np.array([2., 4., 6.])
print(loss_and_slopes(0., 0., x, y))
`,
    note: 'The tests compare your slopes with a tiny nudge of w and b. That is how people check gradient code in practice.',
  },
  'gradient-descent': {
    title: 'The loop that trains every network',
    ask: 'Start at x. On each step, move against the slope, scaled by the learning rate. Return every position you visited, including the start.',
    starter: py`
def descend(slope, x, rate, steps):
    path = [x]
    # repeat: x = x - rate * slope(x), and remember it
    return path

# f(x) = x squared has slope 2x
print(descend(lambda x: 2*x, 4.0, 0.1, 5))
`,
    tests: py`
p = descend(lambda x: 2*x, 4.0, 0.25, 3)
check('three steps, four positions', len(p), 4)
check('each step halves the distance', p, [4, 2, 1, 0.5])
check('settles at the minimum', descend(lambda x: 2*(x-3), 0.0, 0.1, 200)[-1], 3, 1e-6)
check('too large a rate runs away', abs(descend(lambda x: 2*x, 1.0, 1.1, 50)[-1]) > 1000, True)
`,
    solution: py`
def descend(slope, x, rate, steps):
    path = [x]
    for _ in range(steps):
        x = x - rate * slope(x)
        path.append(x)
    return path

# f(x) = x squared has slope 2x
print(descend(lambda x: 2*x, 4.0, 0.1, 5))
`,
    note: 'For x squared, a rate above 1 multiplies the distance by more than 1 in size on every step, so it grows instead of shrinking.',
  },
  'logistic-regression': {
    title: 'Softmax and its famous gradient',
    ask: 'Turn scores into probabilities without overflowing, then return the cross-entropy loss and its gradient for the correct class.',
    starter: py`
import numpy as np

def softmax(scores):
    # subtract the largest score first, so exp never overflows
    return scores

def loss_and_gradient(scores, correct):
    p = softmax(scores)
    loss = 0.0
    gradient = np.zeros_like(p)
    return loss, gradient

print(softmax(np.array([1., 2., 3.])))
`,
    tests: py`
check('probabilities', softmax(np.array([1., 2., 3.])), [0.0900, 0.2447, 0.6652], 1e-3)
check('huge scores do not overflow', softmax(np.array([1000., 1000.])), [0.5, 0.5])
check('does not change its input', (lambda z: (softmax(z), z)[1])(np.array([1., 2.])), [1, 2])
l, g = loss_and_gradient(np.array([1., 2., 3.]), 0)
check('loss', l, 2.4076, 1e-3)
check('gradient is p minus the target', g, [-0.9100, 0.2447, 0.6652], 1e-3)
`,
    solution: py`
import numpy as np

def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()

def loss_and_gradient(scores, correct):
    p = softmax(scores)
    loss = -np.log(p[correct])
    gradient = p.copy()
    gradient[correct] -= 1
    return loss, gradient

print(softmax(np.array([1., 2., 3.])))
`,
    note: 'Probability minus target: the gradient entries always add up to zero, because raising every score equally changes nothing.',
  },
  entropy: {
    title: 'The cost of believing the wrong thing',
    ask: 'Compute the KL divergence in bits: the extra cost of predicting q when the truth is p. Skip outcomes that never happen.',
    starter: py`
import numpy as np

def kl(p, q):
    # sum of p * log2(p / q), only where p > 0
    return 0.0

print(kl(np.array([1., 0.]), np.array([0.5, 0.5])))
`,
    tests: py`
check('a perfect belief costs nothing', kl(np.array([.2, .8]), np.array([.2, .8])), 0)
check('certain truth, fair-coin belief', kl(np.array([1., 0.]), np.array([.5, .5])), 1)
a, b = np.array([.5, .5]), np.array([.9, .1])
check('one direction', kl(a, b), 0.7370, 1e-3)
check('the other direction is different', kl(b, a), 0.5310, 1e-3)
`,
    solution: py`
import numpy as np

def kl(p, q):
    seen = p > 0
    return np.sum(p[seen] * np.log2(p[seen] / q[seen]))

print(kl(np.array([1., 0.]), np.array([0.5, 0.5])))
`,
    note: 'KL is not a distance: swapping p and q changes the answer. Which way round you use it changes what a model learns.',
  },
  backprop: {
    title: 'Backpropagation, by hand',
    ask: 'A network with one hidden layer: hidden = tanh(W1 x), output = w2 · hidden, loss = (output - target) squared. Return the loss and the gradient for both sets of weights.',
    starter: py`
import numpy as np

def forward_backward(W1, w2, x, target):
    # forward
    hidden = np.tanh(W1 @ x)
    output = w2 @ hidden
    loss = (output - target) ** 2
    # backward: start from the loss and work towards the input
    grad_w2 = np.zeros_like(w2)
    grad_W1 = np.zeros_like(W1)
    return loss, grad_W1, grad_w2

W1 = np.array([[.5, -.3], [.8, .2]]); w2 = np.array([1., -1.])
print(forward_backward(W1, w2, np.array([1., 2.]), 0.5))
`,
    tests: py`
W1 = np.array([[.5, -.3], [.8, .2], [-.4, .9]]); w2 = np.array([1., -1., .5]); x = np.array([1., 2.]); t = 0.5
f = lambda A, b: (b @ np.tanh(A @ x) - t)**2
l, G1, g2 = forward_backward(W1, w2, x, t)
def nudge(make, shape, h=1e-5):
    G = np.zeros(shape)
    for i in np.ndindex(*shape):
        d = np.zeros(shape); d[i] = h
        G[i] = (make(d) - make(-d)) / (2*h)
    return G
check('loss', l, f(W1, w2))
check('output weights match a nudge', g2, nudge(lambda d: f(W1, w2 + d), w2.shape), 1e-4)
check('hidden weights match a nudge', G1, nudge(lambda d: f(W1 + d, w2), W1.shape), 1e-4)
`,
    solution: py`
import numpy as np

def forward_backward(W1, w2, x, target):
    # forward
    hidden = np.tanh(W1 @ x)
    output = w2 @ hidden
    loss = (output - target) ** 2
    # backward: start from the loss and work towards the input
    d_output = 2 * (output - target)
    grad_w2 = d_output * hidden
    d_hidden = d_output * w2
    d_before = d_hidden * (1 - hidden ** 2)
    grad_W1 = np.outer(d_before, x)
    return loss, grad_W1, grad_w2

W1 = np.array([[.5, -.3], [.8, .2]]); w2 = np.array([1., -1.])
print(forward_backward(W1, w2, np.array([1., 2.]), 0.5))
`,
    note: 'Each backward line reuses the one above it. That reuse is the whole trick: the cost is about the same as a couple of forward passes.',
  },
  attention: {
    title: 'Attention in five lines',
    ask: 'Given queries, keys and values (one row per word), return the output and the weights. When causal is True, no word may look at a later one.',
    starter: py`
import numpy as np

def attention(Q, K, V, causal=False):
    # scores: every query against every key, divided by the square root of the key width
    # causal: set the score of every later word to minus infinity
    # softmax each row, then mix the values
    weights = np.zeros((len(Q), len(K)))
    return weights @ V, weights

E = np.eye(3)
print(attention(E, E, E, causal=True)[1].round(2))
`,
    tests: py`
E = np.eye(3)
out, w = attention(E, E, E)
check('each row of weights adds to 1', w.sum(axis=1), [1, 1, 1])
s = np.exp(1/np.sqrt(3))
check('weights are scaled by the key width', w[0], [s/(s+2), 1/(s+2), 1/(s+2)], 1e-6)
out, w = attention(E, E, E, causal=True)
check('the first word sees only itself', w[0], [1, 0, 0])
check('no weight on later words', np.triu(w, 1).sum(), 0)
rng = np.random.default_rng(0); Q, K, V = rng.normal(size=(4, 8)), rng.normal(size=(6, 8)), rng.normal(size=(6, 5))
out, w = attention(Q, K, V)
check('different numbers of queries and keys', out.shape, (4, 5))
check('output is the weighted mix of values', out, w @ V)
`,
    solution: py`
import numpy as np

def attention(Q, K, V, causal=False):
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        later = np.triu(np.ones(scores.shape, bool), 1)
        scores = np.where(later, -np.inf, scores)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = e / e.sum(axis=1, keepdims=True)
    return weights @ V, weights

E = np.eye(3)
print(attention(E, E, E, causal=True)[1].round(2))
`,
    note: 'This is the central operation of a transformer. Real models run many of these side by side, with learned matrices producing Q, K and V.',
  },
  kmeans: {
    title: 'One round of k-means',
    ask: 'Assign each point to its nearest centre, then move each centre to the mean of its points. A centre with no points stays where it is.',
    starter: py`
import numpy as np

def one_round(points, centres):
    labels = np.zeros(len(points), dtype=int)
    new = centres.copy()
    # nearest centre for every point, then the mean of each group
    return labels, new

P = np.array([[0., 0.], [0., 2.], [10., 0.], [10., 2.]])
print(one_round(P, np.array([[1., 1.], [9., 1.]])))
`,
    tests: py`
P = np.array([[0., 0.], [0., 2.], [10., 0.], [10., 2.]])
l, c = one_round(P, np.array([[1., 1.], [9., 1.]]))
check('labels', l, [0, 0, 1, 1])
check('centres move to the means', c, [[0, 1], [10, 1]])
l, c = one_round(P, np.array([[5., 1.], [99., 99.]]))
check('an empty centre stays put', c, [[5, 1], [99, 99]])
`,
    solution: py`
import numpy as np

def one_round(points, centres):
    distance = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = distance.argmin(axis=1)
    new = centres.copy()
    for k in range(len(centres)):
        if (labels == k).any():
            new[k] = points[labels == k].mean(axis=0)
    return labels, new

P = np.array([[0., 0.], [0., 2.], [10., 0.], [10., 2.]])
print(one_round(P, np.array([[1., 1.], [9., 1.]])))
`,
    note: 'Neither half of a round can raise the total squared distance, so the algorithm always settles, though not always on the best grouping.',
  },
  pca: {
    title: 'Find the direction data spreads most',
    ask: 'Centre the data, build its covariance matrix, and return the direction with the largest variance plus the share of variance it explains.',
    starter: py`
import numpy as np

def first_component(X):
    # centre, covariance, eigenvectors (np.linalg.eigh sorts from small to large)
    direction = np.array([1., 0.])
    share = 0.0
    return direction, share

X = np.array([[1., 1.1], [2., 1.9], [3., 3.2], [4., 3.8]])
print(first_component(X))
`,
    tests: py`
t = np.linspace(-1, 1, 50)
d, s = first_component(np.c_[3*t + 7, 4*t - 2])
check('direction, up to its sign', np.abs(d), [0.6, 0.8], 1e-6)
check('a perfect line is fully explained', s, 1, 1e-9)
square = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
check('a square has no favourite direction', first_component(square)[1], 0.5)
check('the direction has length 1', np.linalg.norm(first_component(np.array([[1., 5.], [2., 1.], [4., 0.]]))[0]), 1)
`,
    solution: py`
import numpy as np

def first_component(X):
    centred = X - X.mean(axis=0)
    covariance = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(covariance)
    return vectors[:, -1], values[-1] / values.sum()

X = np.array([[1., 1.1], [2., 1.9], [3., 3.2], [4., 3.8]])
print(first_component(X))
`,
    note: 'The sign of a component is arbitrary: a direction and its opposite describe the same line. That is why the test ignores it.',
  },
  conv: {
    title: 'Slide a filter over an image',
    ask: 'Compute the output of a small filter at every position where it fits completely (stride 1, no padding).',
    starter: py`
import numpy as np

def convolve(image, kernel):
    H, W = image.shape
    h, w = kernel.shape
    out = np.zeros((1, 1))   # what should this shape be?
    # multiply the filter with each patch and add up
    return out

print(convolve(np.eye(4), np.ones((2, 2))))
`,
    tests: py`
check('output shape', convolve(np.zeros((5, 7)), np.ones((3, 2))).shape, (3, 6))
check('sums each patch', convolve(np.eye(3), np.ones((2, 2))), [[2, 1], [1, 2]])
edge = np.array([[-1., 1.]])
check('finds a vertical edge', convolve(np.array([[0., 0., 9., 9.]] * 2), edge), [[0, 9, 0]] * 2)
`,
    solution: py`
import numpy as np

def convolve(image, kernel):
    H, W = image.shape
    h, w = kernel.shape
    out = np.zeros((H - h + 1, W - w + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(image[i:i+h, j:j+w] * kernel)
    return out

print(convolve(np.eye(4), np.ones((2, 2))))
`,
    note: 'Deep learning libraries call this convolution, but strictly it is cross-correlation: the filter is not flipped. The filter is learned, so it makes no difference.',
  },
  lm: {
    title: 'Temperature and perplexity',
    ask: 'Turn scores into next-word probabilities at a given temperature, and measure how surprised a model was by a text.',
    starter: py`
import numpy as np

def next_word_probabilities(scores, temperature):
    # divide the scores by the temperature, then softmax
    return np.ones_like(scores) / len(scores)

def perplexity(probabilities_of_actual_words):
    # exp of the average negative natural log
    return 0.0

print(next_word_probabilities(np.array([2., 1., 0.]), 0.5))
`,
    tests: py`
z = np.array([2., 1., 0.])
check('temperature 1', next_word_probabilities(z, 1.0), [0.6652, 0.2447, 0.0900], 1e-3)
check('cold is confident', next_word_probabilities(z, 0.1)[0] > 0.99, True)
check('hot is nearly even', next_word_probabilities(z, 100.)[0], 0.3367, 1e-3)
check('always giving 1 in 8 is a perplexity of 8', perplexity(np.array([1/8] * 5)), 8)
check('certain and right is 1', perplexity(np.array([1., 1.])), 1)
`,
    solution: py`
import numpy as np

def next_word_probabilities(scores, temperature):
    z = scores / temperature
    e = np.exp(z - z.max())
    return e / e.sum()

def perplexity(probabilities_of_actual_words):
    return np.exp(-np.mean(np.log(probabilities_of_actual_words)))

print(next_word_probabilities(np.array([2., 1., 0.]), 0.5))
`,
    note: 'A perplexity of 8 means the model was as unsure, on average, as someone choosing between 8 equally likely words.',
  },
  qlearning: {
    title: 'One Q-learning update',
    ask: 'Move Q[state, action] part of the way towards the reward plus the discounted best value of the next state. If the episode ended, there is no next state.',
    starter: py`
import numpy as np

def update(Q, state, action, reward, next_state, done, rate=0.5, discount=0.9):
    Q = Q.copy()
    # target, then move Q[state, action] towards it
    return Q

print(update(np.zeros((2, 2)), 0, 1, 1.0, 1, False))
`,
    tests: py`
Q = np.array([[0., 0.], [2., 4.]])
check('uses the best next action', update(Q, 0, 1, 1.0, 1, False)[0, 1], 0.5*(1 + 0.9*4))
check('no future after the end', update(Q, 0, 1, 1.0, 1, True)[0, 1], 0.5)
check('touches only one entry', (update(Q, 0, 1, 1.0, 1, False) != Q).sum(), 1)
`,
    solution: py`
import numpy as np

def update(Q, state, action, reward, next_state, done, rate=0.5, discount=0.9):
    Q = Q.copy()
    target = reward + (0 if done else discount * Q[next_state].max())
    Q[state, action] += rate * (target - Q[state, action])
    return Q

print(update(np.zeros((2, 2)), 0, 1, 1.0, 1, False))
`,
    note: 'The max is what makes this off-policy: it learns about the best action even while the agent is exploring with worse ones.',
  },
  diffusion: {
    title: 'Jump straight to any noise level',
    ask: 'Given the noise added per step (betas), return how much signal is left after each step, and use it to noise a data point to step t in one go.',
    starter: py`
import numpy as np

def signal_left(betas):
    # running product of (1 - beta)
    return np.ones_like(betas)

def noisy(x0, t, betas, noise):
    # sqrt(signal) * x0 + sqrt(1 - signal) * noise, with t counted from 0
    return x0

print(signal_left(np.array([0.1, 0.2, 0.3])))
`,
    tests: py`
b = np.array([0.1, 0.2, 0.3])
check('signal left', signal_left(b), [0.9, 0.72, 0.504])
check('one jump', noisy(np.array([1., -1.]), 1, b, np.array([0.5, 0.5])), [np.sqrt(.72) + .5*np.sqrt(.28), -np.sqrt(.72) + .5*np.sqrt(.28)])
rng = np.random.default_rng(0); x = rng.normal(size=100000); e = rng.normal(size=100000)
check('variance stays at 1', noisy(x, 2, b, e).var(), 1, 0.02)
`,
    solution: py`
import numpy as np

def signal_left(betas):
    return np.cumprod(1 - betas)

def noisy(x0, t, betas, noise):
    s = signal_left(betas)[t]
    return np.sqrt(s) * x0 + np.sqrt(1 - s) * noise

print(signal_left(np.array([0.1, 0.2, 0.3])))
`,
    note: 'Because of this shortcut, training never has to walk through the steps one by one. It can pick any noise level at random.',
  },
}

/** Put in front of every test script. Collects results instead of stopping at the first failure. */
export const HARNESS = py`
import json, numpy as np
_results = []
def check(name, got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        ok = g.shape == w.shape and bool(np.allclose(g, w, atol=tol, rtol=tol))
        shown = np.array2string(g, precision=4, threshold=12, max_line_width=60)
        need = np.array2string(w, precision=4, threshold=12, max_line_width=60)
    except Exception as e:
        ok, shown, need = False, 'something that is not a number', str(want)
    _results.append([name, ok, shown, need])
`
