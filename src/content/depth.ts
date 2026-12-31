// The second question is self-contained so it also works in mixed review.
export type Problem = [string, number, string]
export type Investigation = [string, Problem, Problem]
export function investigate(id: string, seed: number): Investigation {
  const a = 2 + (seed % 8),
    b = 2 + (Math.floor(seed / 8) % 7),
    c = a + b,
    d = a * b
  const cases: Record<string, Investigation> = {
    notation: [
      'Why can a sum be split?',
      [`Add the first ${a} odd numbers. What square do they form?`, a * a, `The kth odd number is k² − (k−1)². Adjacent squares cancel, leaving ${a}².`],
      [
        `Sum the odd numbers at positions ${a + 1} through ${c}, inclusive.`,
        c * c - a * a,
        `Remove the first ${a} terms from the first ${c}. The remainder is ${c}² − ${a}².`,
      ],
    ],
    functions: [
      'Undo a preprocessing pipeline',
      [`A feature becomes z = (x − ${a}) / ${b}. Recover x if z = 3.`, a + 3 * b, `Multiply both sides by ${b}, then restore the offset ${a}.`],
      [
        `A model outputs 2z + 1 where z = (x − ${a}) / ${b}. Which x gives output 9?`,
        a + 4 * b,
        'Undo the outer operation first. Subtract one and halve to get z = 4, then undo standardization.',
      ],
    ],
    graphs: [
      'How does rescaling change slope?',
      [
        `A line rises ${d} over ${b} units. Stretch the horizontal axis by 2. New slope?`,
        a / 2,
        'The rise stays fixed while the run doubles. Divide the original slope by two.',
      ],
      [
        `A predictor y = ${a}x + ${b} now receives z = x/10. Which coefficient on z preserves predictions?`,
        10 * a,
        'Substitute x = 10z into the original formula. Compressing the input requires a larger slope.',
      ],
    ],
    explog: [
      'Recover probabilities from log scores',
      [
        `Two log₂ scores differ by ${a}. What is the larger weight divided by the smaller?`,
        2 ** a,
        'Subtracting logs divides weights. Raise two to the score gap.',
      ],
      [
        `Two outcomes have log₂ weights ${c} and ${b}. Probability of the first after normalization?`,
        2 ** a / (1 + 2 ** a),
        `Divide numerator and denominator by 2^${b}. The odds are ${2 ** a} to one.`,
      ],
    ],
    vectors: [
      'Separate signal from perpendicular error',
      [
        `Project (${a},${b}) onto (1,1). What scalar multiplies (1,1)?`,
        c / 2,
        'The residual (a−t,b−t) must have zero dot product with (1,1). Solve a+b−2t = 0.',
      ],
      [
        `Squared distance from (${a},${c}) to the line y = x?`,
        (b * b) / 2,
        `Subtract the average coordinate. The two residuals are ±${b}/2. Square both and add.`,
      ],
    ],
    matrices: [
      'Why does order matter?',
      [
        `Start at (${a},1). Shear x by adding y, then multiply x by ${b}. Final x?`,
        (a + 1) * b,
        'The shear changes the first coordinate before scaling. Multiply the entire sum.',
      ],
      [
        `At (${a},1), compare adding y to x then scaling x by ${b} with scaling first then adding y. First result minus second?`,
        b - 1,
        'Expand b(x+y) − (bx+y). The original x cancels, leaving (b−1)y.',
      ],
    ],
    span: [
      'When do coefficients stop being unique?',
      [
        `Columns are (1,0) and (${a},0). Fix the second coefficient at ${b}. Which first coefficient produces zero?`,
        -d,
        'The horizontal contributions must cancel. The vertical component is always zero.',
      ],
      [
        `The model predicts w₁ + ${a}w₂. If w₂ falls by ${b}, how much must w₁ increase to preserve every prediction?`,
        d,
        'The change vector must lie in the null space. Set Δw₁ + aΔw₂ to zero.',
      ],
    ],
    systems: [
      'Eliminate one unknown at a time',
      [`Given x+y=${c} and 2x+y=${c + a}, find x.`, a, 'Subtract the first equation from the second. The y terms cancel.'],
      [`Solve x+y=${c} and 3x+y=${c + 2 * a} for y.`, b, 'Subtract to obtain 2x. Divide by two and subtract x from the first total.'],
    ],
    eigen: [
      'Repeated transformations',
      [`A matrix sends v to ${a}v. What multiple of v is A²v?`, a * a, 'Linearity lets the first scale factor pass through A. Apply the same scale again.'],
      [
        `A symmetric matrix has eigenvalue −${a} along a unit vector v. Compute vᵀA³v.`,
        -(a ** 3),
        'Three applications multiply by the signed eigenvalue cubed. The remaining inner product is one.',
      ],
    ],
    svd: [
      'How much energy does compression discard?',
      [`Singular values are ${c} and ${a}. Squared Frobenius norm?`, c * c + a * a, 'Rotations preserve total squared length. Sum the squared stretches.'],
      [
        `With singular values ${c}, ${a}, 1, what squared reconstruction error remains after the best rank-one approximation?`,
        a * a + 1,
        'Keep the largest stretch. Orthogonal discarded components contribute their squared lengths.',
      ],
    ],
    derivatives: [
      'Read the gradient as a prediction',
      [`For f(x,y)=x²+${b}xy at (1,${a}), find ∂f/∂x.`, 2 + d, 'Hold y fixed. Differentiate x² to 2x and xy to y.'],
      [
        `Gradient (${a},${b}). Predict the first-order change for displacement (0.1,−0.2).`,
        0.1 * a - 0.2 * b,
        'Add each partial derivative times its displacement. The result estimates a change, not the new value.',
      ],
    ],
    chain: [
      'Trace both paths to a shared input',
      [`u = ${a}x, v = x². At x = ${b}, find d(u+v)/dx.`, a + 2 * b, 'Differentiate the two branches and add their contributions.'],
      [
        `For y = (${a}x + x²)² at x = ${b}, compute dy/dx.`,
        2 * (d + b * b) * (a + 2 * b),
        'Multiply twice the inner value by its derivative. The inner derivative includes both paths.',
      ],
    ],
    jacobian: [
      'Push a small change through two outputs',
      [
        `J = [[1,${a}],[0,2]]. For displacement (1,${b}), first component of JΔ?`,
        1 + d,
        'Each row is one output gradient. Dot row one with the displacement.',
      ],
      [
        `J = [[1,${a}],[0,2]]. Output loss gradient (2,${b}). Loss gradient at input two?`,
        2 * a + 2 * b,
        'Use column two because input two affects both outputs. Multiply each sensitivity by its upstream gradient and add.',
      ],
    ],
    taylor: [
      'When does a downhill step overshoot?',
      [`Slope −${a}, curvature ${b}. For a step of 2, what is the quadratic correction alone?`, 2 * b, 'Half the curvature times the squared step is b·4/2.'],
      [
        `Local model L(s)=10−${a}s+${b}s²/2. Which step minimizes it?`,
        a / b,
        'Differentiate with respect to s. Set −a+bs to zero. Positive curvature ensures a minimum.',
      ],
    ],
    integrals: [
      'Normalize a rising density',
      [`Area under y = 2x from 0 to ${a}?`, a * a, 'A triangle with base a and height 2a has area a².'],
      [
        `A density proportional to x lives on [0,${c}]. Probability below ${a}?`,
        (a * a) / (c * c),
        'Divide the small triangle area by the full area. Both factors of one half cancel.',
      ],
    ],
    autodiff: [
      'Backpropagate through a reused value',
      [
        `u feeds L = u² + ${a}u. At u = ${b}, find dL/du.`,
        2 * b + a,
        'A square uses u twice, each use contributing u. The linear branch contributes its coefficient.',
      ],
      [`u = ${a}x and L = u² + ${b}u. At x = 1, find dL/dx.`, a * (2 * a + b), 'Accumulate 2u+b first, then multiply once by du/dx.'],
    ],

    bayes: [
      'Update twice',
      [
        `Prior odds 1:${a}. Evidence favors the hypothesis by a factor of ${b}. New odds as a decimal?`,
        b / a,
        'Bayes divides two posterior probabilities. Their common denominator cancels, leaving prior odds times likelihood ratio.',
      ],
      [
        `Prior odds 1:${a}. Two conditionally independent likelihood ratios are ${b} and 2. Posterior probability?`,
        (2 * b) / (a + 2 * b),
        'Multiply odds by both factors. Odds 2b:a correspond to 2b favorable parts out of 2b+a.',
      ],
    ],
    randvars: [
      'Count successes',
      [
        `Expected successes in ${b * 10} trials with probability ${a / 10} each?`,
        d,
        'Write the count as a sum of zero-one variables. Each contributes its success probability.',
      ],
      [
        `Variance of the count in ${b * 10} independent trials with success probability ${a / 10}?`,
        (d * (10 - a)) / 10,
        'An indicator equals its square, so variance is p−p². Independence lets us add variances.',
      ],
    ],
    joint: [
      'Recover a conditional probability',
      [`Among 100 cases, ${a} show A and B, ${b} show only B. How many show B?`, c, 'Partition B into two disjoint events according to A.'],
      [
        `P(A and B)=${a / 100} and P(B without A)=${b / 100}. Find P(A given B).`,
        a / c,
        'Restrict the denominator to B. The common factor of one hundred cancels.',
      ],
    ],
    expectation: [
      'Understand covariance by centering',
      [`X takes ±${a} equally often. Find E[X²].`, a * a, 'Squaring removes the sign, so both outcomes contribute the same value.'],
      [
        `X takes ±${a} equally often and Y = ${b}X + 1. Find Cov(X,Y).`,
        b * a * a,
        'Subtracting the mean removes the offset. The centered product becomes bX².',
      ],
    ],
    clt: [
      'Budget for precision',
      [
        `If sample size grows by a factor of ${a * a}, by what factor does standard error shrink for independent draws?`,
        a,
        'Variance of the mean scales as 1/n. Take the square root to get standard error.',
      ],
      [`Population SD ${d}. Minimum independent sample size for standard error at most ${b}?`, a * a, 'Solve SD/√n ≤ target by dividing and squaring.'],
    ],
    mle: [
      'From likelihood to a prior',
      [`For ${a} heads and ${b} tails, what exponent does p have in pᵃ(1−p)ᵇ?`, a, 'Each head contributes one factor p.'],
      [
        `Observe ${a} heads and ${b} tails. A prior density is proportional to p(1−p). Find the posterior mode.`,
        (a + 1) / (c + 2),
        'Multiplication adds one to each exponent. Set the log derivative (a+1)/p − (b+1)/(1−p) to zero.',
      ],
    ],
    markov: [
      'Balance flows between states',
      [
        `In state A, chance of moving to B is ${a / 10}. Of 100 in A, expected departures?`,
        10 * a,
        'Multiply the number present by the transition probability.',
      ],
      [
        `A→B probability ${a / 10}, B→A probability ${b / 10}. Long-run fraction in A?`,
        b / c,
        'At equilibrium departures equal arrivals. Solve qa=(1−q)b for q.',
      ],
    ],
    causation: [
      'Separate levels from changes',
      [`A group rises from ${a} to ${c}. What is its change?`, b, 'Subtract the starting level.'],
      [
        `Treated outcomes rise by ${c} and controls rise by ${a}. Assuming parallel untreated trends and no spillovers, estimate the treatment effect.`,
        b,
        'Use the control change as the missing untreated trend. Subtract that trend from the observed change.',
      ],
    ],
    'gradient-descent': [
      'Find the stability boundary',
      [`For loss ${a}w²/2, what multiplier takes w to its next value at rate 0.1?`, 1 - a / 10, 'Differentiate to get aw. Factor w out of w−0.1aw.'],
      [
        `Loss ${a}w²/2. At which positive rate do nonzero weights alternate signs forever with unchanged magnitude?`,
        2 / a,
        'The step multiplier must equal −1. Solve 1−ηa=−1. Larger rates amplify errors.',
      ],
    ],
    sgd: [
      'Weight unequal batches',
      [`Batch of ${a} examples has mean gradient ${b}. Sum of gradients?`, d, 'Undo averaging by multiplying by the batch size.'],
      [
        `At fixed weights, batches of sizes ${a} and ${b} have mean gradients 1 and 3. Full mean?`,
        (a + 3 * b) / c,
        'Recover each sum and divide their total by the total example count.',
      ],
    ],
    convexity: [
      'Read curvature from a quadratic',
      [`Second derivative of ${a}x² + ${b}x?`, 2 * a, 'The linear term vanishes after differentiating twice.'],
      [`Minimum Hessian eigenvalue for ${a}x² − ${b}y²?`, -2 * b, 'There are no mixed terms. Diagonal curvatures have opposite signs, exposing a saddle.'],
    ],
    scaling: [
      'Move back to original units',
      [`Standardized model slope ${a}, input SD ${b}. Slope per raw unit?`, a / b, 'One raw unit is 1/SD standardized units.'],
      [`Predict ${a}z+1, where z=(x−${b})/2. Raw intercept?`, 1 - d / 2, 'The intercept is the output at x=0. Center before multiplying.'],
    ],
    lagrange: [
      'Price a constraint',
      [
        `Minimize x² + y² subject to x+y=${a}. Minimum objective?`,
        (a * a) / 2,
        'Equal slopes imply equal coordinates. Substitute x=y=a/2 into the sum of squares.',
      ],
      [
        `Minimum cost at budget t is t²/2. Exact cost increase from t=${a} to t=${a + 1}?`,
        a + 0.5,
        'Expand (t+1)²/2 − t²/2. The marginal price t misses the half-unit curvature term.',
      ],
    ],
    regularization: [
      'Trace shrinkage to the penalty',
      [`Derivative of ${a}w² at w=${b}?`, 2 * d, 'The square gives 2w and its multiplier stays.'],
      [`Minimize (w−${c})² + ${a}w². Optimal w?`, c / (1 + a), 'Set 2(w−c)+2aw=0. The penalty enlarges the denominator.'],
    ],
    entropy: [
      'Price a wrong prediction',
      [`Surprise in bits of an outcome assigned probability 1/${2 ** a}?`, a, 'Negative log₂ reverses the power of two.'],
      [
        `Two correct labels received probabilities 1/${2 ** a} and 1/${2 ** b}. Mean cross-entropy in bits?`,
        c / 2,
        'Take negative log₂ for each observed label before averaging.',
      ],
    ],
    'mutual-info': [
      'Count information once',
      [`H(X)=${c} and H(Y|X)=${b} bits. Joint entropy?`, c + b, 'Describe X first, then the unresolved part of Y.'],
      [
        `H(X)=${c}, H(Y)=${c}, joint entropy ${c + b} bits. Mutual information?`,
        a,
        'Adding marginal entropies counts shared bits twice. Subtract the joint description length.',
      ],
    ],
    'linear-regression': [
      'Derive the best slope',
      [
        `For prediction wx at x=${a}, target ${b}, derivative of squared loss at w=0?`,
        -2 * d,
        'Multiply twice the residual by the input. At zero the residual is minus the target.',
      ],
      [`Fit y=wx to (1,${a}) and (2,${b}). Least squares w?`, (a + 2 * b) / 5, 'Set (w−a)+2(2w−b)=0. The coefficient of w is 1²+2².'],
    ],
    'normal-eq': [
      'Check orthogonality',
      [`Design column [1,${a}]. Compute XᵀX.`, 1 + a * a, 'Dot the column with itself.'],
      [
        `A least squares fit has design column [1,${a}] and residual [r,${b}]. Find r.`,
        -d,
        'At a minimum Xᵀr=0. Otherwise moving along the column could reduce the residual.',
      ],
    ],
    'logistic-regression': [
      'Differentiate log loss',
      [`For a positive label and probability ${a / 10}, find d(−ln p)/dp.`, -10 / a, 'The natural log derivative is the reciprocal. Keep the minus sign.'],
      [
        `One positive example has feature ${b} and sigmoid probability ${a / 10}. Gradient of negative log likelihood at its weight?`,
        b * (a / 10 - 1),
        'Multiply −1/p by p(1−p), then by the feature. The p cancels to leave (p−1)x.',
      ],
    ],
    knn: [
      'Distance changes a vote',
      [`For distance ${a}, what is its inverse-distance weight?`, 1 / a, 'A reciprocal gives greater influence to a nearer point.'],
      [
        `A yes neighbour is ${a} away and a no neighbour ${b} away. Normalized inverse-distance yes vote?`,
        b / c,
        'Divide 1/a by (1/a + 1/b). Multiply top and bottom by ab.',
      ],
    ],
    kmeans: [
      'Quantify a centroid move',
      [`Two observations 0 and ${a} use center 0. Sum of squared distances?`, a * a, 'Only the second point contributes.'],
      [
        `Points 0 and ${a}. How much does squared error fall when moving the center from zero to their mean?`,
        (a * a) / 2,
        'Each new distance is a/2. Subtract twice its square from a².',
      ],
    ],
    pca: [
      'Turn variance into error',
      [
        `Centered data have total variance ${c}. A unit axis captures ${a}. Mean squared projection error?`,
        b,
        'Projection and residual are perpendicular, so their squared lengths add.',
      ],
      [
        `Population covariance eigenvalues are ${c}, ${a}, 1. What fraction of variance is lost keeping two principal directions?`,
        1 / (c + a + 1),
        'Discard the smallest eigenvalue and divide by the sum of all eigenvalues.',
      ],
    ],
    'naive-bayes': [
      'Smooth an unseen event',
      [
        `A categorical feature has ${a} values. Add-one smoothing adds how many total counts per class?`,
        a,
        'Give one imaginary observation to each possible value.',
      ],
      [
        `A word never occurs among ${d} class tokens. Vocabulary size ${a}. Add-one probability?`,
        1 / (d + a),
        'Increase its count to one and the total by the full vocabulary size.',
      ],
    ],
    ensembles: [
      'Find the variance floor',
      [`Two estimates each have variance ${a} and correlation 0.5. Covariance?`, a / 2, 'Multiply correlation by both standard deviations.'],
      [
        `Average ${b} predictors each with variance ${a} and pairwise correlation 0.5. Variance of average?`,
        (a * (b + 1)) / (2 * b),
        'Add b variances and b(b−1) ordered covariances, then divide by b².',
      ],
    ],
    boosting: [
      'Follow the residual',
      [
        `Target ${c}, initial prediction ${a}. Negative prediction gradient for half squared error?`,
        b,
        'Differentiate the loss and reverse the sign to obtain target minus prediction.',
      ],
      [
        `Initial residual ${c}. Two successive trees perfectly fit current residuals with learning rate 0.5. Remaining residual?`,
        c / 4,
        'Each update removes half of what remains. Multiply by one half twice.',
      ],
    ],
    cv: [
      'Prevent validation leakage',
      [`With ${a} folds, how many times does each row appear in training over one full sweep?`, a - 1, 'Each row is held out once.'],
      [
        `Nested validation uses ${a} outer folds, ${b} inner folds and 3 candidates. Count training fits including one refit per outer fold.`,
        a * (3 * b + 1),
        'Each outer split runs three inner sweeps then refits the chosen candidate once.',
      ],
    ],
    gp: [
      'Condition a Gaussian prediction',
      [
        `A single training observation has latent variance ${a} and independent noise variance ${b}. Observed variance?`,
        c,
        'Independent errors add variance.',
      ],
      [
        `Zero-mean GP with one observation ${a}, observed variance ${c}, test-to-observation covariance 1. Posterior mean?`,
        a / c,
        'Project the test value onto the observation. Its coefficient is covariance divided by observed variance.',
      ],
    ],
    gmm: [
      'Use soft counts',
      [`Responsibilities 0.2 and 0.8 on values 0 and ${a}. Weighted sum?`, 0.8 * a, 'Multiply each value by its membership probability.'],
      [
        `Responsibilities 0.2 and 0.4 on values ${a} and ${c}. Updated component mean?`,
        (a + 2 * c) / 3,
        'Divide the weighted sum by total responsibility 0.6. Common factors reduce the weights to 1:2.',
      ],
    ],
    svm: [
      'Measure a margin violation',
      [`Label −1 and score ${a}. Signed functional margin?`, -a, 'Multiply the score by the label. Negative values indicate a wrong sign.'],
      [
        `Label −1, score ${a}, hinge penalty weight ${b}. Weighted hinge loss?`,
        b * (1 + a),
        'Use max(0,1−label×score), then multiply by the penalty weight.',
      ],
    ],
    trees: [
      'Score a split',
      [`A child has ${a} positive and ${b} negative examples. Gini impurity?`, 2*a*b/(c*c), 'Two independent draws can disagree in two orders. Multiply twice the two class proportions.'],
      [
        `A pure child covers ${a * 10}% and the other has impurity 0.5. Weighted child impurity?`,
        0.5 * (1 - a / 10),
        'Add the weighted child impurities. Only the mixed child contributes.',
      ],
    ],
    'bias-variance': [
      'Diagnose systematic error',
      [`Predictions ${a} and ${c} are equally likely. Target ${a}. Bias?`, b / 2, 'Average predictions before subtracting the target.'],
      [
        `Two equally likely predictions are ${a} and ${c}. What variance remains after removing their mean?`,
        (b * b) / 4,
        'The two deviations have opposite signs and magnitude half their gap.',
      ],
    ],
    l1l2: [
      'When does a weight vanish?',
      [`For w positive, derivative of ${a}|w|?`, a, 'On the positive side absolute value is the identity.'],
      [
        `Minimize (w−${a})²/2 + ${b}|w|. Optimal w?`,
        Math.max(0, a - b),
        'On the positive side solve w−a+b=0. If this crosses zero, the kink at zero is optimal.',
      ],
    ],
    metrics: [
      'Account for the cost of errors',
      [`False alarms cost ${a} each. Cost of ${b} false alarms?`, d, 'Multiply count by cost per mistake.'],
      [
        `False alarm cost ${a}, miss cost ${b}. With calibrated probabilities, at what probability do both decisions have equal expected cost?`,
        a / c,
        'Predicting positive costs a(1−p) in expectation. Predicting negative costs bp. Equate and solve.',
      ],
    ],

    backprop: [
      'Trace one weight through a network',
      [
        `Hidden activation h=${a}, output y=vh and loss (y−t)²/2. Residual ${b}. Gradient at v?`,
        d,
        'The loss sends the residual to y. Multiplication sends that gradient times h to v.',
      ],
      [
        `h=ReLU(wx), y=${a}h. At x=${b}, w=1 and dL/dy=−2, find dL/dw.`,
        -2 * d,
        'The positive preactivation keeps the gate open. Multiply −2 by the output weight, gate derivative one and input.',
      ],
    ],
    activations: [
      'Trace saturation',
      [`Sigmoid output ${a / 10}. Derivative with respect to its input?`, (a * (10 - a)) / 100, 'Differentiate 1/(1+exp(−x)) and regroup into p(1−p).'],
      [
        `Two sigmoid gates each output 0.5. Intermediate weight ${a}. Derivative from first preactivation to second output?`,
        a / 16,
        'Both local slopes are one quarter. Multiply them and the intervening weight.',
      ],
    ],
    shapes: [
      'Count a two-layer network',
      [`A batch of ${a} vectors enters a layer of width ${b}. Output scalars?`, d, 'One row per example, one column per output unit.'],
      [
        `Dense network ${a} → ${b} → 1, with biases. Total parameters?`,
        d + 2 * b + 1,
        'First layer has ab weights and b biases. Second has b weights and one bias. Batch size changes neither.',
      ],
    ],
    init: [
      'Preserve second moments',
      [`Sum ${a} independent zero-mean terms of variance ${b}. Variance?`, d, 'Cross terms average to zero, leaving a sum of variances.'],
      [
        `Fan-in ${a}, independent inputs with second moment ${b}, independent zero-mean weights of variance 2/${a}. Expected squared output after ReLU for symmetric preactivations?`,
        b,
        'Before the gate the second moment is fan-in times weight variance times input second moment. Symmetry leaves half after ReLU.',
      ],
    ],
    'norm-dropout': [
      'Measure dropout noise',
      [`Inverted dropout keeps probability 0.5. Input ${a}. Expected output?`, a, 'Half the time the value doubles and half the time it vanishes.'],
      [
        `Inverted dropout keeps probability 0.5 on fixed input ${a}. Output variance?`,
        a * a,
        'Both possible outputs are exactly a away from their mean. Square that distance.',
      ],
    ],
    conv: [
      'Account for dilation',
      [`Kernel width ${a}, dilation 2. Effective width?`, 2 * a - 1, 'There are a−1 gaps of length two and one initial tap.'],
      [
        `Input length ${2 * c}, no padding, stride 2, kernel width ${a}, dilation 2. Output length?`,
        b + 1,
        'Subtract effective width 2a−1, divide by stride, round down and count the first position.',
      ],
    ],
    embeddings: [
      'Accumulate repeated lookups',
      [
        `A token occurs ${a} times. Each use contributes gradient ${b} to the same coordinate. Total?`,
        d,
        'All occurrences read one shared row so their derivatives add.',
      ],
      [
        `Embedding value 1, learning rate 0.1. A token occurs ${a} times with gradient ${b} per use in a summed loss. Updated coordinate?`,
        1 - d / 10,
        'Subtract the step size times the accumulated gradient. A mean loss would require another division.',
      ],
    ],
    attention: [
      'From scores to a weighted read',
      [
        `Two attention logits differ by ln(${a}). Ratio of larger to smaller attention weight?`,
        a,
        'The common softmax denominator cancels. Exponentiate the logit difference.',
      ],
      [
        `Scores [ln(${a}),0], values [${b},1]. Scalar attention output?`,
        (d + 1) / (a + 1),
        'Exponentiate to get weights a and 1. Normalize their weighted sum by a+1.',
      ],
    ],
    transformer: [
      'Budget attention and feed-forward weights',
      [
        `Width ${a}. Count weights in four square attention projections, ignoring biases.`,
        4 * a * a,
        'Query, key, value and output each use a square matrix.',
      ],
      [
        `Transformer width ${a}, MLP width ${d}. Four square attention maps and two MLP maps. Count weights excluding biases and normalization.`,
        4 * a * a + 2 * d * a,
        'Add four width-squared terms and two rectangular width times hidden-width terms.',
      ],
    ],
    cnn: [
      'Follow the receptive field through stride',
      [`Two layers with strides ${a} and ${b}. How many input positions separate adjacent final centers?`, d, 'Each stride multiplies the jump between neighboring centers.'],
      [
        `First kernel width ${a} with stride 2, then kernel width ${b}, no dilation. Receptive field width?`,
        a + 2 * (b - 1),
        'Start with the first width. Each additional second-layer tap adds one jump of two.',
      ],
    ],
    resnet: [
      'Trace a skip gradient',
      [`y=x+F(x), F′(x)=${a}. Local derivative?`, 1 + a, 'Differentiate both paths. The identity contributes one.'],
      [
        `Two scalar residual blocks have branch derivatives ${a} and −${b}. Overall derivative?`,
        (1 + a) * (1 - b),
        'Add one within each block, then multiply the two block derivatives. A skip does not guarantee a positive gradient.',
      ],
    ],
    rnn: [
      'Unroll time',
      [
        `A hidden derivative is 0.5 at each step. After ${a} steps what fraction remains?`,
        0.5 ** a,
        'The chain rule multiplies a copy of the derivative at each step.',
      ],
      [`h₀=0 and hₜ=2hₜ₋₁+${b}. Find h after ${a} steps.`, b * (2 ** a - 1), 'Unroll to b(1+2+…+2^(a−1)). Doubling and subtracting the sum leaves 2^a−1.'],
    ],
    lstm: [
      'Separate retention from writing',
      [
        `Old cell ${a}, forget gate 0.5, input gate 0.5, candidate 0.8. New cell?`,
        a / 2 + 0.4,
        'Multiply the old cell by the forget gate and add the gated candidate.',
      ],
      [
        `Old cell ${a}, forget gate 0.5 and constant write 0.4 each step. Cell after two steps?`,
        a / 4 + 0.6,
        'Apply the recurrence twice. The first write is halved and the second is added intact.',
      ],
    ],
    seq2seq: [
      'Count visible pairs',
      [
        `At decoder position ${a} counting from one, how many keys are visible with inclusive causal masking?`,
        a,
        'The current token and all earlier tokens are visible.',
      ],
      [
        `Decoder length ${a}, source length ${b}. Count allowed inclusive causal self-attention pairs plus all cross-attention pairs per head.`,
        (a * (a + 1)) / 2 + d,
        'Self-attention contributes a triangular sum. Cross-attention contributes a full rectangle.',
      ],
    ],
    autoencoder: [
      'Compute a reconstruction loss',
      [
        `Input (${a},${b}) reconstructs as (${a},0). Squared error sum?`,
        b * b,
        'The first coordinate is exact. Only the missing second coordinate contributes.',
      ],
      [
        `A decoder reconstructs (${a},${c}) as (z,z). Minimum mean squared error across coordinates?`,
        (b * b) / 4,
        'The best common value is the average. Each residual has magnitude half the gap.',
      ],
    ],
    gnn: [
      'Compare mean and sum aggregation',
      [`A node receives ${a} identical messages of value ${b}. Sum?`, d, 'Add one contribution per neighbor.'],
      [
        `A node with value 1 averages itself and ${a} neighbours of value ${b}. Updated value?`,
        (1 + d) / (a + 1),
        'The self-loop adds both one value and one term to the denominator.',
      ],
    ],
    moe: [
      'Normalize selected experts',
      [`Selected router masses are 0.1 and ${b / 10}. First normalized weight?`, 1 / (1 + b), 'Divide by the sum of the retained masses.'],
      [
        `Selected expert masses 0.2 and 0.3, outputs ${a} and ${c}. Renormalized mixture?`,
        0.4 * a + 0.6 * c,
        'Only retained experts share the total weight. Multiply outputs by 0.4 and 0.6 and add.',
      ],
    ],
    contrastive: [
      'Compare one match with many negatives',
      [`Positive logit ln(${a}), negative logit 0. Positive exponential weight?`, a, 'The exponential undoes the natural logarithm.'],
      [
        `Positive logit ln(${a}) against ${b} negatives each at zero. Natural-log contrastive loss?`,
        Math.log(c / a),
        'The denominator is a+b. Take minus the natural log of the positive probability a/(a+b).',
      ],
    ],
    vae: [
      'Differentiate a random sample',
      [`z=μ+σε with noise fixed at −${a}. Find dz/dσ.`, -a, 'Holding the draw fixed turns sampling into a linear function of scale.'],
      [
        `z=1+σε with ε=−${a}, σ=${b}. For L=z²/2, find dL/dσ.`,
        (1 - d) * -a,
        'Multiply dL/dz=z by the fixed noise draw. This estimates a pathwise derivative.',
      ],
    ],
    gan: [
      'Inspect discriminator odds',
      [`Optimal discriminator probability ${a / 10} under equal priors. Real-to-generated density ratio?`, a / (10 - a), 'Solve D=r/(r+g) for r/g.'],
      [
        `Generator uses −ln D with sigmoid discriminator output ${a / 10}. Derivative with respect to discriminator logit?`,
        a / 10 - 1,
        'Multiply −1/D by D(1−D). This is the signal before differentiating the discriminator input.',
      ],
    ],
    flows: [
      'Preserve probability mass',
      [`Scale two coordinates by ${a} and ${b}. Area multiplier?`, d, 'The determinant of a diagonal map is the product of its scales.'],
      [
        `Map a uniform unit square by scales −${a} and ${b}. New log density inside, in natural units?`,
        -Math.log(d),
        'Use the absolute determinant ab. Density divides by ab and its natural log subtracts ln(ab).',
      ],
    ],
    diffusion: [
      'Combine independent noise steps',
      [`Two steps each retain ${a/10} of signal amplitude. Final fraction?`, a*a/100, 'Compose the two linear scalings by multiplication.'],
      [
        `Start from fixed signal ${a}. Twice apply x′=0.8x+0.6ε with independent noise draws of variance ${b}. Final variance?`,
        0.5904*b,
        'First noise ends with coefficient 0.48, second with 0.6. Add their squared coefficients and multiply by the common noise variance.',
      ],
    ],
    lm: [
      'Normalize by sequence length',
      [`Two observed token probabilities are 1/${a} and 1/${b}. Sequence probability?`, 1 / d, 'Multiply conditional probabilities along the sequence.'],
      [
        `Two observed token probabilities are 1/${a} and 1/${b}. Perplexity?`,
        Math.sqrt(d),
        'Take the inverse geometric mean. Two tokens require the square root of the inverse joint probability.',
      ],
    ],
    mdp: [
      'Discount future rewards',
      [`Reward ${a} arrives two steps later. Discount 0.5. Present contribution?`, a / 4, 'Each delay multiplies value by the discount factor.'],
      [`Receive ${a} immediately and every step forever at discount 0.5. Value?`, 2 * a, 'The remaining stream repeats. Solve V=a+0.5V.'],
    ],
    'value-iter': [
      'Back up uncertain outcomes',
      [
        `Two equally probable successors have values ${a} and ${c}. Expected continuation before discount?`,
        (a + c) / 2,
        'Average over outcomes before comparing actions.',
      ],
      [
        `An action pays 1 then reaches values ${a} or ${c} equally often. Discount 0.5. Alternative terminates for ${b}. Best backed-up value?`,
        Math.max(b, 1 + (a + c) / 4),
        'Compare the certain reward with one plus half the average successor value.',
      ],
    ],
    qlearning: [
      'Separate target and update',
      [`Reward ${a}, discount 0.5, next Q values −1 and ${b}. Nonterminal target?`, a + b / 2, 'Take the larger next action value before discounting.'],
      [
        `Current Q=${a}, reward ${b}, terminal transition, rate 0.25. Updated Q?`,
        0.75 * a + 0.25 * b,
        'Terminal states have no future return. Move a quarter of the way toward the reward alone.',
      ],
    ],
    'policy-grad': [
      'Weight a log probability gradient',
      [
        `Action probability p=${a / 10} from a sigmoid logit. Derivative of ln p with respect to logit?`,
        1 - a / 10,
        'Divide p(1−p) by p using the log derivative.',
      ],
      [
        `Selected action probability ${a / 10} from a sigmoid. Advantage −${b}. Estimate the ascent gradient of expected return in its logit.`,
        -b * (1 - a / 10),
        'Multiply the advantage by 1−p. A negative advantage discourages the sampled action.',
      ],
    ],
    floats: [
      'Measure representable spacing',
      [
        `Binary values have ${a} explicit fraction bits. Gap just above 1?`,
        2 ** -a,
        'The last fractional bit contributes 2 raised to minus the fraction width.',
      ],
      [
        `With ${a} explicit binary fraction bits, what is the gap immediately above 2^${b} in the normal range?`,
        2 ** (b - a),
        'Scaling by a power of two scales the absolute gap by that same factor.',
      ],
    ],
    lse: [
      'Compute a stable log probability',
      [`There are ${b} equal logits of value ${a * 100}. Sum of exponentials after subtracting the maximum?`, b, 'All become zero before exponentiation. Each contributes one.'],
      [
        `Logits [${a * 100},${a * 100}−ln(${b})]. Find the larger log probability using natural logs.`,
        Math.log(b / (b + 1)),
        'Subtract the maximum to get weights 1 and 1/b. Normalize the first then take its log.',
      ],
    ],
    conditioning: [
      'Find a sensitive direction',
      [`A diagonal map scales y by 1/${a}. What factor does its inverse apply to y?`, a, 'Undo division by multiplying by a.'],
      [
        `Solve diag(1,1/${a})x=b. If b₂ increases by ${b / 100}, how much does x₂ increase?`,
        d / 100,
        'Apply the inverse map to the perturbation itself. This direction amplifies the change.',
      ],
    ],
    broadcasting: [
      'Track gradients through expansion',
      [
        `A scalar is broadcast to ${a} rows. Each sends gradient ${b}. Scalar gradient for the sum?`,
        d,
        'The scalar appears on every path. Reverse expansion by summing.',
      ],
      [
        `Bias shape (1,${b}) is added to (${a},${b}). Loss is mean of every output entry. Gradient per bias coordinate?`,
        1 / b,
        'Each bias appears in a rows with derivative 1/(ab) per entry. The row count cancels.',
      ],
    ],
    gradcheck: [
      'Identify truncation error',
      [`For f(x)=x² at x=${a}, forward step 0.1. Difference quotient?`, 2 * a + 0.1, 'Expand (x+h)²−x² and divide by h to obtain 2x+h.'],
      [
        `For f(x)=x³ at x=${a}, central step 0.1. Difference quotient in exact arithmetic?`,
        3 * a * a + 0.01,
        'Subtract the two cube expansions. Even powers of h cancel, leaving 3x²+h² after division.',
      ],
    ],
    testing: [
      'Connect false alarms and power',
      [
        `Each of ${a} independent true nulls has false alarm risk 0.1. Chance of zero alarms?`,
        0.9 ** a,
        'Multiply the independent chances of avoiding an alarm.',
      ],
      [
        `Among ${a} independent true nulls tested at 10%, chance of at least one false alarm?`,
        1 - 0.9 ** a,
        'Subtract the no-alarm probability from one. Adding 0.1 repeatedly double counts overlaps.',
      ],
    ],
    bootstrap: [
      'Count omitted rows',
      [`A dataset has ${a} rows. Chance a particular row is skipped on one uniform draw?`, 1 - 1 / a, 'All other rows are acceptable draws.'],
      [
        `Bootstrap ${a} rows with replacement from ${a} originals. Expected number of distinct rows?`,
        a * (1 - (1 - 1 / a) ** a),
        'A row is absent only if all draws miss it. Sum the inclusion probabilities across original rows.',
      ],
    ],
    data: [
      'Measure the effect of filling blanks',
      [`Observed values 0 and ${2 * a}. Mean fill for one missing entry?`, a, 'Use the midpoint of the two observations.'],
      [
        `Values 0 and ${2 * a}, plus one missing row filled with their mean. Population variance of the three filled values?`,
        (2 * a * a) / 3,
        'The filled value adds no squared deviation but increases the denominator to three.',
      ],
    ],
    shift: [
      'Reweight deployment error',
      [`A group rises from 10% to ${a * 10}% of traffic. Importance weight?`, a, 'Divide new share by original share.'],
      [
        `Group A has error 0.1 and B has error 0.3. B grows from 10% to ${a * 10}%. Increase in overall error as a fraction?`,
        0.02 * (a - 1),
        'Multiply the change in B share by the difference in error rates. Assume within-group performance is stable.',
      ],
    ],
    fairness: [
      'Separate selection rates from recall',
      [`Out of 100 cases, ${a * 10} are positive. Recall 0.8. Expected true positives?`, 8 * a, 'Multiply the number of actual positives by recall.'],
      [
        `Base rate ${a / 10}, recall 0.8 and false positive rate 0.1. Overall predicted positive fraction?`,
        0.1 + 0.07 * a,
        'Weight recall by prevalence and the false alarm rate by its complement.',
      ],
    ],
    explain: [
      'Decompose a local prediction',
      [`For y=${a}x+1, change x from 1 to ${b}. Prediction change?`, a * (b - 1), 'Subtract the reference prediction to remove the intercept.'],
      [
        `For f(x,y)=${a}x−${b}y+5, move from (1,1) to (3,2). Total change?`,
        2 * a - b,
        'Add each coefficient times its coordinate change. An interaction term would need separate treatment.',
      ],
    ],
    bits: ['Read a byte, then size a picture', [`A byte has only the ${2 ** (a % 7)} switch and the 128 switch on. What number is it?`, 128 + 2 ** (a % 7), 'Add the places that are on.'], [`A photo is ${a * 100} by ${b * 100} pixels with 3 bytes for each pixel. Size in kilobytes, with 1,000 bytes to a kilobyte?`, 30 * d, 'Multiply width, height and 3, then divide by 1,000.']],
    gates: ['Count what gates can do', [`A gate has ${a} inputs, each 0 or 1. How many rows does its table have?`, 2 ** a, 'Each input doubles the number of rows.'], [`An adder uses 2 gates for the first column and 5 for every other column. How many gates for ${c}-bit numbers?`, 2 + 5 * (c - 1), 'One column costs 2, and the rest cost 5 each.']],
    cpu: ['From loops to seconds', [`A loop has ${b} instructions and runs ${a * 10} times. How many instructions is that?`, 10 * d, 'Multiply the length of the loop by the number of rounds.'], [`A program runs ${d} billion instructions at 4 ticks each on a 2 GHz processor. Seconds?`, 2 * d, 'Multiply by 4 to get ticks, then divide by 2 billion each second.']],
    memory: ['The cost of a miss', [`${100 - a}% of reads take 5 ns and ${a}% take 100 ns. Average time in ns?`, (5 * (100 - a) + 100 * a) / 100, 'Weight each time by its share of the reads.'], [`Reading a table of ${a * 8} by ${a * 8} by column misses on every read. Row by row misses once for every 8. How many misses does going by row save?`, 56 * a * a, 'All reads minus an eighth of them.']],
    gpu: ['The part that will not split', [`A job takes ${c * 10} seconds alone, and ${a} of them must be in order. Fastest possible time with endless workers?`, a, 'The shared part shrinks to nothing and the ordered part stays.'], [`A job takes ${a + 10 * b} seconds alone. ${a} seconds must be in order and the rest is shared by 10 workers. Total seconds?`, a + b, 'Keep the ordered part and divide the rest by 10.']],
    vram: ['Fit first, then speed', [`Memory needed in GB for ${c * 2} billion parameters at 4 bits each?`, c, 'Half a byte for each parameter.'], [`${a * 10} billion parameters at 8 bits, on a chip that reads ${d * 100} GB per second. Most tokens per second for one chat?`, 10 * b, 'The size in GB equals the billions at 8 bits. Divide the memory speed by it.']],
    datacentre: ['Time and energy', [`A run needs ${d * 10} days on 1,000 chips. How many days on ${b * 1000} chips, if shared perfectly?`, 10 * a, 'Divide by how many times more chips there are.'], [`${a * 1000} chips at 700 watts each run for ${b} days. Energy in MWh?`, 16.8 * d, 'Megawatts are chips × 700 / 1,000,000. Multiply by 24 hours for each day.']],
    programs: ['Steps and piles', [`A sum has ${c} numbers joined by plus and times signs. How many instructions does the stack machine need?`, 2 * c - 1, 'One for each number, and one fewer operations than numbers.'], [`Result of: put ${c}, put ${a}, subtract, put ${b}, multiply?`, b * b, 'Take the top from the one below it, then multiply.']],
    os: ['Waiting for your turn', [`${a + 1} busy programs take turns of ${b} ms with free switching. How long does each wait between its turns, in ms?`, d, 'All the others go first.'], [`The same ${a + 1} programs and ${b} ms turns, but every switch costs 1 ms. How long is the wait now, in ms?`, a * b + a + 1, 'Add one switch for every program in the round.']],
    algorithms: ['Pairs and growth', [`How many pairs can you make from ${c} items?`, (c * (c - 1)) / 2, 'n × (n − 1) / 2, so that no pair is counted twice.'], [`Work grows with the square of the input. ${b} seconds for one size. How many seconds for ${a} times that size?`, b * a * a, 'Multiply the time by the square of the growth.']],
    internet: ['Distance and size', [`Seconds to push ${d} megabytes through a ${8 * b} megabit per second line?`, a, 'Multiply by 8 to get megabits, then divide.'], [`A ${a} megabyte file, an 8 megabit per second line and a round trip of ${b * 10} ms. Total seconds?`, a + b / 100, 'Pushing takes one second per megabyte here. Add the round trip.']],
    aistack: ['The same sums, different workers', [`A library does ${a * 100} million sums each second and a plain loop ${b} million. How many times faster is the library?`, (100 * a) / b, 'Divide one speed by the other.'], [`Tables get ${a} times larger on each side. How many times more sums does multiplying them take?`, a ** 3, 'The work grows with the cube of the size.']],
    whatisai: ['When accuracy misleads', [`${a} of 100 emails are spam. A filter calls everything normal. What percentage does it get right?`, 100 - a, 'It gets every normal email right and every spam wrong.'], [`A filter catches ${a * 10} of 100 spam emails and wrongly blocks ${b} normal ones. Of the emails it blocks, what fraction are spam?`, (10 * a) / (10 * a + b), 'Divide the spam blocked by everything blocked.']],
    tokens: ['The bill for a long chat', [`Reading ${d * 10} thousand tokens at $2 per million. Cost in cents?`, 2 * d, 'Ten thousand tokens is a hundredth of a million, which costs 2 cents.'], [`${a} messages of ${b * 100} tokens, and the whole chat is read again for each one. Tokens read in total?`, (b * 100 * a * (a + 1)) / 2, 'Add 1, 2, 3 and so on messages, up to the last.']],
    chatbot: ['Changing the odds', [`Reply A has odds ${a} and B has ${b}. Training multiplies A’s odds by 4. New probability of A?`, (4 * a) / (4 * a + b), 'Change the odds first, then divide by the new total.'], [`Reply A has probability 1/${c}. Training multiplies its odds weight by ${b}. New probability of A?`, b / (b + c - 1), 'The weights become the factor against c − 1 for everything else.']],
    hallucination: ['Is a guess worth it?', [`You are ${a * 10}% sure. Right earns 1 and wrong costs ${b}. Average points from guessing?`, a / 10 - (b * (10 - a)) / 10, 'The chance of right, minus the cost times the chance of wrong.'], [`A model answers ${c * 10} questions and is right on ${a * 10}. A wrong answer costs 1 and a right one earns 1. Total points?`, 10 * (a - b), 'Subtract the wrong answers from the right ones.']],
    prompting: ['Narrow it down', [`${d * 6} kinds of reply fit your prompt. You fix something with ${a} options. How many still fit?`, 6 * b, 'Fixing a choice divides the number that remain.'], [`Replies vary in length (${a} options), tone (${b} options) and format (3 options). You fix the format and the tone. How many still fit?`, a, 'Only the length is still open.']],
    rag: ['How close is close?', [`Dot product of the question (${a}, 1) and the page (${b}, 2)?`, d + 2, 'Multiply matching entries and add.'], [`The dot product of a question and a page is ${a}. The question has length ${a} and the page has length ${b}. Cosine similarity?`, 1 / b, 'Divide the dot product by both lengths.']],
    agents: ['Long jobs', [`A step fails ${a}% of the time. Chance that a job of ${b * 5} steps has no failure, from 0 to 1?`, (1 - a / 100) ** (5 * b), 'Multiply the chance of success by itself for every step.'], [`A step fails ${a * 5}% of the time, and a check allows one more try. Chance that the step still fails, from 0 to 1?`, ((a * 5) / 100) ** 2, 'Both tries must fail, so square the chance.']],
    evals: ['Luck in a score', [`A test has ${a * 100} questions and the margin of error is ${b} points. How many questions would halve the margin?`, 400 * a, 'Half the margin needs four times the questions.'], [`A score of 80% on ${100 * b * b} questions. Margin of error in points, using 1.96?`, (1.96 * 40) / (10 * b), '1.96 × √(0.16 / n), times 100.']],
    safety: ['Many attempts', [`An attack works ${a}% of the time. Chance that ${b} attempts all fail, from 0 to 1?`, (1 - a / 100) ** b, 'Multiply the chance of failing by itself for every attempt.'], [`A filter stops ${90 + a}% of attacks, and a second, independent filter stops half of the rest. What percentage get through both?`, (10 - a) / 2, 'Take what the first one misses and halve it.']],
    journey: ['Where the time goes', [`Each token takes ${a * 5} ms to write. How many seconds for ${b * 100} tokens?`, d / 2, 'Multiply, then divide by 1,000.'], [`Network ${b * 10} ms, reading ${a * 100} ms, then ${c * 10} tokens at 10 ms each. Total in ms?`, 10 * b + 100 * a + 100 * c, 'Add the three parts.']],
  }
  return cases[id]
}
