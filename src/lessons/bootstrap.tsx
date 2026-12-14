import { Applied, Experiments } from '../ui/Applied'
const figures = [
  {
    label: 'Draw index',
    start: 1,
    max: 27,
    result: 'Mean from [1, 2, 6]',
    calc: (x: number) => [1, 3, 9].reduce((s, k) => s + [1, 2, 6][Math.floor((x - 1) / k) % 3], 0) / 3,
  },
  {
    label: 'Third score',
    start: 6,
    max: 12,
    result: 'Bootstrap standard error',
    calc: (x: number) => Math.sqrt([1, 2, x].reduce((s, v) => s + (v - (3 + x) / 3) ** 2, 0) / 9),
  },
]
export const Lab = () => <Experiments id="bootstrap" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="bootstrap"
      figures={figures}
      content={[
        'How much could our average change if we collected the data again?',
        'Imagine observed scores 1, 2 and 6. Treat the three rows as a tiny population. Draw three times with replacement, so a row can appear twice. Repeat and keep each mean. Their spread approximates sampling uncertainty.',
        'Will every resample contain all three rows?',
        'No. Drawing 1, 1, 6 repeats one row and omits another.',
        [
          ['P(X^*=x_i)=1/n', 'Each of n row indices is equally likely on each draw.'],
          ['\\bar X^*=\\frac{1}{n}\\sum_i X_i^*', 'Add the resampled values and divide by the original sample size.'],
          [
            'SE_*^2=\\frac{1}{B-1}\\sum_b(\\bar X_b^*-\\mu_*)^2',
            'Across B repeats, subtract their average μ*, square and average with the sample variance correction. The square root is the estimated standard error.',
          ],
          ['[q_{.025},q_{.975}]', 'Sort the means. Cut off 2.5% on each end for an approximate 95% percentile interval.'],
        ],
        'For 1, 2, 6 the original mean is 3. The draw 1, 1, 6 gives 8/3. There are 3³ ordered draws. Only one picks 6 every time.',
        'The first control enumerates all ordered resamples of [1, 2, x] in base three. The second gives the exact spread for that empirical population. For independent draws, variance of their mean is population variance divided by three.',
        'Resample held-out examples to compare two classifiers. Keep each pair of predictions together and compute the score difference on every draw.',
        ['Three rows illustrate the method but give unreliable coverage.', 'For repeated measurements resample independent groups, not individual rows.'],
        [
          ['Mean of draw 2, 2, 5?', 3, 'Divide nine by three.'],
          ['Percent in each tail for a central 90% interval?', 5, 'Split the excluded 10% equally.'],
        ],
        ['What should be kept together?', 'Both predictions on one row', 'Only correct predictions', 'Pairing preserves shared difficulty.'],
      ]}
    />
  )
}
