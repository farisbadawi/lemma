import { Applied, Experiments } from '../ui/Applied'
const figures = [
  { label: 'Second distance (km)', start: 4, max: 12, result: 'Loss increase after swap', calc: (x: number) => 4 * (x - 1) ** 2 },
  { label: 'Trip distance (km)', start: 4, max: 12, result: 'Minutes above 1 km reference', calc: (x: number) => 2 * (x - 1) },
]
export const Lab = () => <Experiments id="explain" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="explain"
      figures={figures}
      content={[
        'How can we test which inputs a model relies on?',
        'Imagine predicting travel time from distance and weather. Keep the model fixed. Shuffle distance across held-out trips and measure the extra error. This breaks the link to the right trip while preserving the list of distances.',
        'Can two duplicate inputs make one seem unimportant?',
        'Yes. A model may use a substitute or ignore one copy entirely.',
        [
          ['L=\\frac1n\\sum_i(y_i-f(x_i))^2', 'Average squared prediction errors for n trips.'],
          ['I_j=L_{\\text{shuffled }j}-L', 'Replace column j by its permutation and subtract the baseline loss. Positive values mean the shuffle hurt.'],
          [
            'f(x)-f(z)=\\sum_j w_j(x_j-z_j)',
            'For a linear model subtract the prediction at reference z. The intercept cancels, leaving each local contribution.',
          ],
        ],
        'Predict twice the distance. Trips of 1 and 4 km take 2 and 8 minutes. Baseline loss is zero. Swap distances and the two errors are 6 and −6. Average squared loss rises by 36 minutes squared.',
        'Permutation importance summarizes performance across examples. A local contribution describes one prediction relative to a chosen reference. At 4 km versus 1 km the linear model predicts 6 extra minutes.',
        'Repeat permutations to assess variability. Compare correlated columns individually and together. A negative result can reflect random variation or a harmful feature.',
        ['Shuffling correlated features can create impossible combinations.', 'Reliance on an input does not establish a causal effect.'],
        [
          ['Baseline loss 3, shuffled loss 8. Importance?', 5, 'Subtract three from eight.'],
          ['Weight 3, input 5, reference 2. Contribution?', 9, 'Multiply three by the change in input.'],
        ],
        ['What stays fixed during permutation?', 'Trained parameters', 'Pairing of inputs with rows', 'We measure reliance of the fitted model.'],
      ]}
    />
  )
}
