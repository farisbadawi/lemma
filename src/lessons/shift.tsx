import { Applied, Experiments } from '../ui/Applied'
const figures = [
  { label: 'Night share (%)', start: 20, max: 100, result: 'Total error (%)', calc: (x: number) => 5 + 0.2 * x },
  { label: 'New night share (%)', start: 60, max: 100, result: 'Weight from 20% baseline', calc: (x: number) => x / 20 },
]
export const Lab = () => <Experiments id="shift" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="shift"
      figures={figures}
      content={[
        'How can a model get worse while staying equally accurate in every group?',
        'A recognizer misses 5% of daylight images and 25% of night images. If more users take photos at night, the overall error rises. Start by separating changes in the mix from changes within each group.',
        'What happens when night images become more common?',
        'The harder group receives more weight.',
        [
          ['R=(E_d+E_n)/N', 'Count day and night errors and divide by total images N.'],
          ['R=(N_d/N)r_d+(N_n/N)r_n', 'Replace each error count by group size times its error rate.'],
          ['R=0.05+0.20q', 'Night fraction q leaves fraction 1 − q for day. Expand the weighted sum.'],
        ],
        'At 20% night, error is 5% + 20% × 0.2 = 9%. At 60% night it reaches 17%.',
        'Covariate shift changes input frequencies while the label rule given inputs stays fixed. Label shift changes class frequencies with stable inputs within each class. Concept drift changes the label rule itself. Group totals alone cannot tell these apart.',
        'For stable group errors, weight each example by new group share divided by old share. Multiplying the old share by this ratio recovers the new share. Check recent labeled examples and use a time-based holdout.',
        ['No weight can create evidence for a group absent in training.', 'A changed input histogram alone cannot prove accuracy dropped.'],
        [
          ['Error in percent at 50% night?', 15, 'Average the two rates.'],
          ['Weight when share rises from 10% to 40%?', 4, 'Divide new share by old.'],
        ],
        ['Which detects changing error directly?', 'Fresh labeled cases', 'Input counts alone', 'Errors require known outcomes.'],
      ]}
    />
  )
}
