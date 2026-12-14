import { Applied, Experiments } from '../ui/Applied'
const figures = [
  { label: 'Independent tests', start: 20, max: 40, result: 'False alarm risk (%)', calc: (x: number) => 100 * (1 - 0.95 ** x) },
  { label: 'Detections in 100 trials', start: 80, max: 100, result: 'Estimated power (%)', calc: (x: number) => x },
]
export const Lab = () => <Experiments id="testing" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="testing"
      figures={figures}
      content={[
        'If a result looks surprising, how often would chance produce something this extreme?',
        'Suppose a page redesign lifts clicks from 10% to 13%. The effect is three percentage points. Under the null hypothesis of no change, shuffle group labels and recompute the difference. For a two-sided test, count differences at least as large in absolute value.',
        'Would more independent tests make at least one false alarm more likely?',
        'Yes. Each extra test adds a chance to cross the threshold.',
        [
          ['p=P_0(|T|\\ge |t|)', 'T is the random difference under the null, t the observed one. The p-value measures the tail under that assumption.'],
          [
            'P(0\\text{ alarms})=(1-\\alpha)^m',
            'If each of m independent true nulls triggers with probability α, multiply the chances of avoiding each alarm.',
          ],
          ['P(\\ge 1)=1-(1-\\alpha)^m', 'Subtract the chance of none from one.'],
          ['P(\\ge 1)\\le m(\\alpha/m)=\\alpha', 'Even with dependence, a union is at most the sum of individual risks. Bonferroni tests each at α/m.'],
        ],
        'With 20 independent true nulls at 5%, 1 − 0.95²⁰ ≈ 64.2%. Using 0.05/20 = 0.0025 per test caps the family risk at 5%.',
        'Power is the chance to detect a particular real effect. If 80 of 100 simulated experiments with that effect reject, estimated power is 80%. More data can help detect small effects. Stricter thresholds can reduce power.',
        'Compare many model variants with a prespecified test and report the effect and its interval. Use paired comparisons when models predict the same cases.',
        ['A p-value is not the probability the null is true.', 'Shuffling requires exchangeable labels under the null.'],
        [
          ['Bonferroni threshold for 5 tests at family risk 0.05?', 0.01, 'Divide 0.05 by five.'],
          ['Miss rate when power is 0.8?', 0.2, 'Subtract power from one.'],
        ],
        ['Which measures practical magnitude?', 'Difference in click rates', 'The p-value', 'A difference is in the units of the outcome.'],
      ]}
    />
  )
}
