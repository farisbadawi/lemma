import { Applied, Experiments } from '../ui/Applied'
const figures = [
  { label: 'Good messages hidden out of 80', start: 8, max: 80, result: 'False positive rate (%)', calc: (x: number) => (100 * x) / 80 },
  { label: 'Spam share (%)', start: 20, max: 100, result: 'Flagged (%) at 90% recall and 10% FPR', calc: (x: number) => 10 + 0.8 * x },
]
export const Lab = () => <Experiments id="fairness" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="fairness"
      figures={figures}
      content={[
        'Can two groups have the same accuracy while one loses more useful messages to a spam filter?',
        'Call spam positive. A false positive hides a good message. A false negative lets spam through. In each group count the mistakes separately, then divide by the number of chances to make that kind of mistake.',
        'Do equal total mistakes imply equal false positive rates?',
        'No. The kinds of mistakes and the denominators can differ.',
        [
          ['FPR=FP/(FP+TN)', 'Among good messages, divide those flagged by all good messages. TN counts correctly delivered ones.'],
          ['TPR=TP/(TP+FN)', 'Among spam messages, divide caught spam by all spam. This is recall.'],
          ['P(\\text{flag})=p\\,TPR+(1-p)\\,FPR', 'Split flagged messages into spam and good mail. Weight rates by spam share p and its complement.'],
        ],
        'Each group has 80 good and 20 spam messages. A hides 8 good and misses 2 spam. B hides 2 good and misses 8 spam. Both score 90% accuracy. Their false positive rates are 10% and 2.5%.',
        'Equal opportunity compares recall. Equalized odds compares both recall and false positive rates. Demographic parity compares overall selection rates. With unequal base rates these goals can conflict. Decide which errors matter with the people affected.',
        'Audit thresholds on validation data, then report group counts and uncertainty on held-out data. A lower spam threshold can catch more spam while hiding more good mail.',
        ['Small groups give noisy rates.', 'A rate with zero eligible cases is undefined. No single metric establishes fairness.'],
        [
          ['Group B recall in percent in the example?', 60, '12 of 20 spam messages were caught.'],
          ['False positive gap in percentage points?', 7.5, 'Subtract 2.5 from 10.'],
        ],
        ['What does equalized odds compare?', 'Both conditional rates', 'Only accuracy', 'It checks decisions conditional on each true outcome.'],
      ]}
    />
  )
}
