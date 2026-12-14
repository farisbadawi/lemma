import { Applied, Experiments } from '../ui/Applied'
const figures = [
  { label: 'Third duration', start: 12, max: 30, result: 'Mean replacement', calc: (x: number) => (6 + x) / 3 },
  { label: 'Known colors', start: 3, max: 15, result: 'Indicator columns including other', calc: (x: number) => x + 1 },
]
export const Lab = () => <Experiments id="data" figures={figures} />
export default function Lesson() {
  return (
    <Applied
      id="data"
      figures={figures}
      content={[
        'What does a blank cell tell a model?',
        'Start by counting missing entries, inspecting ranges, and checking duplicates and impossible units. A blank duration might mean the timer failed. Zero would mean it recorded an instant event. Keep a flag for missingness when that distinction matters.',
        'Does one extreme duration pull the mean upwards?',
        'Yes. Compare the mean of 2, 4, x with its median of 4 for x at least 4.',
        [
          ['L(c)=\\sum_{i\\in O}(x_i-c)^2', 'Choose one replacement c. Measure squared discrepancies on the observed training rows O.'],
          ["L'(c)=2|O|c-2\\sum_{i\\in O}x_i", 'Differentiate each square. Each observed row contributes 2c minus twice its value.'],
          [
            'c=\\sum_{i\\in O}x_i/|O|',
            'Set the derivative to zero and divide by twice the count. Positive curvature makes this a minimum for a nonempty set.',
          ],
        ],
        'For 2, 4, 12 and a blank, the observed mean is 18/3 = 6. The median is 4. It minimizes absolute error because moving either way increases the distance to at least two points.',
        'For unordered colors, give each category its own indicator. With columns red, blue, other, blue becomes [0, 1, 0]. A linear model selects the blue weight. Reserve other for unseen values and use a reference category if fitting an intercept with unregularized least squares.',
        'Fit the imputer and category vocabulary inside each training fold. Apply those same rules to validation rows. Compare a median baseline with a model that also sees a missingness flag.',
        ['Filling with the mean shrinks observed variation.', 'Check why entries are missing. A biased sample can stay biased after filling.'],
        [
          ['Mean fill for 3, blank, 9?', 6, 'Use only the two observed values.'],
          ['Median fill for 1, 3, 50?', 3, 'Sort and take the middle value.'],
        ],
        ['Where should a replacement be fitted?', 'Training fold', 'All data', 'Validation rows must stay unseen.'],
      ]}
    />
  )
}
