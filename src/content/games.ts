// Every quiz. Ten kinds of game share these sets; matching decks are also made from the glossary, so new terms join by themselves.
import { byId, TRACKS, type TrackId } from './curriculum'
import { GLOSSARY } from './glossary'

export type Kind = 'name' | 'match' | 'groups' | 'order' | 'truth' | 'guess' | 'decode' | 'fix' | 'gates' | 'bits'
type Base = { id: string; title: string; line: string; track: TrackId }
export type NameGame = Base & { kind: 'name'; secs: number; items: string[][] } // clue, answer, other accepted answers
export type GroupsGame = Base & { kind: 'groups'; groups: [name: string, words: string[]][] }
export type OrderGame = Base & { kind: 'order'; from: string; to: string; items: [string, string][] } // already in the right order
export type TruthGame = Base & { kind: 'truth'; items: [string, boolean, string][] }
export type GuessGame = Base & { kind: 'guess'; items: [q: string, answer: number, unit: string, min: number, max: number, why: string][] }
export type DecodeGame = Base & { kind: 'decode'; text: string; items: string[][] } // each [bracket] in the text: right meaning first, then wrong ones
export type FixGame = Base & { kind: 'fix'; story: string; steps: { see: string; options: [string, boolean, string][] }[] }
export type MatchGame = Base & { kind: 'match'; ids: string[] }
export type Game = NameGame | GroupsGame | OrderGame | TruthGame | GuessGame | DecodeGame | FixGame | MatchGame | (Base & { kind: 'gates' | 'bits' })

export const KINDS: Record<Kind, { name: string; how: string }> = {
  name: { name: 'Name them all', how: 'Type every answer before the clock runs out. Any order.' },
  match: { name: 'Match up', how: 'Pair each word with its meaning.' },
  groups: { name: 'Four groups', how: 'Find the four that belong together, four times. Four mistakes and it is over.' },
  order: { name: 'Put in order', how: 'Tap them in the right order.' },
  truth: { name: 'True or trap', how: 'Decide fast. Every answer comes with its reason.' },
  guess: { name: 'Guess the number', how: 'Slide to your best guess. Being within a factor of two counts.' },
  decode: { name: 'Translate the jargon', how: 'Turn a sentence full of jargon into plain words, piece by piece.' },
  fix: { name: 'What went wrong?', how: 'Choose the cause first, then the cure.' },
  gates: { name: 'Build the circuit', how: 'Choose the gates that produce the table you are given.' },
  bits: { name: 'Flip to the number', how: 'Set eight switches to make the number shown. Beat the clock.' },
}

const SETS: Game[] = [
  /* ---------- Name them all ---------- */
  { id: 'name-parts', kind: 'name', track: 'hw', title: 'Inside the box', line: 'Ten parts of a computer, from what they do.', secs: 120, items: [
    ['Runs one instruction after another', 'CPU', 'processor', 'central processing unit'], ['Thousands of simple workers side by side', 'GPU', 'graphics card', 'graphics processing unit'],
    ['Large working memory that forgets when the power goes', 'RAM', 'memory', 'main memory', 'dram'], ['Tiny fast memory between processor and main memory', 'cache', 'cpu cache'],
    ['A handful of numbers held inside the processor itself', 'registers', 'register'], ['Keeps your files when the power is off', 'SSD', 'disk', 'storage', 'hard drive', 'hard disk', 'drive', 'flash'],
    ['A switch with no moving parts, billions to a chip', 'transistor', 'transistors'], ['The beat every part of the chip keeps time to', 'clock', 'clock signal'],
    ['A few transistors that make one yes or no decision', 'logic gate', 'gate', 'gates', 'logic gates'], ['The memory on a graphics card', 'VRAM', 'video memory', 'video ram', 'hbm', 'gpu memory']] },
  { id: 'name-acronyms', kind: 'name', track: 'ai', title: 'Alphabet soup', line: 'Twelve short forms you will meet in any article about AI.', secs: 150, items: [
    ['Predicts the next token: large language model', 'LLM', 'llms'], ['Search first, then answer: retrieval-augmented generation', 'RAG'], ['Learning from people’s ratings: reinforcement learning from human feedback', 'RLHF'],
    ['The chip that does the arithmetic: graphics processing unit', 'GPU', 'gpus'], ['How one program asks another for something: application programming interface', 'API', 'apis'], ['Machines that learn from examples: machine learning', 'ML'],
    ['Pictures in, labels out: convolutional neural network', 'CNN'], ['Gluing frequent letter pairs into tokens: byte pair encoding', 'BPE'], ['A cheap way to fine-tune: low-rank adaptation', 'LoRA'],
    ['Google’s AI chip: tensor processing unit', 'TPU'], ['Arithmetic speed: floating-point operations per second', 'FLOPS', 'flop', 'flop/s'], ['A machine as capable as people at most tasks: artificial general intelligence', 'AGI']] },
  { id: 'name-jargon', kind: 'name', track: 'ai', title: 'Say the word', line: 'Twelve pieces of AI jargon, from a plain description.', secs: 180, items: [
    ['A piece of a word that a model reads', 'token', 'tokens'], ['The most text a model can hold at once', 'context window', 'context', 'context length'], ['A fluent statement that is not true', 'hallucination', 'hallucinations', 'confabulation'],
    ['What you type to a model', 'prompt', 'prompts'], ['A number that training adjusts', 'parameter', 'parameters', 'weight', 'weights'], ['Using a trained model, as opposed to training it', 'inference'],
    ['Training a finished model a bit more on special examples', 'fine-tuning', 'finetuning', 'fine tune', 'fine-tune'], ['A list of numbers that stands for a meaning', 'embedding', 'embeddings', 'vector'], ['A model that acts in a loop using tools', 'agent', 'agents', 'ai agent'],
    ['A standard test for comparing models', 'benchmark', 'benchmarks', 'eval', 'evals'], ['Storing weights with fewer bits', 'quantization', 'quantisation', 'quantized'], ['Hidden text that hijacks an AI', 'prompt injection', 'injection']] },
  { id: 'name-software', kind: 'name', track: 'sw', title: 'Software words', line: 'Ten things software people say as if everyone knew them.', secs: 130, items: [
    ['Translates a whole program before it runs', 'compiler', 'compilers'], ['Runs a program line by line', 'interpreter'], ['Shares the machine between programs', 'operating system', 'os', 'kernel'],
    ['A program that is running right now', 'process', 'processes'], ['Lets the system talk to one device', 'driver', 'drivers', 'device driver'], ['Ready-made code you call from your own', 'library', 'libraries', 'package', 'module'],
    ['A computer that answers requests', 'server', 'servers'], ['A mistake in a program', 'bug', 'bugs'], ['The delay before a reply starts', 'latency', 'lag', 'ping'], ['The language most AI code is written in', 'Python']] },
  { id: 'name-units', kind: 'name', track: 'hw', title: 'Kilo to exa', line: 'The names for a thousand, a million, and on up.', secs: 60, items: [
    ['1,000', 'kilo'], ['1,000,000', 'mega'], ['A 1 with 9 zeros', 'giga'], ['A 1 with 12 zeros', 'tera'], ['A 1 with 15 zeros', 'peta'], ['A 1 with 18 zeros', 'exa']] },
  { id: 'name-linalg', kind: 'name', track: 'linalg', title: 'Arrow words', line: 'Eight words from linear algebra.', secs: 110, items: [
    ['An ordered list of numbers', 'vector', 'vectors'], ['The length of a vector', 'norm', 'magnitude'], ['Multiply matching entries and add', 'dot product', 'inner product', 'dot'], ['At a right angle', 'orthogonal', 'perpendicular'],
    ['A grid of numbers that transforms space', 'matrix', 'matrices'], ['A direction a matrix only stretches', 'eigenvector', 'eigenvectors'], ['The number of independent directions a matrix can reach', 'rank'], ['Undoes a matrix', 'inverse']] },
  { id: 'name-calc', kind: 'name', track: 'calc', title: 'Slopes and downhill', line: 'Nine words from calculus and optimization.', secs: 120, items: [
    ['The slope at one point', 'derivative', 'derivatives'], ['All the partial slopes in one arrow', 'gradient', 'gradients'], ['Slopes multiply through a composition', 'chain rule', 'the chain rule'], ['Area under a curve', 'integral', 'integrals', 'integration'],
    ['The matrix of second derivatives', 'Hessian'], ['How far to move on each step', 'learning rate', 'step size'], ['Flat, but neither a top nor a bottom', 'saddle point', 'saddle'], ['Keeps some speed from earlier steps', 'momentum'], ['Bowl-shaped, with one bottom', 'convex', 'convexity']] },
  { id: 'name-prob', kind: 'name', track: 'prob', title: 'Chance words', line: 'Eight words from probability and information theory.', secs: 110, items: [
    ['Belief before the evidence', 'prior', 'priors'], ['Belief after the evidence', 'posterior'], ['Average squared distance from the mean', 'variance'], ['The bell curve', 'Gaussian', 'normal', 'normal distribution'],
    ['The long-run average', 'expectation', 'expected value', 'mean'], ['Average surprise', 'entropy'], ['Extra surprise from using the wrong distribution', 'KL divergence', 'kl', 'relative entropy'], ['Moving together, which does not prove a cause', 'correlation', 'covariance']] },
  { id: 'name-ml', kind: 'name', track: 'ml', title: 'Name that method', line: 'Nine classical methods, from what they do.', secs: 130, items: [
    ['Fits a straight line', 'linear regression'], ['Fits a line, then squashes it into a probability', 'logistic regression'], ['Asks the closest examples to vote', 'k-nearest neighbours', 'knn', 'nearest neighbours', 'nearest neighbors', 'k nearest neighbors'], ['Moves k centres until they settle', 'k-means', 'kmeans', 'k means clustering'],
    ['Finds the directions with the most spread', 'PCA', 'principal component analysis'], ['Twenty questions about the data', 'decision tree', 'decision trees', 'tree'], ['Many trees, averaged', 'random forest', 'random forests'], ['Each new tree fixes the last ones’ errors', 'gradient boosting', 'boosting'], ['The widest possible margin', 'support vector machine', 'svm', 'support vector machines']] },
  { id: 'name-dl', kind: 'name', track: 'dl', title: 'Parts of a network', line: 'Nine pieces of deep learning.', secs: 130, items: [
    ['Zero for negatives, unchanged for positives', 'ReLU'], ['Turns scores into probabilities that add to 1', 'softmax'], ['Sends the error backwards through the network', 'backpropagation', 'backprop'], ['Randomly switches units off in training', 'dropout'],
    ['Slides a small filter over an image', 'convolution', 'conv'], ['Lets each token look at the others', 'attention', 'self-attention', 'self attention'], ['Adds a layer’s input to its output', 'residual connection', 'skip connection', 'residual', 'residuals'], ['One pass through all the training data', 'epoch'], ['The block behind every modern language model', 'transformer', 'transformers']] },
  { id: 'name-gen', kind: 'name', track: 'gen', title: 'Makers and players', line: 'Eight ideas from generative models and reinforcement learning.', secs: 120, items: [
    ['Learns to undo noise, step by step', 'diffusion', 'diffusion model'], ['A forger against a detective', 'GAN', 'generative adversarial network'], ['Squeezes data into a small code and rebuilds it', 'autoencoder', 'vae', 'autoencoders'], ['Controls how adventurous the sampling is', 'temperature'],
    ['The number an agent tries to collect', 'reward', 'rewards'], ['A rule for choosing actions', 'policy'], ['Makes later rewards count less', 'discount', 'discount factor', 'gamma'], ['Learns the value of each action in each state', 'Q-learning', 'q learning']] },

  /* ---------- Four groups ---------- */
  { id: 'groups-ai', kind: 'groups', track: 'ai', title: 'Sort out AI', line: 'Sixteen words from the news.', groups: [
    ['Things you do to a model', ['Train', 'Fine-tune', 'Prompt', 'Quantize']], ['Kinds of learning', ['Supervised', 'Unsupervised', 'Reinforcement', 'Self-supervised']],
    ['Ways an answer goes wrong', ['Hallucination', 'Bias', 'Out of date', 'Prompt injection']], ['What a language model reads or writes', ['Token', 'Context', 'System message', 'Reply']]] },
  { id: 'groups-hw', kind: 'groups', track: 'hw', title: 'Sort out the machine', line: 'Sixteen words from inside the box.', groups: [
    ['Places to keep data', ['Register', 'Cache', 'RAM', 'SSD']], ['Logic gates', ['AND', 'OR', 'NAND', 'XOR']], ['Steps of one instruction', ['Fetch', 'Decode', 'Execute', 'Write back']], ['Chips and processors', ['CPU', 'GPU', 'TPU', 'Core']]] },
  { id: 'groups-sw', kind: 'groups', track: 'sw', title: 'Sort out software', line: 'Sixteen words programmers use.', groups: [
    ['Programming languages', ['Python', 'C', 'Rust', 'JavaScript']], ['Operating systems', ['Linux', 'Windows', 'macOS', 'Android']], ['Jobs of an operating system', ['Scheduling', 'Files', 'Permissions', 'Drivers']], ['Used to load a web page', ['Browser', 'Server', 'Request', 'Address']]] },
  { id: 'groups-maths', kind: 'groups', track: 'linalg', title: 'Sort out the maths', line: 'Sixteen words from four subjects.', groups: [
    ['Linear algebra', ['Matrix', 'Rank', 'Eigenvector', 'Dot product']], ['Calculus', ['Derivative', 'Integral', 'Chain rule', 'Limit']], ['Probability', ['Prior', 'Variance', 'Likelihood', 'Expectation']], ['Optimizers and their settings', ['Adam', 'Momentum', 'Learning rate', 'Batch size']]] },
  { id: 'groups-models', kind: 'groups', track: 'arch', title: 'Sort out the models', line: 'Sixteen names, four families.', groups: [
    ['Read a sequence', ['Transformer', 'LSTM', 'RNN', 'GRU']], ['Make new data', ['GAN', 'VAE', 'Diffusion', 'Normalizing flow']], ['Group or compress without labels', ['k-means', 'PCA', 'Gaussian mixture', 'Autoencoder']], ['Built from decision trees', ['Random forest', 'Gradient boosting', 'Bagged trees', 'Single tree']]] },

  /* ---------- Put in order ---------- */
  { id: 'order-memory', kind: 'order', track: 'hw', title: 'Fast to slow', line: 'Six places a number can wait.', from: 'Fastest', to: 'Slowest', items: [
    ['Register', 'under 1 ns'], ['CPU cache', 'about 5 ns'], ['Main memory (RAM)', 'about 100 ns'], ['Flash disk (SSD)', '0.1 to 1 ms'], ['Spinning hard disk', '5 to 10 ms'], ['Server across the internet', '20 to 200 ms']] },
  { id: 'order-cpu', kind: 'order', track: 'hw', title: 'One instruction', line: 'What a processor does to add two numbers from memory.', from: 'First', to: 'Last', items: [
    ['Fetch the instruction from memory', 'the program counter says where'], ['Decode it to see what it asks for', 'which operation, which registers'], ['Execute it in the arithmetic unit', 'gates do the adding'], ['Write the result to a register', 'now other instructions can use it'], ['Move the program counter on', 'ready for the next one']] },
  { id: 'order-size', kind: 'order', track: 'hw', title: 'Small to large', line: 'From one switch to a building.', from: 'Smallest', to: 'Largest', items: [
    ['Transistor', 'one switch'], ['Logic gate', 'a few transistors'], ['Adder', 'dozens of gates'], ['Processor core', 'millions of gates'], ['GPU', 'thousands of simple cores'], ['Server', 'often eight GPUs'], ['Data centre', 'thousands of servers']] },
  { id: 'order-layers', kind: 'order', track: 'sw', title: 'Down the stack', line: 'One matrix multiplication, from your words to the metal.', from: 'Closest to you', to: 'Closest to the metal', items: [
    ['Your Python code', 'a @ b'], ['PyTorch', 'chooses a routine for this shape and device'], ['CUDA library', 'a tuned matrix routine'], ['GPU driver', 'hands the work to the card'], ['GPU cores', 'multiply and add'], ['Transistors', 'switch on and off']] },
  { id: 'order-web', kind: 'order', track: 'sw', title: 'Press send', line: 'One message to a chatbot and back.', from: 'First', to: 'Last', items: [
    ['Your app wraps your words in a request', 'usually as JSON'], ['The request is encrypted and split into packets', 'so nobody on the way can read it'], ['Routers pass the packets along', 'each knows only the next hop'], ['A server checks your key and queues the job', 'who are you, and is there room?'], ['The model runs on GPUs', 'one token at a time'], ['The reply streams back to your screen', 'that is why it appears word by word']] },
  { id: 'order-chatbot', kind: 'order', track: 'ai', title: 'Making a chatbot', line: 'From raw text to something you can talk to.', from: 'First', to: 'Last', items: [
    ['Collect and clean text', 'trillions of tokens'], ['Learn the tokenizer', 'which pieces words split into'], ['Pretrain on next-token prediction', 'almost all of the cost'], ['Instruction tuning on example answers', 'learns to reply, not ramble'], ['Learn from people’s preferences', 'learns which reply is better'], ['Test it, then release it', 'and keep watching']] },
  { id: 'order-train', kind: 'order', track: 'dl', title: 'One training step', line: 'What a network does with each batch.', from: 'First', to: 'Last', items: [
    ['Take a batch of examples', 'inputs with known answers'], ['Run them forward', 'to get predictions'], ['Measure the loss', 'how wrong was that?'], ['Run backpropagation', 'a gradient for every weight'], ['Update the weights', 'one small step downhill']] },

  /* ---------- True or trap ---------- */
  { id: 'truth-gpu', kind: 'truth', track: 'hw', title: 'Chip myths', line: 'Seven claims about processors and memory.', items: [
    ['A GPU is faster than a CPU at every task.', false, 'Only when the job splits into many equal pieces. A job that must be done in order runs faster on a CPU core.'], ['Most of the work in a neural network is multiplying and adding.', true, 'Matrix multiplication is multiply and add, repeated. That is why it splits so well.'],
    ['Closing a program frees the RAM it was using.', true, 'The operating system takes the memory back and can give it to something else.'], ['More RAM always makes a computer faster.', false, 'Only if you were running out. Otherwise the extra sits empty.'],
    ['A model with twice the parameters needs about twice the memory.', true, 'Each parameter takes a fixed number of bytes, so memory grows in step.'], ['Chips calculate in decimal and convert to binary for storage.', false, 'Ordinary processors calculate in binary too. Decimal appears only when a number is shown to you.'],
    ['A GPU can sit idle while waiting for data.', true, 'Reading memory is often the slow part, so the arithmetic units wait.']] },
  { id: 'truth-software', kind: 'truth', track: 'sw', title: 'Software myths', line: 'Seven claims about programs.', items: [
    ['A processor runs Python directly.', false, 'It only runs its own machine instructions. The Python interpreter is a program that stands in between.'], ['The same machine code runs on any processor.', false, 'It is made for one family of processors. That is why downloads ask which chip you have.'],
    ['One processor core can run dozens of programs at once.', false, 'It switches between them every few milliseconds, which only looks like at once.'], ['Most AI heavy lifting happens in Python.', false, 'Python gives the orders. Fast compiled routines on the GPU do the arithmetic.'],
    ['An API is a way for one program to ask another for something.', true, 'It fixes what you may ask and what comes back.'], ['Deleting a file usually wipes its contents immediately.', false, 'Usually only its entry is removed. The space is marked free and overwritten later.'], ['A better algorithm on an old laptop can beat a worse one on a supercomputer.', true, 'With a large enough input it always will, if the better method grows more slowly.']] },
  { id: 'truth-halluc', kind: 'truth', track: 'ai', title: 'Does the AI know?', line: 'Eight claims about chatbots.', items: [
    ['A confident tone means the answer is more likely to be right.', false, 'Tone is learned style. Models can state false things as fluently as true ones.'], ['A chatbot looks up each answer in a stored copy of the web.', false, 'It has weights, not pages. It only looks things up if it is given a search tool.'],
    ['Asking the same question twice can give different answers.', true, 'The next token is usually sampled, so chance plays a part.'], ['A model can invent a book, author and page number.', true, 'A citation has a familiar pattern, and the pattern can be filled in without a real source.'],
    ['By default, a chatbot learns permanently from what you just typed.', false, 'The weights do not change during a chat. Your messages may be kept for later training, depending on the service and your settings.'], ['Giving the model the source text lowers the risk of made-up facts.', true, 'It can then copy from the page instead of guessing. It can still misread it.'],
    ['Setting temperature to 0 guarantees the truth.', false, 'It picks the likeliest token every time. The likeliest token can be wrong.'], ['Scoring tests only on right answers rewards guessing.', true, 'A blank scores the same as a miss, so a guess can only help.']] },
  { id: 'truth-safe', kind: 'truth', track: 'ai', title: 'Safe or not?', line: 'Eight situations. Is it a sensible thing to do?', items: [
    ['Paste a customer’s medical record into a free chatbot to summarize it.', false, 'Private data about someone else, sent to a service with no agreement in place. Remove the details, or use an approved tool.'], ['Ask AI for ten title ideas and pick one yourself.', true, 'Low stakes, easy to judge, and you make the choice.'],
    ['Let an agent read unknown emails, see your files and send messages, all unattended.', false, 'A hidden instruction in one email could make it send your files out. Take away at least one of the three.'], ['Use AI to draft code, then run tests and read it.', true, 'You have a way to check it before it matters.'],
    ['Copy a legal citation from a chatbot straight into a court filing.', false, 'Cases can be invented. Open every source before you rely on it.'], ['Ask a chatbot to explain a contract clause, then confirm with a lawyer before signing.', true, 'It helps you ask better questions. The person who answers for it makes the call.'],
    ['Trust a caller because the voice sounds exactly like your sister.', false, 'Voices can be cloned from a short recording. Hang up and call the number you know.'], ['Reject every job applicant an AI scores under 50, without looking.', false, 'The model can carry old bias, and nobody would notice. High stakes need a person and an audit.']] },
  { id: 'truth-maths', kind: 'truth', track: 'calc', title: 'Maths traps', line: 'Eight claims that catch people out.', items: [
    ['If the dot product of two vectors is 0, they point in opposite directions.', false, 'They are perpendicular. Opposite directions give a negative dot product.'], ['The gradient points in the direction of steepest increase.', true, 'So training steps the other way.'],
    ['Matrix multiplication gives the same result in either order.', false, 'Rotating then stretching differs from stretching then rotating.'], ['A larger learning rate always trains faster.', false, 'Past a limit each step overshoots by more than the last, and the loss grows.'],
    ['A 99% accurate test for a rare disease can be wrong for most people it flags.', true, 'Healthy people are so many that their false alarms outnumber the real cases.'], ['Zero training error means the model is good.', false, 'It may have memorized. Only unseen data can tell.'],
    ['Cross-entropy punishes a confident wrong answer the most.', true, 'The penalty is minus the log of the probability given to the truth, which shoots up near 0.'], ['The logarithm turns multiplication into addition.', true, 'That is why products of many probabilities are computed as sums of logs.']] },
  { id: 'truth-ml', kind: 'truth', track: 'ml', title: 'Model traps', line: 'Seven claims about training and testing.', items: [
    ['It is fine to choose settings using the test set.', false, 'Then the test set has been trained on, and its score is too kind.'], ['With 1% fraud, a model that never flags anything is 99% accurate.', true, 'That is why accuracy alone is misleading for rare events.'],
    ['Adding features can make a model worse on new data.', true, 'It can latch on to noise in them.'], ['k-means always finds the best clusters.', false, 'It settles wherever its starting points lead, so people run it several times.'],
    ['L1 regularization can set weights exactly to zero.', true, 'Its pull does not fade near zero, so small weights are pushed all the way.'], ['If ice cream sales and drownings rise together, one causes the other.', false, 'Hot weather drives both.'], ['A random forest averages many trees to cut variance.', true, 'Each tree overfits in its own way, and the errors partly cancel.']] },

  /* ---------- Guess the number ---------- */
  { id: 'guess-memory', kind: 'guess', track: 'hw', title: 'How big is it?', line: 'Five sizes to feel in your bones.', items: [
    ['How many bits are in one byte?', 8, 'bits', 1, 128, 'Eight switches, so 256 patterns.'], ['How much memory does a 7 billion parameter model need at 16 bits each?', 14, 'GB', 0.5, 1000, 'Two bytes each: 7 billion × 2 = 14 GB.'],
    ['The same model at 4 bits each?', 3.5, 'GB', 0.1, 200, 'Half a byte each: 7 billion × 0.5 = 3.5 GB.'], ['A 70 billion parameter model at 16 bits?', 140, 'GB', 2, 5000, 'Too big for one 80 GB chip, so it is split or shrunk.'],
    ['How many times slower is main memory than a register, if a register takes 1 ns?', 100, 'times', 2, 10000, 'About 100 ns for main memory. That is why caches exist.']] },
  { id: 'guess-scale', kind: 'guess', track: 'hw', title: 'How much does it take?', line: 'Five numbers about training large models.', items: [
    ['How much power can one H100 chip draw?', 700, 'watts', 10, 20000, 'Up to 700 W, about as much as a small microwave oven puts out.'], ['How much electricity did training GPT-3 use, by one published estimate?', 1287, 'MWh', 10, 100000, 'Patterson and colleagues estimated 1,287 MWh in 2021.'],
    ['How many tokens was the 70 billion parameter model Chinchilla trained on?', 1400, 'billion', 10, 100000, 'About 1.4 trillion, which is 20 tokens for every parameter.'], ['How much memory does one H100 (SXM) carry?', 80, 'GB', 4, 2000, 'Enough for a 40 billion parameter model at 16 bits, with nothing left over.'],
    ['Training work is about how many operations per parameter per token?', 6, 'operations', 1, 200, 'Two for the forward pass and four for the backward pass.']] },
  { id: 'guess-steps', kind: 'guess', track: 'sw', title: 'How many steps?', line: 'Five searches and sorts.', items: [
    ['Most looks needed to find a name among 1,000 sorted names, halving each time?', 10, 'looks', 1, 1000, 'Halve 1,000 ten times and one is left.'], ['Among a billion sorted names?', 30, 'looks', 1, 100000, 'A million times more names costs only 20 more looks.'],
    ['Average looks to find one of 1,000 names by reading from the top?', 500, 'looks', 5, 100000, 'On average you get about halfway.'], ['Handshakes when 100 people all greet each other?', 4950, 'handshakes', 50, 500000, '100 × 99 / 2. Comparing everything with everything grows with the square.'],
    ['Multiplications to multiply two 100 by 100 matrices the plain way?', 1e6, '', 1000, 1e9, '100 × 100 entries, 100 multiplications each.']] },
  { id: 'guess-tokens', kind: 'guess', track: 'ai', title: 'Count the tokens', line: 'Five everyday amounts of text. Rule of thumb: 3 words are about 4 tokens in English.', items: [
    ['A 300 word email?', 400, 'tokens', 20, 10000, '300 × 4/3 = 400.'], ['A 90,000 word novel?', 120000, 'tokens', 1000, 1e7, '90,000 × 4/3 = 120,000.'], ['How many words fit in a 200,000 token context window?', 150000, 'words', 1000, 1e7, '200,000 × 3/4 = 150,000.'],
    ['A chat of 20 turns, 200 tokens each. How many tokens does the model read for the last reply?', 4000, 'tokens', 50, 100000, 'It reads the whole conversation again: 20 × 200.'], ['At $3 per million tokens, how many cents does it cost to read 100,000 tokens?', 30, 'cents', 0.5, 2000, 'A tenth of a million tokens costs a tenth of $3.']] },

  /* ---------- Translate the jargon ---------- */
  { id: 'decode-launch', kind: 'decode', track: 'ai', title: 'The launch post', line: 'An invented company announces an invented model.', text: 'Our new [7B] [open-weights] model beats every rival on a popular [benchmark], runs [quantized] on a laptop, and has a [128k context window].', items: [
    ['with 7 billion adjustable numbers', 'that is version 7, second edition', 'trained on 7 billion web pages'], ['whose trained numbers anyone can download', 'that has no safety rules', 'whose training data is public'], ['set of test questions, which it may have seen before', 'panel of expert judges', 'list of paying customers'],
    ['with its numbers rounded to save memory', 'in small batches', 'with a quantum chip'], ['reading limit of about 96,000 words', 'memory of your last 128,000 chats', 'maximum of 128,000 users']] },
  { id: 'decode-agents', kind: 'decode', track: 'ai', title: 'The sales call', line: 'A salesperson explains a product that does not exist.', text: 'Our [agentic] platform uses [RAG] over your files, makes [tool calls] through an [API], keeps a [human in the loop], and has [guardrails] against [prompt injection].', items: [
    ['works in a loop, choosing its own next step', 'run by a travel agency', 'faster than normal'], ['search, then answer from what was found', 'colour coding', 'a stronger encryption'], ['requests to run other programs', 'phone calls to support', 'repairs to itself'], ['agreed way for programs to ask each other for things', 'private cable', 'kind of AI model'],
    ['person who approves the important steps', 'customer on hold', 'staff member who trains the model daily'], ['rules and filters that block some actions', 'physical locks', 'a promise that it cannot fail'], ['hidden instructions planted in what it reads', 'typing too quickly', 'viruses in the graphics card']] },
  { id: 'decode-hardware', kind: 'decode', track: 'hw', title: 'The forum answer', line: 'You asked if your computer can run a model. Someone replied.', text: 'You are [VRAM] bound. Try a [4-bit quant], [offload] some layers to the CPU, and expect low [throughput] but fine [latency]. The [inference] itself is not [compute bound].', items: [
    ['short of memory on the graphics card', 'tied to one brand', 'limited by your internet'], ['copy stored with 4 bits per number', 'fourth attempt', 'version with 4 layers'], ['move', 'delete', 'sell'], ['output per second', 'accuracy', 'electricity use'], ['delay before it starts', 'number of errors', 'screen quality'], ['running of the model', 'training of the model', 'guesswork'], ['held back by arithmetic speed', 'illegal', 'required to use a computer']] },

  /* ---------- What went wrong? ---------- */
  { id: 'fix-slow', kind: 'fix', track: 'sw', title: 'The crawling laptop', line: 'Everything freezes. Work out why.', story: 'Your laptop was fine this morning. Now every click takes seconds. You have 40 browser tabs, a video call and a photo editor open.', steps: [
    { see: 'You open the activity monitor. Processor: 18% busy. Memory: 15.8 of 16 GB used. Disk: constantly active. What is the problem?', options: [['It has run out of RAM', true, 'With memory full, the system moves pieces out to disk and back. Disk is thousands of times slower than RAM.'], ['The processor is too weak', false, 'It is mostly idle at 18%. It is waiting for something.'], ['The disk is too small', false, 'The disk is busy, not full. Ask why it is busy.']] },
    { see: 'What helps right now?', options: [['Close the programs using the most memory', true, 'The system stops shuffling data to disk, and speed returns at once.'], ['Delete old files', false, 'That frees disk space, not working memory.'], ['Turn the screen brightness down', false, 'That saves battery and changes nothing here.']] },
    { see: 'It happens every week. What would fix it for good?', options: [['More RAM, or fewer things open at once', true, 'The set of things you use at once must fit in memory.'], ['A faster processor', false, 'It would wait for the disk just as long.'], ['A larger disk', false, 'It was never full.']] }] },
  { id: 'fix-cuda', kind: 'fix', track: 'sw', title: 'Out of memory', line: 'The most common error in AI, taken apart.', story: 'You load a 13 billion parameter model on a graphics card with 24 GB. The program stops with “CUDA out of memory”.', steps: [
    { see: 'The model is stored at 16 bits per parameter. How much space do the weights need?', options: [['26 GB', true, '13 billion × 2 bytes. It cannot fit in 24 GB.'], ['13 GB', false, 'That would be one byte each. 16 bits is two bytes.'], ['208 GB', false, 'That counts bits as bytes. Divide by 8.']] },
    { see: 'Which change makes it fit, with the least effort?', options: [['Load it at 8 bits per parameter', true, '13 GB, with room left for the conversation. Quality usually drops very little.'], ['Buy more system RAM', false, 'The error is about the card’s own memory.'], ['Reinstall Python', false, 'The software is working. It told you the truth.']] },
    { see: 'It loads. After a very long chat it runs out of memory again. Why?', options: [['The running notes on the conversation (the KV cache) grow with every token', true, 'The model stores keys and values for each past token, so long chats need more memory.'], ['The model is learning and getting bigger', false, 'The weights are fixed while you use it.'], ['The card is wearing out', false, 'Memory does not shrink with use.']] }] },
  { id: 'fix-prompt', kind: 'fix', track: 'ai', title: 'The useless reply', line: 'Rescue a prompt in three moves.', story: 'You type: “Write something about our new opening hours.” You get 400 words of cheerful filler with the wrong hours.', steps: [
    { see: 'Why are the hours wrong?', options: [['You never gave them, so it filled the gap', true, 'It cannot know a fact you did not supply. It produced likely-looking hours.'], ['The model is broken', false, 'It did what it does: continue with something plausible.'], ['You were not polite enough', false, 'Politeness does not add missing facts.']] },
    { see: 'Which rewrite removes the most guesswork?', options: [['“Two sentences for the shop door. We now open 9 to 6, Monday to Saturday, from 3 March.”', true, 'It fixes the length, the place and the facts.'], ['“Write something REALLY GOOD about our new opening hours.”', false, 'The model still has to guess everything that matters.'], ['“You are a world-class copywriter. Write about our hours.”', false, 'A role can shift the style. The hours are still missing.']] },
    { see: 'It is right but stiff. What is the best next message?', options: [['Paste a notice you like and say “match this tone”', true, 'An example shows what a description struggles to say.'], ['“Be better.”', false, 'Better in which way? It must guess again.'], ['Start over with the same prompt', false, 'You would be rolling the same dice.']] }] },
  { id: 'fix-rag', kind: 'fix', track: 'ai', title: 'The wrong policy', line: 'A help bot gives an outdated answer. Find the weak link.', story: 'A shop’s help bot searches the company’s pages and then answers. A customer is told that refunds take 30 days. The real policy, changed last month, says 14.', steps: [
    { see: 'What do you look at first?', options: [['The passages the search handed to the model', true, 'This splits the problem in two: was the right page found, or was it found and ignored?'], ['The model’s temperature', false, 'Randomness does not turn 14 into 30.'], ['The number of parameters', false, 'A bigger model would read the same wrong page.']] },
    { see: 'The search returned last year’s policy. The new page is on the website. Why was it missed?', options: [['The search index was not rebuilt after the change', true, 'The bot searches a stored copy. New pages must be added to it.'], ['The model refused to read it', false, 'It never saw it.'], ['The page is too short', false, 'Short pages can be found perfectly well.']] },
    { see: 'What stops this from happening again?', options: [['Rebuild on every change, remove old pages, and show the source and date', true, 'Fresh index, no stale copy to find, and readers can check.'], ['Tell the model “always be accurate”', false, 'It was accurate about the page it was given.'], ['Fine-tune the model on the policy', false, 'Then every change would need more training. Search exists to avoid that.']] }] },
  { id: 'fix-loss', kind: 'fix', track: 'opt', title: 'The exploding loss', line: 'A training run goes wrong twice.', story: 'You train a small network. The loss reads 2.3, then 8.1, then 410, then NaN.', steps: [
    { see: 'What is the likeliest cause?', options: [['The learning rate is too large', true, 'Each step overshoots by more than the last, until numbers overflow.'], ['Too little data', false, 'That causes overfitting. The loss would not blow up in four steps.'], ['The network is too small', false, 'Then the loss would level off too high, not explode.']] },
    { see: 'You make it ten times smaller. Training loss falls nicely to 0.02, but loss on new data climbs from 0.4 to 0.9. What now?', options: [['It is overfitting: stop earlier or regularize', true, 'The gap between seen and unseen data is the sign.'], ['It is underfitting: train longer', false, 'Training loss is already tiny.'], ['The learning rate is still too large', false, 'Training is stable now.']] },
    { see: 'How do you report the final result honestly?', options: [['Score it once on a test set you have not used for any decision', true, 'Data you used for choices is no longer unseen.'], ['Report the training loss', false, 'It says how well it memorized.'], ['Report the best of all your validation runs', false, 'Picking the best of many is partly picking luck.']] }] },

  { id: 'gates', kind: 'gates', track: 'hw', title: 'Three gates', line: 'Two inputs, three gates, five tables to match.' },
  { id: 'bits', kind: 'bits', track: 'hw', title: 'Eight switches', line: 'Six numbers in 90 seconds.' },
]

const trackOf = (lesson?: string) => (lesson ? byId[lesson]?.track : undefined)
const DECKS: MatchGame[] = TRACKS.map((t) => ({ t, ids: GLOSSARY.filter((g) => trackOf(g.lesson) === t.id).map((g) => g.id) }))
  .filter((d) => d.ids.length >= 6)
  .map(({ t, ids }) => ({ id: 'match-' + t.id, kind: 'match', track: t.id, title: t.title, line: `Six of ${ids.length} words, dealt fresh each time.`, ids }))

export const GAMES: Game[] = [...SETS, ...DECKS]
export const gameById = Object.fromEntries(GAMES.map((g) => [g.id, g])) as Record<string, Game>
/** The same game for everyone on a given day. */
export const gameOfDay = (day: string) => GAMES[[...day].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7) % GAMES.length]

/** Forgiving comparison for typed answers: case, spaces, hyphens and accents do not matter. */
export const plainWord = (s: string) => s.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]/g, '')
