// The written layer of each model: the idea at three depths, one picture
// retold from the book, the hard words, the guided tour, and the line that
// hands the reader on to the next model.
//
// Nothing here is a result. Every number a reader sees is computed by the
// model on the page. These words only say what to look at.

type Patch = Record<string, number | string | boolean>;

export interface Beat {
  /** The title of the section to bring into view. */
  section: string;
  /** One or two plain sentences. */
  say: string;
  /** Settings applied at once, before the move. */
  from?: Patch;
  /** Settings the tour moves to. Numbers glide there. */
  set?: Patch;
  /** Go straight to the new settings. Used where each step starts a long simulation. */
  jump?: boolean;
}

export interface Story {
  sentence: string;
  minute: string;
  /** Text with formulas in TeX: $...$ in the line, $$...$$ on a line of their own. */
  maths: string;
  /** A picture retold from the book, with the heading it sits under there. */
  picture: { heading: string; text: string };
  glossary: [term: string, meaning: string][];
  /** Shown at the foot of the page, above the way to the next model. */
  bridge: string;
}

export const STORIES: Record<string, Story> = {
  'six-days': {
    sentence: 'Six days and billions of years can both be true if they are read on two different clocks.',
    minute:
      'Physics has known for more than a century that two perfect clocks can disagree. Each one measures time along its own path. This model treats the six days of Genesis and the measured age of the universe as two readings of one history. It then asks what rule would turn one into the other. The author’s rule is simple: each day covers twice as much cosmic time as the day before. The page lets you test that rule against dated events, and it shows where the rule strains.',
    maths:
      "With cosmic age $A$, six days and a ratio $r$ between one day and the next, day one lasts $$T_0 = \\frac{A\\,(r - 1)}{r^6 - 1}$$ and day $k$ lasts $T_0\\,r^{k-1}$. Divine time $t_G$ maps to cosmic time $$t_S = T_0\\,\\frac{r^{t_G} - 1}{r - 1}.$$ The author’s model sets $r = 2$. The single Lorentz factor is the ratio of $A$ to six days.",
    picture: {
      heading: 'Why the days are not equal',
      text: 'The book compares the days to octaves on a piano. Each octave is the same width under your fingers, yet the pitch doubles every time. Equal steps on one scale are doublings on the other.',
    },
    glossary: [
      ['Lorentz factor', 'The number that says how much slower one clock runs than another.'],
      ['Cosmic time', 'Time measured by the expansion of the universe, counted in years from its beginning.'],
      ['Ratio r', 'How many times longer each day is than the one before it. The author uses 2.'],
    ],
    bridge: 'You have seen two clocks disagree. Next: how fast would you have to travel for a thousand years to pass in one day?',
  },
  'thousand-years': {
    sentence: 'A moving clock runs slow, so one day on one clock can be a thousand years on another.',
    minute:
      'Time is what a clock measures, and clocks that travel differently do not stay together. A twin who flies away and back at high speed comes home younger. Nothing is broken. Each clock is right about its own path. This model reads the verse about a thousand years and one day as a ratio between two clocks, and works out the speed that would give that ratio. It also shows the same effect at work in the satellites that guide your phone. The verse is not physics. The shape of the idea is shared.',
    maths:
      "For a speed $v$, with $\\beta = v / c$, the Lorentz factor is $$\\gamma = \\frac{1}{\\sqrt{1 - \\beta^2}}.$$ A twin who stays at home for $T$ years meets a traveller who has aged $T / \\gamma$. The verse, read as a ratio, asks for $\\gamma$ equal to the number of days in a thousand years.",
    picture: {
      heading: 'The light clock',
      text: 'The book builds a clock from two mirrors and a pulse of light. On a fast train the light must travel a longer, slanted path, so each tick takes longer when it is seen from the platform.',
    },
    glossary: [
      ['c', 'The speed of light. Nothing with mass can reach it.'],
      ['Lorentz factor', 'How many times slower a moving clock runs. It grows without limit as the speed nears c.'],
      ['Proper time', 'The time a clock measures along its own path.'],
    ],
    bridge: 'Clocks can stretch. Next: a curve hidden in the long lives of Genesis.',
  },
  lifespans: {
    sentence: 'The ages in Genesis fall along a curve that levels off, and the page tests how well that curve really fits.',
    minute:
      'Genesis gives an age at death for each man from Adam to Moses. Before the flood the ages stay high. After it they fall, fast at first and then slowly, like a cup of tea cooling toward the temperature of the room. The model fits that curve and asks where it levels off. Genesis 6:3 names 120 years, so the page sets the fitted floor beside it, with its uncertainty. It also shows a rival description, a staircase, so that you can compare the two.',
    maths:
      "The main fit is a plateau before the flood, then $$L(g) = L_\\infty + A\\,e^{-k g}$$ from Shem ($g = 0$) to Moses. Fits are by least squares. They are compared by $R^2$, by RMSE and by $$\\mathrm{AIC} = n \\ln\\frac{\\mathrm{RSS}}{n} + 2p,$$ where $p$ is the number of fitted parameters.",
    picture: {
      heading: 'A cooling cup of tea',
      text: 'The book’s picture is a cup of tea left on a table. Each minute it loses the same fraction of the gap between itself and the room. That one rule gives the whole curve.',
    },
    glossary: [
      ['Least squares', 'Choosing the curve that makes the squared gaps between curve and data as small as possible.'],
      ['Floor', 'The age the curve settles toward and never goes below.'],
      ['AIC', 'A score for comparing fits. It rewards closeness and charges for every extra adjustable number.'],
      ['95 per cent band', 'A range around a fitted value that shows how uncertain it is.'],
    ],
    bridge: 'From time to the physical world. Next: would a boat with the measurements of the Ark stay upright?',
  },
  ark: {
    sentence: 'A box with the proportions of the Ark can be tested for stability like any ship, and the test says nothing about the flood itself.',
    minute:
      'Genesis gives three numbers for the Ark: its length, its breadth and its height. That is enough to ask an engineer’s question. Would a box of that shape stay upright in the water? Two points decide it: where the weight sits, and where the water pushes back. The page computes both, tilts the hull to any angle, and shows how hard the water pushes it back. It also compares the Ark with other shapes. Only stability is modelled. Strength, waves and the flood itself are not.',
    maths:
      "For a box hull of breadth $B$ and draft $T$: $$\\mathit{KB} = \\frac{T}{2}, \\qquad \\mathit{BM} = \\frac{B^2}{12\\,T},$$ $$\\mathit{KM} = \\mathit{KB} + \\mathit{BM}, \\qquad \\mathit{GM} = \\mathit{KM} - \\mathit{KG}.$$ A positive $\\mathit{GM}$ means the hull rights itself from small angles. At large angles the righting arm $\\mathit{GZ}$ is found from the exact shape of the part of the section that is under water.",
    picture: {
      heading: 'Why things float upright',
      text: 'The book starts with a plank in a bath. Laid flat, it floats calmly. Stood on its edge, it flops over. Both obey Archimedes. The difference is where the weight and the push of the water meet.',
    },
    glossary: [
      ['Cubit', 'An ancient length, from elbow to fingertip. Its exact size varied, so the page lets you choose.'],
      ['Draft', 'How deep the hull sits in the water.'],
      ['GM', 'Metacentric height. The margin of safety against rolling over. Positive means stable.'],
      ['GZ', 'The righting arm. How hard the water pushes a tilted hull back upright.'],
    ],
    bridge: 'A boat is one thing. Next, the whole universe: is it fit for life by chance, by design, or as one of many?',
  },
  'fine-tuning': {
    sentence: 'Bayes’ rule can weigh chance, design and many universes fairly, and the answer depends on where you start and on how the evidence is worded.',
    minute:
      'Physics has a handful of constants that, changed a little, would leave a universe without stars or chemistry. People explain this in three ways: luck, a designer, or a vast number of universes. Bayes’ rule is a fair referee. It asks how likely the evidence is under each idea, and how plausible each idea was to begin with. The page lets you set both. It also shows a trap. Saying that some universe has life and saying that this universe has life lead to different answers.',
    maths:
      "With priors $P(C)$, $P(D)$, $P(M)$ and a life-permitting fraction $f$: $P(E \\mid C) = f$, $P(E \\mid D)$ is an input, and $$P(E \\mid M) = 1 - (1 - f)^N$$ for the wording \"some universe has life\", or $f$ for \"this universe has life\". The posterior of each idea is its prior times its likelihood, divided by the sum over all three: $$P(H_i \\mid E) = \\frac{P(H_i)\\,P(E \\mid H_i)}{\\sum_j P(H_j)\\,P(E \\mid H_j)}.$$",
    picture: {
      heading: 'Turning the dials',
      text: 'The book pictures the universe as a machine with a panel of dials, one for each constant. Turn one dial a little, leave the rest alone, and ask what would change.',
    },
    glossary: [
      ['Prior', 'How plausible you find an idea before looking at the evidence.'],
      ['Posterior', 'How plausible it is after the evidence has been weighed.'],
      ['Likelihood', 'How expected the evidence would be if the idea were true.'],
      ['Multiverse', 'The idea that our universe is one of very many, with different constants in each.'],
    ],
    bridge: 'Probability can weigh ideas. Next: can it tell a meaningful number from a lucky one?',
  },
  numbers: {
    sentence: 'Almost every number is special in some way, so finding a special number in Scripture proves very little.',
    minute:
      'John 21 counts 153 fish, and 153 has charming properties. It is tempting to see a message. The honest step is to ask how many other numbers would have looked just as special. The page tests any number against a fixed list of properties, then counts how common such numbers are. It adds two classic lessons: how few people it takes for two to share a birthday, and how often a very rare event should happen to each of us. Numbers carry meaning in the text of the Bible. This model is a warning against reading in more.',
    maths:
      "The $n$-th triangular number is $$T_n = \\frac{n\\,(n + 1)}{2}.$$ The chance that at least two of $k$ people share a birthday is $$1 - \\prod_{i=0}^{k-1} \\frac{365 - i}{365}.$$ A rare event with chance $p$, given $N$ independent chances, happens at least once with probability $1 - (1 - p)^N$.",
    picture: {
      heading: 'The curious case of 153',
      text: 'The book lays 153 coins out as a triangle, with one at the top and seventeen in the bottom row. Then it asks the sobering question: how cheap are such properties?',
    },
    glossary: [
      ['Triangular number', 'A number of dots that can be stacked into a triangle: 1, 3, 6, 10 and so on.'],
      ['Numerology', 'Treating numerical coincidences as secret messages. This page is a warning against it.'],
      ['Law of truly large numbers', 'With enough chances, even a very unlikely thing is expected to happen.'],
    ],
    bridge: 'Coincidences are cheap. Next: how much should a fulfilled prophecy count?',
  },
  prophecy: {
    sentence: 'Bayes’ rule lets a believer and a sceptic say exactly where they differ about a fulfilled prophecy.',
    minute:
      'A prediction that comes true is evidence. How much evidence depends on two questions. How likely was the match if the prediction was truly foreseen? And how likely was it anyway? The ratio of the two is the weight of the evidence. The page lets you set those numbers for each passage and watch your belief move. It then shows two ways in which popular arguments go wrong: treating linked events as unrelated, and forgetting how many passages were searched for a match. All the numbers are yours to set. None of them is measured.',
    maths:
      "In odds form: $$\\text{posterior odds} = \\text{prior odds} \\times \\mathrm{LR},$$ $$\\mathrm{LR} = \\frac{P(E \\mid H)}{P(E \\mid \\lnot H)}.$$ The weight of evidence is $10 \\log_{10} \\mathrm{LR}$ decibans, and weights from independent evidence add. For $k$ events with pairwise correlation $\\rho$, the effective number of independent events is $$k_{\\text{eff}} = \\frac{k}{1 + (k - 1)\\,\\rho}.$$",
    picture: {
      heading: 'The detective’s notebook',
      text: 'The book pictures a detective with a notebook. She begins with a first estimate for each suspect. Each clue is weighed by asking how expected it would be if that suspect were guilty, and how expected if not.',
    },
    glossary: [
      ['Odds', 'A chance written as a ratio of for to against. Even odds is one to one.'],
      ['Likelihood ratio', 'How much more expected the evidence is if the claim is true than if it is false.'],
      ['Deciban', 'A unit for the weight of evidence. Ten decibans multiply the odds by ten.'],
      ['Cromwell’s rule', 'Never start at exactly zero or exactly one. Such a belief cannot move.'],
    ],
    bridge: 'Evidence can be weighed. Next, a famous claim that was put on the scales: hidden words in Genesis.',
  },
  'bible-code': {
    sentence: 'Hidden words can be found in Genesis at equal letter skips. They can be found the same way in a novel and in a shuffled text.',
    minute:
      'Write a book as one long string of letters. Pick a start and a step, and read every letter at that step. Sometimes a word appears. In the 1990s it was claimed that Genesis hides meaningful words in this way. The claim can be tested, which is to its credit. The page searches the same words in three texts of the same length: Genesis, a novel, and Genesis with its letters shuffled. It also computes how many hits chance alone predicts. When there are millions of places to look, finding a word is expected.',
    maths:
      "An equidistant letter sequence is a word read at positions $s,\\ s + d,\\ s + 2d$ and so on. The number of hits expected by chance is $$\\sum_{d} N_d \\prod_{j=1}^{m} f_j,$$ where $N_d$ is the number of start positions for skip $d$ and $f_j$ is the frequency of the $j$-th of the $m$ letters of the word. It is counted once for each reading direction.",
    picture: {
      heading: 'The Texas sharpshooter',
      text: 'The book tells of a man who fires at the side of a barn, then paints a target around the holes. He looks like a perfect shot. Choosing what to look for after you have looked is the same trick.',
    },
    glossary: [
      ['ELS', 'Equidistant letter sequence. A word spelled by taking every d-th letter of a text.'],
      ['Skip', 'The step between letters. A skip of 2 takes every second letter.'],
      ['Control text', 'A text with no claim attached, searched in the same way for comparison.'],
      ['Multiple comparisons', 'The more places you look, the more chance hits you will find.'],
    ],
    bridge: 'From what we can know to how we should live. Next: does it pay to forgive?',
  },
  forgiveness: {
    sentence: 'When people sometimes make mistakes, strategies that forgive do better than strategies that never do.',
    minute:
      'Two players meet again and again. Each time, each can cooperate or cheat. Cheating pays today and poisons tomorrow. In a world with no mistakes, strict repayment works well. Real life has noise: a message misread, a promise broken by accident. Then strict players fall into endless feuds, and a player who forgives some slights can break the cycle. The page runs the tournament, lets the winners multiply, and shows who is left. It also shows the limit: forgiving everything invites abuse.',
    maths:
      "Payoffs per round are $T > R > P > S$ with $2R > T + S$. Each intended move is flipped with probability $\\varepsilon$. Generous tit for tat forgives a defection with probability $$q = \\min\\!\\left(1 - \\frac{T - R}{R - S},\\ \\frac{R - P}{T - P}\\right).$$ Population shares follow the replicator rule $$x_i(t + 1) = x_i(t)\\,\\frac{(M x)_i}{x^{\\mathsf{T}} M x}.$$",
    picture: {
      heading: 'The trouble with noise',
      text: 'The book’s example is a friend who forgets your birthday because their child was ill. If each of you repays the slight, the feud never ends. Someone has to let one go.',
    },
    glossary: [
      ['Prisoner’s dilemma', 'A game in which each player gains by cheating, yet both do better if both cooperate.'],
      ['Tit for tat', 'Start kindly, then do whatever the other player did last time.'],
      ['Noise', 'Mistakes. A move that comes out different from what the player meant.'],
      ['Generous tit for tat', 'Tit for tat that forgives some of the other player’s defections.'],
    ],
    bridge: 'Forgiveness, counted. Next, the parables counted: talents, a lost sheep and two small coins.',
  },
  parables: {
    sentence: 'The parables change their meaning with the unit you count in: coins or shares, totals or rates.',
    minute:
      'Four stories, four small pieces of arithmetic. The servants with five talents and with two both doubled them: different amounts, the same rate. The words "unto every one that hath shall be given" name a pattern found in real networks, where the well connected attract more connections. One lost sheep in a hundred sounds small until small losses repeat. And the two coins of the widow are tiny as an amount and everything as a share. The page computes each one. The models describe the arithmetic of the stories. They do not rank the people in them.',
    maths:
      "Compound growth: $x\\,(1 + r)^n$. Preferential attachment: each new node links to $m$ existing nodes with probability proportional to their degree, which gives a limiting share of nodes with degree $k$ of $$\\frac{2m\\,(m + 1)}{k\\,(k + 1)(k + 2)}.$$ Inequality is measured by the Gini coefficient. Relative giving is the gift divided by the wealth of the giver.",
    picture: {
      heading: 'One in a hundred',
      text: 'The book pictures a bucket that loses one per cent of what is left each day. After a week it still looks full. Keep going and it is half empty. Small losses repeat.',
    },
    glossary: [
      ['Talent', 'A large weight of silver in the ancient world. Here, simply a unit of money.'],
      ['Matthew effect', 'Those who already have more tend to receive more. Named after Matthew 25:29.'],
      ['Preferential attachment', 'Newcomers link to those who already have many links.'],
      ['Gini coefficient', 'A measure of inequality. Zero when all are equal, near one when one holds everything.'],
    ],
    bridge: 'Small things add up. Next: how something as small as a mustard seed becomes vast.',
  },
  'mustard-seed': {
    sentence: 'Doubling makes small things huge very quickly, and every real thing that doubles meets a limit.',
    minute:
      'A mustard seed, a pinch of leaven, descendants like the stars: Scripture often speaks of small beginnings. The mathematics of doubling explains the surprise. Fold a sheet of paper a few dozen times and the stack would reach the Moon. Yet dough stops rising when the food runs out, so real growth bends into an S-shaped curve. Run doubling backwards through parents and grandparents, and family trees must overlap, which means that all of us share ancestors surprisingly recently. Shared ancestors are not the same as shared genes, and the page says so.',
    maths:
      "Exponential growth: $$N(t) = N_0\\,2^{\\,t / T_d}.$$ Logistic growth (Verhulst): $$N(t) = \\frac{K}{1 + \\left(\\frac{K}{N_0} - 1\\right) e^{-r t}},$$ which levels off at the carrying capacity $K$. A sheet of thickness $h$ folded $k$ times is $h\\,2^k$ thick. Going back $k$ generations there are $2^k$ slots for ancestors, so in a finite population they must repeat.",
    picture: {
      heading: 'The leaven and the bowl',
      text: 'The book follows the yeast in the dough. At first little seems to happen. Then it rises all at once. Then it stops, because the bowl and the flour are finite.',
    },
    glossary: [
      ['Exponential growth', 'Growth by a fixed multiple in each step, such as doubling.'],
      ['Carrying capacity', 'The largest size the surroundings can support.'],
      ['Logistic curve', 'The S-shaped curve of growth that starts by doubling and then levels off.'],
      ['Pedigree collapse', 'The same ancestor filling more than one slot in a family tree.'],
    ],
    bridge: 'Things grow. Last of all: how long do things last?',
  },
  doomsday: {
    sentence: 'If you meet something at a random moment of its life, how long it has lasted tells you roughly how long it has left.',
    minute:
      'You are probably not seeing anything at its very beginning or at its very end. From that one modest idea the astrophysicist Richard Gott drew a rule: a thing that has lasted a certain time will probably last between a fraction and a multiple of that time again. The page computes the range for anything you enter, and then checks the rule by simulation. It works when you truly arrive at a random moment. It fails when you do not. Applied to the human race it is called the Doomsday argument, and it is disputed. The page sets out the main objections.',
    maths:
      "If the fraction $r$ of the lifetime that has already passed is uniform on $(0, 1)$, then with confidence $c$ it lies between $\\frac{1 - c}{2}$ and $\\frac{1 + c}{2}$. That gives $$t_{\\text{past}}\\,\\frac{1 - c}{1 + c} \\;<\\; t_{\\text{future}} \\;<\\; t_{\\text{past}}\\,\\frac{1 + c}{1 - c}.$$",
    picture: {
      heading: 'Counting ourselves: the Doomsday argument',
      text: 'The book’s picture is two urns, one holding a few numbered balls and one holding very many. You draw a ball with a low number. Which urn did it more likely come from?',
    },
    glossary: [
      ['Confidence', 'How often the stated range should hold the truth, if the assumption is right.'],
      ['Copernican principle', 'The assumption that your place or your moment is not special.'],
      ['Coverage', 'How often the range really does hold the truth when it is tested.'],
    ],
    bridge: 'You have reached the last model. The six parts are always there to return to.',
  },
};

export const TOURS: Record<string, Beat[]> = {
  'six-days': [
    {
      section: 'Two clocks',
      set: { r: 2 },
      say: 'One history, two clocks. One counts six days. The other counts billions of years. Both can be right.',
    },
    {
      section: 'How long each day lasts',
      set: { r: 3.5 },
      say: 'Raise the ratio between one day and the next. The early days shrink and the last day swells.',
    },
    {
      section: 'Where it fits and where it strains',
      set: { r: 2 },
      say: 'Back to the author’s rule: each day twice as long as the one before. Now see where real events land. Some sit well. Some do not.',
    },
  ],
  'thousand-years': [
    {
      section: 'The twin paradox',
      set: { v: 0.5 },
      say: 'Two twins, two perfect clocks. At half the speed of light the traveller comes home only a little younger.',
    },
    {
      section: 'The twin paradox',
      set: { v: 0.9999 },
      say: 'Now add nines to the speed. The traveller’s clock almost stops while the years at home pile up.',
    },
    {
      section: 'The verse, read as a ratio',
      say: 'A thousand years as one day is a ratio between two clocks. The page works out the speed that gives it. It is a picture of the verse, not a claim about how God sees time.',
    },
  ],
  lifespans: [
    {
      section: 'The ages, generation by generation',
      set: { fit: 'A' },
      say: 'Each dot is the age of one man at his death. Try one smooth curve through all of them, and read what the page says about it.',
    },
    {
      section: 'The ages, generation by generation',
      set: { fit: 'B', floor: 'free' },
      say: 'Now the main fit: a flat stretch before the flood, then a curve that falls like a cooling cup of tea.',
    },
    {
      section: 'Is the floor 120 or 70?',
      set: { fit: 'B', floor: '120' },
      say: 'Where does the curve level off? Genesis 6:3 names 120 years. Here the fit is held to that floor, so you can judge it against the free one.',
    },
  ],
  ark: [
    {
      section: 'Will it stay upright?',
      from: { heel: 0 },
      set: { B: 50, heel: 35 },
      say: 'This is the hull seen from the front. A wave heels it over. The righting arm is how hard the water pushes it back.',
    },
    {
      section: 'Will it stay upright?',
      set: { B: 20, heel: 20 },
      say: 'Make the hull much narrower and watch the verdict. Breadth is what keeps a box upright.',
    },
    {
      section: 'Why these proportions?',
      set: { B: 50 },
      say: 'Back to the breadth in Genesis. The map shows every mix of proportions. Find where the Ark’s own shape sits.',
    },
  ],
  'fine-tuning': [
    {
      section: 'Three explanations, one rule',
      set: { w: 'some' },
      say: 'Three explanations for a universe with life: chance, design, many universes. Bayes’ rule weighs them. Start with the evidence worded as "some universe has life".',
    },
    {
      section: 'Three explanations, one rule',
      set: { w: 'this' },
      say: 'Now change only the wording, to "this universe has life". Nothing else moved. Look at the answer.',
    },
    {
      section: 'Three readers, two wordings',
      say: 'Three readers start from three different places. The rule treats each of them the same way. None of this settles the question, and the page says why.',
    },
  ],
  numbers: [
    {
      section: 'What is special about this number?',
      set: { n: 153 },
      jump: true,
      say: 'John 21 counts 153 fish. The page tests the number against a fixed list of properties.',
    },
    {
      section: 'The honesty step',
      say: 'Now the honest step. Count how many numbers in a range have at least one such property. See how common "special" is.',
    },
    {
      section: 'The birthday problem',
      from: { g: 2 },
      set: { g: 60 },
      say: 'Coincidences are cheap. Fill a room with people and watch how fast a shared birthday becomes likely.',
    },
  ],
  prophecy: [
    {
      section: 'Weighing the evidence',
      set: { lo: 0 },
      say: 'Start undecided, at even odds. Each passage is a piece of evidence with a weight. Weights add.',
    },
    {
      section: 'Are the predictions independent?',
      from: { rho: 0 },
      set: { rho: 0.8 },
      say: 'Multiplying small chances assumes that the events are unrelated. Raise the correlation and watch the tiny number grow.',
    },
    {
      section: "Cromwell's rule",
      say: 'One last rule. A reader who starts at exactly zero or exactly one can never move, whatever the evidence. Everyone else can.',
    },
  ],
  'bible-code': [
    {
      section: 'Search for hidden words',
      say: 'Pick a few words and look for them at equal letter skips in Genesis. The page counts every hit.',
    },
    {
      section: 'Search for hidden words',
      say: 'Now read across. The same words were searched in a novel and in a shuffled Genesis. Compare the counts with what chance predicts.',
    },
    {
      section: 'Why finding a word proves nothing',
      say: 'With millions of places to look, hits are certain. The real test is whether Genesis holds more than chance predicts.',
    },
  ],
  forgiveness: [
    {
      section: 'The tournament',
      set: { eps: 0 },
      jump: true,
      say: 'Four characters play each other again and again. First, a world with no mistakes at all.',
    },
    {
      section: 'The tournament',
      set: { eps: 0.1 },
      jump: true,
      say: 'Now let one move in ten go wrong. See what happens to the players who never forgive.',
    },
    {
      section: 'Over many generations',
      say: 'Let the winners multiply. Follow the lines to see which way of treating others spreads and which dies out.',
    },
  ],
  parables: [
    {
      section: 'The talents',
      set: { rate: 1, periods: 1 },
      say: 'Five talents became ten and two became four. Both servants doubled what they were given. The same rate, a different size.',
    },
    {
      section: 'The Matthew effect',
      say: 'Grow a network in which newcomers link to those who are already well connected. Watch how the links pile up on a few.',
    },
    {
      section: "The widow's mite",
      say: 'Two mites are tiny as an amount and everything as a share. Change the measure and the same gift tells a different story.',
    },
  ],
  'mustard-seed': [
    {
      section: 'Growth without limit, and with one',
      set: { scale: 'linear' },
      say: 'A seed that doubles and doubles. One curve never stops. The other meets the edge of its bowl and levels off.',
    },
    {
      section: 'Folding paper to the Moon',
      from: { k: 0 },
      set: { k: 42 },
      say: 'Fold a sheet of paper again and again. Each fold doubles it. Watch the stack climb.',
    },
    {
      section: 'The ancestor of everyone',
      say: 'Run doubling backwards: two parents, four grandparents. Family trees must soon overlap, so everyone shares ancestors sooner than you would guess.',
    },
  ],
  doomsday: [
    {
      section: 'How long will it last?',
      set: { c: 0.5 },
      say: 'You meet something at a random moment of its life. With modest confidence, the range for its future is narrow.',
    },
    {
      section: 'How long will it last?',
      set: { c: 0.95 },
      say: 'Ask for more confidence and the range stretches wide. The argument buys certainty with vagueness.',
    },
    {
      section: 'Does it work?',
      from: { w: 1 },
      set: { w: 0.3 },
      say: 'The argument assumes that you arrive at a random moment. Break that assumption and watch how often it holds.',
    },
  ],
};
