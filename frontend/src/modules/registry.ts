import type { Label } from '../components/LabelBadge';

export interface PartInfo {
  number: number;
  roman: string;
  title: string;
}

export interface ModuleInfo {
  slug: string;
  chapter: number;
  title: string;
  label: Label;
  /** A short qualifier shown beside the badge. */
  labelNote?: string;
  description: string;
  part: number;
}

/** The six parts of the book. */
export const PARTS: PartInfo[] = [
  { number: 1, roman: 'I', title: 'Time and Creation' },
  { number: 2, roman: 'II', title: 'Infinity, Unity and the Nature of God' },
  { number: 3, roman: 'III', title: 'Light, Order and the Structure of the World' },
  { number: 4, roman: 'IV', title: 'Numbers, Prophecy and the Limits of Knowing' },
  { number: 5, roman: 'V', title: 'Human Choice, Ethics and the Parables' },
  { number: 6, roman: 'VI', title: 'Growth, Life and the End of All Things' },
];

/** The twelve interactive models, in chapter order. */
export const MODULES: ModuleInfo[] = [
  {
    slug: 'six-days',
    chapter: 1,
    title: 'Six Days and Thirteen Billion Years',
    label: 'Model',
    description:
      'Convert between the six creation days and cosmic time. See where the match holds and where it strains.',
    part: 1,
  },
  {
    slug: 'thousand-years',
    chapter: 2,
    title: 'A Thousand Years as One Day',
    label: 'Structure',
    description: 'Moving clocks run slow. Try the twin paradox and the clocks on GPS satellites.',
    part: 1,
  },
  {
    slug: 'lifespans',
    chapter: 5,
    title: 'The Lifespans of the Patriarchs',
    label: 'Model',
    description:
      'Fit a decay curve to the ages in Genesis, and see how much the numbers can and cannot tell us.',
    part: 1,
  },
  {
    slug: 'ark',
    chapter: 13,
    title: 'The Ark',
    label: 'Model',
    labelNote: 'Model for stability. The flood itself is not modelled.',
    description: 'Would a box of 300 by 50 by 30 cubits stay upright? Hydrostatics gives a clear answer.',
    part: 3,
  },
  {
    slug: 'fine-tuning',
    chapter: 14,
    title: 'Fine-Tuning and Bayes',
    label: 'Model',
    description: 'Chance, design or multiverse. Watch the priors and the wording decide the answer.',
    part: 3,
  },
  {
    slug: 'numbers',
    chapter: 16,
    title: 'The Numbers of Scripture',
    label: 'Structure',
    labelNote: 'With a numerology warning.',
    description: 'Why 153 and 666 look special, and why so many other numbers do too.',
    part: 4,
  },
  {
    slug: 'prophecy',
    chapter: 17,
    title: 'Prophecy and Probability',
    label: 'Model',
    description: 'Weigh evidence in decibans, and test what independence really requires.',
    part: 4,
  },
  {
    slug: 'bible-code',
    chapter: 18,
    title: 'The Bible Code Test',
    label: 'Model',
    labelNote: 'A testable claim that failed testing.',
    description: 'Search for hidden words in Genesis, then in Moby-Dick, and compare the counts.',
    part: 4,
  },
  {
    slug: 'forgiveness',
    chapter: 22,
    title: 'Forgiveness Wins',
    label: 'Model',
    description: "A tournament of strategies in the repeated prisoner's dilemma, where mistakes happen.",
    part: 5,
  },
  {
    slug: 'parables',
    chapter: 23,
    title: 'The Parables, Counted',
    label: 'Model',
    labelNote: 'Model for the talents and the Matthew effect. Structure for the rest.',
    description: 'Compound growth, rich-get-richer networks, one sheep in a hundred, two small coins.',
    part: 5,
  },
  {
    slug: 'mustard-seed',
    chapter: 25,
    title: 'The Mustard Seed',
    label: 'Model',
    description: 'Doubling, limits to growth, and how soon everyone shares a common ancestor.',
    part: 6,
  },
  {
    slug: 'doomsday',
    chapter: 26,
    title: 'The Doomsday Argument',
    label: 'Structure',
    description: 'How long will something last, given only how long it has lasted so far?',
    part: 6,
  },
];

export function findModule(slug: string): ModuleInfo | undefined {
  return MODULES.find((module) => module.slug === slug);
}
