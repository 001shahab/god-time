import type { Label } from '../components/LabelBadge';

export interface PartInfo {
  number: number;
  roman: string;
  title: string;
  /** One plain sentence about what this part asks. */
  blurb: string;
}

export interface ModuleInfo {
  slug: string;
  title: string;
  /** The question this model explores, in everyday words. */
  question: string;
  label: Label;
  /** A short qualifier shown beside the badge. */
  labelNote?: string;
  description: string;
  part: number;
}

/** The six parts of the book. */
export const PARTS: PartInfo[] = [
  {
    number: 1,
    roman: 'I',
    title: 'Time and Creation',
    blurb: 'How long is a day? Three models about time, from the first light to the long lives of Genesis.',
  },
  {
    number: 2,
    roman: 'II',
    title: 'Infinity, Unity and the Nature of God',
    blurb: 'The ideas of this part are best met on the page.',
  },
  {
    number: 3,
    roman: 'III',
    title: 'Light, Order and the Structure of the World',
    blurb: 'A great boat that must not capsize, and a universe that allows life. What can physics and probability say?',
  },
  {
    number: 4,
    roman: 'IV',
    title: 'Numbers, Prophecy and the Limits of Knowing',
    blurb: 'Special numbers, fulfilled predictions and hidden codes. Three tests of what coincidence can do.',
  },
  {
    number: 5,
    roman: 'V',
    title: 'Human Choice, Ethics and the Parables',
    blurb: 'What happens when the teachings on forgiveness, talents and giving are turned into numbers?',
  },
  {
    number: 6,
    roman: 'VI',
    title: 'Growth, Life and the End of All Things',
    blurb: 'How small things grow large, how closely we are all related, and how long anything lasts.',
  },
];

/** The twelve interactive models, in the order of the book. */
export const MODULES: ModuleInfo[] = [
  {
    slug: 'six-days',
    title: 'Six Days and Thirteen Billion Years',
    question: 'Can six days hold billions of years?',
    label: 'Model',
    description:
      'Slide through the six days of creation and watch cosmic time unfold beside them. See where the match holds and where it strains.',
    part: 1,
  },
  {
    slug: 'thousand-years',
    title: 'A Thousand Years as One Day',
    question: 'Can one day be a thousand years?',
    label: 'Structure',
    description: 'Clocks that move fast run slow. Send a twin on a journey and see how far the two ages drift apart.',
    part: 1,
  },
  {
    slug: 'lifespans',
    title: 'The Lifespans of the Patriarchs',
    question: 'Why do the ages in Genesis fall so smoothly?',
    label: 'Model',
    description:
      'After the flood the ages fall along a smooth curve. See how well it fits, and what that can and cannot tell us.',
    part: 1,
  },
  {
    slug: 'ark',
    title: 'The Ark',
    question: 'Would the Ark stay upright?',
    label: 'Model',
    labelNote: 'Model for stability. The flood itself is not modelled.',
    description: 'A box of 300 by 50 by 30 cubits, set afloat. Tilt it and see whether it rights itself.',
    part: 3,
  },
  {
    slug: 'fine-tuning',
    title: 'Fine-Tuning and Bayes',
    question: 'Chance, design, or many universes?',
    label: 'Model',
    description: 'Start from your own beliefs and follow the evidence. See how much the answer depends on where you start.',
    part: 3,
  },
  {
    slug: 'numbers',
    title: 'The Numbers of Scripture',
    question: 'What makes a number special?',
    label: 'Structure',
    labelNote: 'With a numerology warning.',
    description: 'Why 153 and 666 look special, and why so many other numbers do too.',
    part: 4,
  },
  {
    slug: 'prophecy',
    title: 'Prophecy and Probability',
    question: 'How much does a fulfilled prophecy weigh?',
    label: 'Model',
    description: 'Put passages on a scale and weigh them as evidence. See what makes the scale tip, and what does not.',
    part: 4,
  },
  {
    slug: 'bible-code',
    title: 'The Bible Code Test',
    question: 'Are there hidden words in Genesis?',
    label: 'Model',
    labelNote: 'A testable claim that failed testing.',
    description: 'Search Genesis for hidden words. Then search Moby-Dick the same way, and compare.',
    part: 4,
  },
  {
    slug: 'forgiveness',
    title: 'Forgiveness Wins',
    question: 'Does it pay to forgive?',
    label: 'Model',
    description:
      'Let ways of living play each other thousands of times, mistakes included, and see which one does best.',
    part: 5,
  },
  {
    slug: 'parables',
    title: 'The Parables, Counted',
    question: 'What do the parables add up to?',
    label: 'Model',
    labelNote: 'Model for the talents and the Matthew effect. Structure for the rest.',
    description: "The talents, the lost sheep and the widow's two coins, each seen through simple arithmetic.",
    part: 5,
  },
  {
    slug: 'mustard-seed',
    title: 'The Mustard Seed',
    question: 'How does something tiny become vast?',
    label: 'Model',
    description:
      'Doubling starts slowly and then outruns everything. Fold a sheet to the Moon, and trace how soon we all share an ancestor.',
    part: 6,
  },
  {
    slug: 'doomsday',
    title: 'The Doomsday Argument',
    question: 'How long will it last?',
    label: 'Structure',
    description: 'If all you know is how long something has lasted so far, what can you say about its future?',
    part: 6,
  },
];

export function findModule(slug: string): ModuleInfo | undefined {
  return MODULES.find((module) => module.slug === slug);
}

export function findPart(number: number): PartInfo | undefined {
  return PARTS.find((part) => part.number === number);
}
