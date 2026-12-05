export type TextId = 'genesis' | 'moby_dick' | 'shuffled';

export interface Hit {
  start: number;
  skip: number;
}

export interface WordResult {
  word: string;
  observed: number;
  forward: number;
  backward: number;
  expected: number;
  sd: number;
  tries: number;
  hits: Hit[];
}

export interface TextResult {
  id: TextId;
  name: string;
  letters: number;
  words: WordResult[];
  total_observed: number;
  total_expected: number;
}

export interface SearchResult {
  words: string[];
  skip_min: number;
  skip_max: number;
  seed: number;
  texts: TextResult[];
}

export interface GridResponse {
  text: TextId;
  start: number;
  skip: number;
  length: number;
  word: string;
  row_length: number;
  columns: number;
  complete_rows: boolean;
  rows: { letter: string; hit: boolean }[][];
}
