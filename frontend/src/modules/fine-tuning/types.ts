import type { Source } from '../../components/InfoPanel';

export type Hypothesis = 'C' | 'D' | 'M';
export type Wording = 'some' | 'this';

export interface HypothesisResult {
  prior: number;
  log10_likelihood: number | null;
  posterior: number;
  log10_posterior: number | null;
  complement: number;
  log10_complement: number | null;
}

export interface PosteriorResponse {
  wording: Wording;
  log10_f: number;
  log10_n: number;
  log10_p_e_d: number;
  log10_expected_life_universes: number;
  hypotheses: Record<Hypothesis, HypothesisResult>;
  log10_odds: { D_to_C: number | null; D_to_M: number | null; M_to_C: number | null };
  leader: Hypothesis;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
  priors: Record<Hypothesis, number>;
  p_e_given_d: number;
  log10_p_e_given_d: number;
  results: Record<Wording, PosteriorResponse>;
}

export interface PresetsResponse {
  note: string;
  defaults: { log10_f: number; log10_n: number };
  log10_f: number;
  log10_n: number;
  presets: Preset[];
  sources: Source[];
}
