export interface Passage {
  name: string;
  p_e_given_h: number;
  p_e_given_not_h: number;
}

export interface BayesStep extends Passage {
  likelihood_ratio: number;
  decibans: number;
  cumulative_decibans: number;
  posterior: number;
  posterior_complement: number;
}

export interface BayesResponse {
  prior: number;
  prior_log10_odds: number | null;
  steps: BayesStep[];
  total_decibans: number;
  total_likelihood_ratio_log10: number;
  posterior: number;
  posterior_complement: number;
  posterior_log10_odds: number | null;
}

export interface PresetsResponse {
  note: string;
  default_prior: number;
  presets: {
    id: string;
    name: string;
    description: string;
    passages: Passage[];
    weights: number[];
    total_decibans: number;
  }[];
}

export interface CromwellResponse {
  total_decibans: number;
  rows: { label: string; prior: number; posterior: number; posterior_complement: number; moved: boolean }[];
}

export interface IndependenceResponse {
  k: number;
  p: number;
  rho: number;
  k_eff: number;
  naive_log10: number;
  correlated_log10: number;
  ratio_log10: number;
  curve: { rho: number; k_eff: number; log10_probability: number }[];
}

export interface PassagesResponse {
  m: number;
  p: number;
  expected: number;
  at_least_one: number;
  at_least_three: number;
  pmf: { k: number; probability: number }[];
}
