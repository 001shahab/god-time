export interface TalentsResponse {
  rate: number;
  periods: number;
  factor: number;
  doubling_periods: number | null;
  rate_to_double: number;
  rows: { period: number; five: number; two: number; one_buried: number; one_if_traded: number }[];
  stages: { stage: string; five: number; two: number; one: number }[];
  gap_start: number;
  gap_end: number;
  parable: { factor: number; five: number; two: number; one: number };
}

export interface NetworkResult {
  nodes: number;
  m: number;
  seed: number;
  links: number;
  mean_degree: number;
  max_degree: number;
  max_share: number;
  min_degree_share: number;
  min_degree_theory: number;
  top_percent_nodes: number;
  top_percent_share: number;
  earliest_percent_share: number;
  gini: number;
  fit: { alpha: number | null; standard_error: number | null; k_min: number; tail_nodes: number; scale: number | null };
  theory_exponent: number;
  distribution: { k: number; nodes: number; share: number; theory: number; fit: number | null }[];
}

export interface SheepResponse {
  flock: number;
  lost: number;
  safe: number;
  lost_share: number;
  safe_share: number;
}

interface Giver {
  gift: number;
  wealth: number;
  share: number;
  left: number;
}

export interface MiteResponse {
  widow: Giver;
  rich: Giver;
  absolute_ratio: number;
  relative_ratio: number | null;
  rich_gift_to_match: number;
}
