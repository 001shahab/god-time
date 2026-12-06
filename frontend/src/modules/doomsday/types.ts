export interface GottResponse {
  t_past: number;
  confidence: number;
  low_factor: number;
  high_factor: number;
  low: number;
  high: number;
  total_low: number;
  total_high: number;
  position_low: number;
  position_high: number;
  median_future: number;
  table: { confidence: number; low_factor: number; high_factor: number; low: number; high: number }[];
}

export interface CoverageResponse {
  confidence: number;
  window: number;
  trials: number;
  seed: number;
  simulated: number;
  exact: number;
  ended_sooner: number;
  lasted_longer: number;
  standard_error: number;
  histogram: { position: number; observed: number; correct: number; wrong: number }[];
}

export interface ExamplesResponse {
  examples: {
    id: string;
    name: string;
    t_past: number;
    unit: string;
    confidence: number;
    detail: string;
    outcome: string | null;
    actual_future: number | null;
    low: number;
    high: number;
    held: boolean | null;
  }[];
  source: { citation: string; url: string };
}
