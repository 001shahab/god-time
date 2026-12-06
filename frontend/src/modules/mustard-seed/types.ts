export interface CurvesResponse {
  doubling_time: number;
  capacity: number;
  start: number;
  rate: number;
  midpoint_time: number;
  near_capacity_time: number;
  exponential_reaches_capacity: number;
  doublings_to_capacity: number;
  exponential_at_end: number;
  rows: { time: number; exponential: number; logistic: number }[];
}

export interface Landmark {
  id: string;
  name: string;
  distance_km: number;
  detail: string;
  source: { citation: string; url?: string };
  folds_needed: number;
  thickness_at_folds_km: number;
  reached: boolean;
  ratio: number;
}

export interface FoldingResponse {
  folds: number;
  paper_thickness_mm: number;
  layers: number;
  thickness_mm: number;
  thickness_km: number;
  landmarks: Landmark[];
  rows: { folds: number; thickness_km: number }[];
}

export interface AncestorsResult {
  n: number;
  seed: number;
  T: number;
  U: number;
  log2_n: number;
  T_ratio: number;
  U_ratio: number;
  chang: { rho: number; t_limit: number; u_limit: number };
  chang_T: number;
  chang_U: number;
  final_none: number;
  history: { generation: number; all: number; none: number; some: number }[];
  sweep: { n: number; log2_n: number; T: number; U: number; chang_T: number; chang_U: number }[];
}
