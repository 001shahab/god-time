import type { Source } from '../../components/InfoPanel';

export interface Person {
  name: string;
  age: number;
  reference: string;
  era: string;
  generation: number;
  position: number;
  excluded?: boolean;
  note?: string;
  sum_of?: number[];
}

interface CurvePoint {
  generation: number;
  value: number;
  low?: number;
  high?: number;
  line?: number;
}

export interface FixedFit {
  l_inf: number;
  amplitude: number;
  rate: number;
  r2: number;
  rmse: number;
  aic: number;
  half_life: number;
  reference: string;
  curve: CurvePoint[];
}

export interface LifespansResponse {
  people: Person[];
  translation: string;
  source: Source;
  reference_lines: { years: number; reference: string; text: string }[];
  fit_a: {
    n: number;
    l_inf: number;
    amplitude: number;
    rate: number;
    r2: number;
    linear: { slope: number; intercept: number; r2: number };
    curve: CurvePoint[];
  };
  fit_b: {
    n: number;
    k: number;
    l_inf: number;
    amplitude: number;
    rate: number;
    r2: number;
    rmse: number;
    l_inf_low: number;
    l_inf_high: number;
    half_life: number;
    aic: number;
    plateau: { mean: number; n: number };
    curve: CurvePoint[];
  };
  fit_c: {
    n: number;
    k: number;
    levels: { label: string; from: number; to: number; level: number; n: number }[];
    r2: number;
    aic: number;
    aic_with_positions: number;
    curve: CurvePoint[];
  };
  fixed: FixedFit[];
  leave_one_out: { rows: { omitted: string; l_inf: number }[]; min: number; max: number };
}
