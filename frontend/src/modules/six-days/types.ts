import type { Source } from '../../components/InfoPanel';

export interface GenesisDay {
  day: number;
  headline: string;
  reference: string;
  summary: string;
}

export interface DayRow {
  day: number;
  start_gyr: number;
  end_gyr: number;
  duration_gyr: number;
  share_of_total: number;
  ratio_to_previous: number | null;
  genesis: GenesisDay;
}

export interface SchroederDay {
  day: number;
  start_gyr: number;
  end_gyr: number;
  duration_gyr: number;
}

export interface MappingResponse {
  age_gyr: number;
  ratio: number;
  t0_gyr: number;
  days: DayRow[];
  total_gyr: number;
  schroeder: { author: string; days: SchroederDay[]; total_gyr: number; source: Source };
}

export interface ConstantsResponse {
  age_gyr: number;
  ratio: number;
  n_days: number;
  is_published_model: boolean;
  days_per_year: number;
  t0_gyr: number;
  gamma: number;
  one_minus_beta: number;
  beta_nines: number;
  years_per_moving_second: number;
}

export type EventStatus = 'aligns' | 'does not align' | 'no counterpart';

export interface EventRow {
  id: string;
  name: string;
  short_name: string;
  category: string;
  uncertain: boolean;
  uncertainty: string;
  cosmic_gyr: number;
  years_after_big_bang: number;
  years_ago: number;
  divine_days: number;
  model_day: number;
  fraction_within_day: number;
  hours: number;
  minutes: number;
  genesis_day: number | null;
  genesis_theme: string;
  status: EventStatus;
  source: Source;
  range_gyr?: [number, number];
  range_model_days?: [number, number];
}

export interface EventsResponse {
  events: EventRow[];
  summary: Record<EventStatus, number>;
}

export interface ConvertResponse {
  divine_days: number;
  divine: { day: number; hours: number; minutes: number; fraction_of_day: number };
  cosmic_gyr: number;
  cosmic_years: number;
  years_ago: number;
  nearest_event: {
    id: string;
    name: string;
    short_name: string;
    cosmic_gyr: number;
    offset_years: number;
  };
}

export interface CurveResponse {
  points: { divine_days: number; cosmic_gyr: number }[];
  boundaries: { day: number; cosmic_gyr: number }[];
}
