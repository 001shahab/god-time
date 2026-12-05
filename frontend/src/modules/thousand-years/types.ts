import type { Source } from '../../components/InfoPanel';

interface Point {
  x: number;
  t: number;
}

export interface TwinResponse {
  beta: number;
  home_years: number;
  gamma: number;
  traveller_years: number;
  difference_years: number;
  one_minus_beta: number;
  turn_distance_light_years: number;
  tick_years: number;
  diagram: {
    home: Point[];
    traveller: Point[];
    light: Point[];
    home_ticks: Point[];
    traveller_ticks: Point[];
  };
}

export interface GammaCurveResponse {
  points: { nines: number; beta: number; gamma: number }[];
}

export interface VerseResponse {
  gamma: number;
  one_minus_beta: number;
  beta_nines: number;
  days_per_year: number;
}

export interface GpsResponse {
  gravity_fraction: number;
  speed_fraction: number;
  net_fraction: number;
  gravity_us_per_day: number;
  speed_us_per_day: number;
  net_us_per_day: number;
  position_error_km_per_day: number;
  orbit_speed_km_s: number;
  orbit_radius_km: number;
  quoted: { gravity: number; speed: number; net: number };
  source: Source;
}
