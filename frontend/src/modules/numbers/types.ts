export interface PropertiesResponse {
  n: number;
  count: number;
  total: number;
  properties: { id: string; name: string; holds: boolean; detail: string | null }[];
}

export interface CensusResponse {
  limit: number;
  properties_tested: number;
  with_any: number;
  share: number;
  with_any_besides_prime: number;
  with_two_or_more: number;
  per_property: { id: string; name: string; count: number }[];
  by_count: { properties: number; numbers: number }[];
  richest: { n: number; count: number }[];
}

export interface BirthdayResponse {
  group: number;
  days: number;
  trials: number;
  seed: number;
  exact: number;
  simulated: number;
  standard_error: number;
  pairs: number;
  curve: { group: number; probability: number }[];
}

export interface LittlewoodResponse {
  events_per_second: number;
  hours_per_day: number;
  one_in: number;
  events_per_day: number;
  days_per_miracle: number;
  miracles_per_year: number;
}

export interface LargeNumbersResponse {
  log10_p: number;
  log10_population: number;
  log10_expected: number;
  expected: number;
  at_least_one: number;
}
