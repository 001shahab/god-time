export interface ArkRow {
  angle: number;
  gz_m: number;
  gz_cubits: number;
  wall_sided_m: number | null;
  cube_gz_m: number;
  level: number;
  by: number;
  bz: number;
}

export interface ArkResponse {
  inputs: { length: number; breadth: number; depth: number; draft: number; cubit_m: number; kg_fraction: number; density: number };
  size_m: { length: number; breadth: number; depth: number; draft: number };
  displaced_volume_m3: number;
  displacement_tonnes: number;
  kb: number;
  bm: number;
  km: number;
  kg: number;
  gm: number;
  gm_m: number;
  deck_edge_angle: number;
  wall_sided_limit: number;
  kg_limit_fraction: number;
  stable_upright: boolean;
  max_gz_m: number;
  max_gz_angle: number;
  vanishing_angle: number | null;
  curve: ArkRow[];
  cube: { side: number; side_m: number; gm: number; gm_m: number; max_gz_m: number; max_gz_angle: number; stable_upright: boolean };
}

export interface HeatmapResponse {
  length: number;
  draft_fraction: number;
  kg_fraction: number;
  lb: number[];
  bd: number[];
  gm_m: number[][];
  vanishing_angle: (number | null)[][];
}
