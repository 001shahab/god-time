export type StrategyId = 'ALLD' | 'ALLC' | 'GRIM' | 'TFT' | 'GTFT' | 'WSLS';

export interface TournamentResult {
  strategies: { id: StrategyId; name: string; rule: string }[];
  payoffs: { T: number; R: number; P: number; S: number };
  eps: number;
  rounds: number;
  reps: number;
  seed: number;
  q: number;
  q_default: number;
  matrix: number[][];
  league: { rank: number; id: StrategyId; name: string; score: number }[];
  replicator: {
    generations: number;
    path: ({ generation: number } & Record<string, number>)[];
    final: { id: StrategyId; name: string; share: number }[];
  };
  random_starts: {
    count: number;
    wins: { id: StrategyId; name: string; count: number; share: number }[];
  };
}
