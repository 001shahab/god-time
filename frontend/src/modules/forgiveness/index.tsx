import { useEffect } from 'react';
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { barEndLabel, CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, Stat, Switch } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader, ProgressBar } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useJob } from '../../hooks/useJob';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatPercent } from '../../utils/format';
import type { StrategyId, TournamentResult } from './types';
import { Village } from './Village';
import './forgiveness.css';

const DEFAULTS = { eps: 0.05, s: 'ALLD,GRIM,TFT,GTFT', rounds: 200, reps: 5000, seed: 1, gens: 1000, T: 5, R: 3, P: 1, S: 0, q: -1 };

const PLAYERS: { id: StrategyId; name: string; rule: string; colour: string }[] = [
  { id: 'ALLD', name: 'Always defect', rule: 'Never cooperates.', colour: '#9b1c1c' },
  { id: 'ALLC', name: 'Always cooperate', rule: 'Cooperates whatever the other player does.', colour: '#d99a2b' },
  { id: 'GRIM', name: 'Grim trigger', rule: 'Cooperates until the other player defects once. Then it never cooperates again.', colour: '#8b93a1' },
  { id: 'TFT', name: 'Tit for tat', rule: "Starts by cooperating, then copies the other player's last move.", colour: '#6d8bc2' },
  { id: 'GTFT', name: 'Generous tit for tat', rule: 'Like tit for tat, but it sometimes forgives a defection and cooperates anyway.', colour: '#0f766e' },
  { id: 'WSLS', name: 'Win stay, lose shift', rule: 'Repeats its last move after a good result and switches after a bad one. Also called Pavlov.', colour: '#7c3aed' },
];
const COLOUR = Object.fromEntries(PLAYERS.map((player) => [player.id, player.colour])) as Record<StrategyId, string>;
const NAME = Object.fromEntries(PLAYERS.map((player) => [player.id, player.name])) as Record<StrategyId, string>;

const SOURCES: Source[] = [
  {
    citation: 'Axelrod, R. and Hamilton, W. D. (1981). The evolution of cooperation. Science 211, 1390-1396.',
    url: 'https://doi.org/10.1126/science.7466396',
  },
  { citation: 'Axelrod, R. (1984). The Evolution of Cooperation. Basic Books.' },
  {
    citation: 'Nowak, M. A. and Sigmund, K. (1992). Tit for tat in heterogeneous populations. Nature 355, 250-253.',
    url: 'https://doi.org/10.1038/355250a0',
    note: 'Shows how generous tit for tat can take over once mistakes are possible.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

function heat(value: number, lo: number, hi: number): { background: string; color: string } {
  const t = hi > lo ? clamp((value - lo) / (hi - lo), 0, 1) : 0;
  const mix = (a: number, b: number) => Math.round(a + (b - a) * t);
  return {
    background: `rgb(${mix(238, 31)}, ${mix(242, 56)}, ${mix(249, 100)})`,
    color: t > 0.5 ? '#fff' : '#111827',
  };
}

export default function ForgivenessPage() {
  const [p, set] = useUrlState(DEFAULTS);
  const eps = clamp(p.eps, 0, 0.2);
  const rounds = Math.round(clamp(p.rounds, 10, 1000));
  const reps = Math.round(clamp(p.reps, 100, 20000));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const gens = Math.round(clamp(p.gens, 10, 5000));
  const T = clamp(p.T, 0, 100);
  const R = clamp(p.R, 0, 100);
  const P = clamp(p.P, 0, 100);
  const S = clamp(p.S, 0, 100);
  const payoffsValid = T > R && R > P && P > S && 2 * R > T + S;
  const standardQ = payoffsValid ? Math.min(1 - (T - R) / (R - S), (R - P) / (T - P)) : 1 / 3;
  const q = p.q >= 0 && p.q <= 1 ? p.q : standardQ;
  const chosen = PLAYERS.filter((player) => p.s.toUpperCase().split(',').includes(player.id)).map((player) => player.id);
  const problem = !payoffsValid
    ? 'The payoffs must satisfy T > R > P > S and 2R > T + S. Otherwise the game is not a prisoner\'s dilemma.'
    : chosen.length < 2
      ? 'Choose at least two strategies.'
      : null;
  const params = { eps, s: chosen.join(','), rounds, reps, seed, gens, T, R, P, S, q: p.q >= 0 && p.q <= 1 ? p.q : -1 };

  const job = useJob<TournamentResult>('forgiveness');
  const { run } = job;
  const key = JSON.stringify([eps, chosen, rounds, reps, seed, gens, T, R, P, S, q]);
  useEffect(() => {
    if (problem) return undefined;
    const timer = window.setTimeout(() => {
      run({ eps, strategies: chosen, rounds, reps, seed, generations: gens, T, R, P, S, q: p.q >= 0 && p.q <= 1 ? p.q : null });
    }, 250);
    return () => window.clearTimeout(timer);
    // The key holds every input of the simulation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, problem, run]);

  const toggle = (id: StrategyId, on: boolean) => {
    const next = PLAYERS.filter((player) => (player.id === id ? on : chosen.includes(player.id))).map((player) => player.id);
    set({ s: next.join(',') });
  };

  const result = job.result;
  const ids = result?.strategies.map((entry) => entry.id) ?? [];
  const champion = result?.league[0];
  const runnerUp = result?.league[1];
  const finals = result ? [...result.replicator.final].sort((a, b) => b.share - a.share) : [];
  const survivor = finals[0];
  const wins = result ? [...result.random_starts.wins].sort((a, b) => b.count - a.count) : [];
  const flat = result?.matrix.flat() ?? [];
  const lo = Math.min(...flat);
  const hi = Math.max(...flat);
  const alld = result?.replicator.final.find((entry) => entry.id === 'ALLD');
  // The time axis is logarithmic, so generation 0 is drawn at 1.
  const path = result?.replicator.path.map((row) => ({ ...row, x: row.generation + 1 }));
  const matrixRows = result?.strategies.flatMap((row, i) =>
    result.strategies.map((column, j) => ({ strategy: row.id, against: column.id, payoff_per_round: result.matrix[i][j] })),
  );

  return (
    <ModulePage
      slug="forgiveness"
      lede="Two people meet again and again. Each time, both can help, or one can cheat. Which rule of life does best: never trust, always trust, strict justice, or justice with forgiveness? This tournament plays it out, with honest mistakes included."
      assumptions={[
        'Each round is a prisoner\'s dilemma. With the standard payoffs, cheating a helper pays 5, helping each other pays 3 each, cheating each other pays 1 each, and being cheated pays 0.',
        'Every pair of strategies plays a long game, and every strategy also plays against a copy of itself. A score is the average payoff per round over all opponents.',
        'A mistake flips an intended move: help becomes harm, or harm becomes help. Each move is flipped with the same small probability. Players see what was done, not what was meant.',
        'Evolution here is replicator dynamics: each generation, a strategy\'s share of the population grows in proportion to its average payoff against the current population.',
        'Results come from a random simulation. The same seed gives the same result. The book\'s figures use seed 1.',
      ]}
      limits={[
        'It does not show that forgiveness always wins. In a single tournament with mistakes, plain tit for tat often scores a little higher than generous tit for tat. The case for forgiveness appears over generations.',
        'It does not model "turn the other cheek" as unconditional passivity. Always cooperate is exploited without limit by always defect. Generous tit for tat forgives often, but not always.',
        'The result depends on which strategies are in the pool, on the payoffs and on the mistake rate. Change them and the winner can change.',
        'It is a model of repeated dealings between equals. It says nothing about why anyone ought to forgive, which is a moral question and not a mathematical one.',
      ]}
      sources={SOURCES}
    >
      <Section title="The game" intro="One round has four possible outcomes. Cheating always pays more in the moment. Helping each other pays more in the long run.">
        <div className="grid-2">
          <div className="card stack">
            <h3 className="card-title">One round</h3>
            <table className="payoff-table">
              <caption className="sr-only">Payoffs to you and to the other player for each pair of moves.</caption>
              <thead>
                <tr>
                  <td style={{ background: 'none' }} />
                  <th scope="col">They cooperate</th>
                  <th scope="col">They defect</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">You cooperate</th>
                  <td>
                    <strong>{formatFixed(R, 0)}</strong>
                    <small>each (R)</small>
                  </td>
                  <td>
                    <strong>{formatFixed(S, 0)}</strong>
                    <small>for you (S)</small>
                  </td>
                </tr>
                <tr>
                  <th scope="row">You defect</th>
                  <td>
                    <strong>{formatFixed(T, 0)}</strong>
                    <small>for you (T)</small>
                  </td>
                  <td>
                    <strong>{formatFixed(P, 0)}</strong>
                    <small>each (P)</small>
                  </td>
                </tr>
              </tbody>
            </table>
            <Scripture
              text="Then came Peter to him, and said, Lord, how oft shall my brother sin against me, and I forgive him? till seven times? Jesus saith unto him, I say not unto thee, Until seven times: but, Until seventy times seven."
              reference="Matthew 18:21-22"
            />
          </div>
          <div className="card stack">
            <h3 className="card-title">The players</h3>
            <ul className="players">
              {PLAYERS.map((player) => (
                <li key={player.id} className={chosen.includes(player.id) ? undefined : 'off'}>
                  <i style={{ background: player.colour }} aria-hidden="true" />
                  <strong>
                    {player.name}
                    {chosen.includes(player.id) ? '' : ' (not playing)'}
                  </strong>
                  <span>
                    {player.rule}
                    {player.id === 'GTFT' ? ` Here it forgives ${formatPercent(q, 2)} of defections.` : ''}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </Section>

      <Section
        title="The tournament"
        intro="Every strategy plays every other, and itself. Move the mistake rate and watch the order change."
        controls={
          <>
            <h3>Mistakes</h3>
            <SliderField
              label="Mistake rate"
              value={eps}
              min={0}
              max={0.2}
              step={0.01}
              display={formatPercent(eps, 2)}
              hint="The chance that any one move comes out wrong."
              onChange={(value) => set({ eps: tidy(value, 3) })}
            />
            <h3>Who plays</h3>
            <div>
              {PLAYERS.map((player) => (
                <Switch key={player.id} label={player.name} checked={chosen.includes(player.id)} onChange={(on) => toggle(player.id, on)} />
              ))}
            </div>
            <details className="fold">
              <summary>Simulation settings</summary>
              <div className="fold-body">
                <SliderField label="Rounds per game" value={rounds} min={10} max={1000} step={10} display={formatInt(rounds)} onChange={(value) => set({ rounds: value })} />
                <SliderField
                  label="Repetitions"
                  value={reps}
                  min={100}
                  max={20000}
                  step={100}
                  display={formatInt(reps)}
                  hint="Games played per pairing. Fewer is faster, more is steadier."
                  onChange={(value) => set({ reps: value })}
                />
                <SliderField label="Generations" value={gens} min={50} max={5000} step={50} display={formatInt(gens)} onChange={(value) => set({ gens: value })} />
                <NumberField label="Seed" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed gives the same result." onChange={(value) => set({ seed: value })} />
              </div>
            </details>
            <details className="fold">
              <summary>Payoffs and forgiveness</summary>
              <div className="fold-body">
                <div className="pair">
                  <NumberField label="T, temptation" value={T} min={0} max={100} onChange={(value) => set({ T: value })} />
                  <NumberField label="R, reward" value={R} min={0} max={100} onChange={(value) => set({ R: value })} />
                  <NumberField label="P, punishment" value={P} min={0} max={100} onChange={(value) => set({ P: value })} />
                  <NumberField label="S, sucker" value={S} min={0} max={100} onChange={(value) => set({ S: value })} />
                </div>
                <SliderField
                  label="Forgiveness q"
                  value={q}
                  min={0}
                  max={1}
                  step={0.01}
                  display={formatFixed(q, 2)}
                  hint={`The share of defections that generous tit for tat forgives. The standard value for these payoffs is ${formatFixed(standardQ, 3)}.`}
                  onChange={(value) => set({ q: tidy(value, 3) })}
                />
                {p.q >= 0 ? (
                  <button type="button" className="btn btn-small" onClick={() => set({ q: -1 })}>
                    Use the standard value
                  </button>
                ) : null}
              </div>
            </details>
          </>
        }
      >
        <ErrorNote message={problem ?? job.error} />
        {job.status === 'running' && job.progress < 1 ? <ProgressBar value={job.progress} label="Playing the tournament" /> : null}
        {result && champion && survivor ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat label="Wins the tournament" value={champion.name} sub={`${formatFixed(champion.score, 3)} per round on average`} />
                <Stat label={`Leads after ${formatInt(result.replicator.generations)} generations`} value={survivor.name} sub={`${formatPercent(survivor.share, 3)} of the population`} />
                <Stat label="Mistake rate" value={formatPercent(result.eps, 2)} sub={`${formatInt(result.rounds)} rounds, ${formatInt(result.reps)} games per pairing, seed ${result.seed}`} />
              </div>
            </div>
            <ChartCard
              title="League table"
              description="Average payoff per round, over all opponents and a copy of itself."
              height={Math.max(180, 56 * result.league.length + 30)}
              summary={
                <>
                  With a mistake rate of {formatPercent(result.eps, 2)}, {champion.name.toLowerCase()} scores highest at{' '}
                  {formatFixed(champion.score, 3)} per round
                  {runnerUp ? `, ahead of ${runnerUp.name.toLowerCase()} at ${formatFixed(runnerUp.score, 3)}` : ''}. Mutual
                  cooperation would pay {formatFixed(result.payoffs.R, 0)} per round and mutual defection{' '}
                  {formatFixed(result.payoffs.P, 0)}.
                </>
              }
              actions={<ResultActions rows={result.league} filename="forgiveness-league.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.league} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 0 }}>
                  <CartesianGrid stroke={CHART.grid} horizontal={false} />
                  <XAxis type="number" domain={[0, Math.ceil(result.payoffs.R)]} tick={CHART.tick} />
                  <YAxis type="category" dataKey="name" tick={{ ...CHART.tick, fontSize: 11.5 }} width={104} tickLine={false} axisLine={false} interval={0} />
                  <Bar dataKey="score" radius={[0, 6, 6, 0]} isAnimationActive={false} barSize={26}>
                    {result.league.map((row) => (
                      <Cell key={row.id} fill={COLOUR[row.id]} />
                    ))}
                    <LabelList dataKey="score" content={(labelProps) => barEndLabel({ ...labelProps, value: formatFixed(Number(labelProps.value), 3) })} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <ChartCard
              title="Who does well against whom"
              description="Average payoff per round to the strategy in each row, when it meets the strategy in each column."
              summary={
                <>
                  Read along a row. Darker cells are higher payoffs. The diagonal shows each strategy against a copy of
                  itself: {result.strategies.map((entry, i) => `${NAME[entry.id].toLowerCase()} ${formatFixed(result.matrix[i][i], 2)}`).join(', ')}.
                </>
              }
              actions={<ResultActions rows={matrixRows} filename="forgiveness-pairs.csv" params={params} />}
            >
              <div className="table-wrap" style={{ border: 0 }}>
                <table className="heat-table duel-heat">
                  <caption className="sr-only">Average payoff per round for each pair of strategies.</caption>
                  <thead>
                    <tr>
                      <th scope="col">
                        <span className="sr-only">Strategy</span>
                      </th>
                      {ids.map((id) => (
                        <th scope="col" key={id} title={NAME[id]}>
                          <abbr title={NAME[id]} style={{ textDecoration: 'none' }}>
                            {id}
                          </abbr>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {ids.map((rowId, i) => (
                      <tr key={rowId}>
                        <th scope="row">
                          <abbr title={NAME[rowId]} style={{ textDecoration: 'none' }}>
                            {rowId}
                          </abbr>
                        </th>
                        {ids.map((columnId, j) => (
                          <td key={columnId} style={heat(result.matrix[i][j], lo, hi)}>
                            {formatFixed(result.matrix[i][j], 2)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <ul className="key" style={{ marginTop: 12 }}>
                {result.strategies.map((entry) => (
                  <li key={entry.id}>
                    <strong>{entry.id}</strong> {NAME[entry.id]}
                  </li>
                ))}
              </ul>
            </ChartCard>
          </>
        ) : problem ? null : (
          <Loader label="Playing the tournament" />
        )}
      </Section>

      <Section title="Over many generations" intro="Now let success breed. Each generation, strategies that scored well become more common, and the mix of opponents changes with them.">
        {result && survivor ? (
          <>
            <ChartCard
              title="Shares of the population"
              description="Starting from equal shares. Each band is one strategy. Early generations are stretched out, because that is where most of the change happens."
              height={340}
              summary={
                <>
                  After {formatInt(result.replicator.generations)} generations, {survivor.name.toLowerCase()} holds{' '}
                  {formatPercent(survivor.share, 3)} of the population
                  {finals[1] && finals[1].share > 0.0005 ? `, and ${finals[1].name.toLowerCase()} holds ${formatPercent(finals[1].share, 2)}` : ''}.
                  {alld ? (alld.share < 0.0005 ? ' Always defect has died out.' : ` Always defect holds ${formatPercent(alld.share, 2)}.`) : ''}
                </>
              }
              actions={<ResultActions rows={result.replicator.path} filename="forgiveness-generations.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={path} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="x"
                    type="number"
                    scale="log"
                    domain={[1, result.replicator.generations + 1]}
                    ticks={[1, 10, 100, 1000].filter((g) => g <= result.replicator.generations).map((g) => g + 1)}
                    allowDataOverflow
                    tick={CHART.tick}
                    tickFormatter={(value: number) => formatInt(value - 1)}
                    label={{ value: 'Generation (log scale)', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                  />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={CHART.tick} width={44} tickFormatter={(value: number) => formatPercent(value, 2)} />
                  <Tooltip
                    {...TOOLTIP}
                    formatter={(value: number, name: string) => [formatPercent(value, 3), NAME[name as StrategyId] ?? name]}
                    labelFormatter={(value: number) => `Generation ${formatInt(value - 1)}`}
                  />
                  {ids.map((id) => (
                    <Area key={id} dataKey={id} stackId="1" stroke="#fff" strokeWidth={1} fill={COLOUR[id]} fillOpacity={0.92} isAnimationActive={false} />
                  ))}
                </AreaChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              {result.strategies.map((entry) => (
                <li key={entry.id} style={{ color: COLOUR[entry.id] }}>
                  <i className="dot" />
                  <span style={{ color: 'var(--ink-2)' }}>{NAME[entry.id]}</span>
                </li>
              ))}
            </ul>
            <Village ids={ids} names={NAME} colours={COLOUR} path={result.replicator.path} />
            <ChartCard
              title="Does the starting mix matter?"
              description={`${formatInt(result.random_starts.count)} random starting mixes. The bar shows how often each strategy ends as the largest.`}
              height={Math.max(160, 48 * wins.length + 30)}
              summary={
                <>
                  From {formatInt(result.random_starts.count)} random starting mixes, {wins[0].name.toLowerCase()} ends as the
                  largest in {formatInt(wins[0].count)}
                  {wins[1] && wins[1].count > 0 ? `, and ${wins[1].name.toLowerCase()} in ${formatInt(wins[1].count)}` : ''}. Where a
                  population starts can decide where it ends.
                </>
              }
              actions={<ResultActions rows={result.random_starts.wins} filename="forgiveness-random-starts.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={wins} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 0 }}>
                  <CartesianGrid stroke={CHART.grid} horizontal={false} />
                  <XAxis type="number" domain={[0, result.random_starts.count]} tick={CHART.tick} tickFormatter={(value: number) => formatInt(value)} />
                  <YAxis type="category" dataKey="name" tick={{ ...CHART.tick, fontSize: 11.5 }} width={104} tickLine={false} axisLine={false} interval={0} />
                  <Bar dataKey="count" radius={[0, 6, 6, 0]} isAnimationActive={false} barSize={22}>
                    {wins.map((row) => (
                      <Cell key={row.id} fill={COLOUR[row.id]} />
                    ))}
                    <LabelList dataKey="count" content={(labelProps) => barEndLabel({ ...labelProps, value: formatInt(Number(labelProps.value)) })} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </>
        ) : problem ? null : (
          <Loader />
        )}
      </Section>

      <Section title="Honest limits" intro="The title of this page is a fair summary, with two cautions.">
        <div className="grid-2">
          <div className="card stack">
            <h3 className="card-title">Forgiveness wins slowly</h3>
            <p className="prose">
              In a single tournament with mistakes, plain tit for tat can edge out generous tit for tat. Two tit for
              tat players who suffer one mistake fall into an echo of revenge, and in the long run they earn only the
              average of the four payoffs: {formatFixed((T + R + P + S) / 4, 2)} per round. Generous players break the
              echo. Their advantage shows once the cheats are gone and they mostly meet each other.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">Forgiveness is not passivity</h3>
            <p className="prose">
              Always cooperate never answers back, and always defect takes {formatFixed(T, 0)} from it in every round.
              The strategy that does well forgives often, but it also answers a defection most of the time. The model
              does not treat "turn the other cheek" as unconditional passivity.
            </p>
            <Scripture
              text="But I say unto you, That ye resist not evil: but whosoever shall smite thee on thy right cheek, turn to him the other also."
              reference="Matthew 5:39"
            />
          </div>
        </div>
      </Section>
    </ModulePage>
  );
}
