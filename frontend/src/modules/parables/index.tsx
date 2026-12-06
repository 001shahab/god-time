import { useEffect } from 'react';
import { CartesianGrid, ComposedChart, Line, LineChart, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Illustrative, Scripture, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader, ProgressBar } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { useJob } from '../../hooks/useJob';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber, formatPercent, formatPowerOfTen } from '../../utils/format';
import type { MiteResponse, NetworkResult, SheepResponse, TalentsResponse } from './types';
import './parables.css';

const DEFAULTS = { rate: 0.1, periods: 8, nodes: 100000, m: 1, seed: 1, wealth: 100000, share: 0.01 };

const SOURCES: Source[] = [
  {
    citation: 'Barabási, A.-L. and Albert, R. (1999). Emergence of scaling in random networks. Science 286, 509-512.',
    url: 'https://doi.org/10.1126/science.286.5439.509',
    note: 'The preferential attachment model.',
  },
  {
    citation: 'Merton, R. K. (1968). The Matthew effect in science. Science 159, 56-63.',
    url: 'https://doi.org/10.1126/science.159.3810.56',
    note: 'Named the rich-get-richer pattern after Matthew 25:29.',
  },
  {
    citation: 'Clauset, A., Shalizi, C. R. and Newman, M. E. J. (2009). Power-law distributions in empirical data. SIAM Review 51, 661-703.',
    url: 'https://doi.org/10.1137/070710111',
    note: 'The method used to estimate the power-law exponent.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));
const talentsText = (value: number) => formatNumber(value, { digits: 3, style: 'plain' });
const powerTicks = (lo: number, hi: number) => {
  const ticks: number[] = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.floor(Math.log10(hi) + 1e-9); e += 1) ticks.push(10 ** e);
  return ticks;
};

function CompareBar({ label, value, max, text, colour }: { label: string; value: number; max: number; text: string; colour: string }) {
  return (
    <div className="compare-row">
      <span>{label}</span>
      <div className="compare-track">
        <div className="compare-bar" style={{ width: `${clamp((value / max) * 58, 0, 58)}%`, background: colour }} />
        <span className="compare-value">{text}</span>
      </div>
    </div>
  );
}

export default function ParablesPage() {
  const [p, set] = useUrlState(DEFAULTS);
  const rate = clamp(p.rate, 0, 1);
  const periods = Math.round(clamp(p.periods, 1, 50));
  const m = Math.round(clamp(p.m, 1, 5));
  const nodes = Math.round(clamp(p.nodes, 100, 100000));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const wealth = clamp(p.wealth, 100, 1e7);
  const share = clamp(p.share, 0.001, 1);
  const gift = Math.max(1, Math.round(wealth * share));
  const params = { rate, periods, nodes, m, seed, wealth, share };

  const talents = useApi<TalentsResponse>('/parables/talents', { rate, periods });
  const sheep = useApi<SheepResponse>('/parables/sheep');
  const mite = useApi<MiteResponse>('/parables/mite', { wealth, gift });
  const job = useJob<NetworkResult>('network');
  const { run } = job;
  useEffect(() => {
    const timer = window.setTimeout(() => run({ nodes, m, seed }), 200);
    return () => window.clearTimeout(timer);
  }, [nodes, m, seed, run]);

  const t = talents.data;
  const net = job.result;
  const g = mite.data;
  const kMax = net ? net.distribution[net.distribution.length - 1].k : 10;
  const yLo = net ? 10 ** Math.floor(Math.log10(1 / net.nodes)) : 1e-5;

  return (
    <ModulePage
      slug="parables"
      lede="Several parables turn on numbers: five talents, two and one; one sheep in a hundred; two small coins. Counting does not explain a parable. But it can show what is surprising in it."
      assumptions={[
        'The talents: the two trading servants earn the same rate in every period, and the buried talent does not change. The parable gives no rate and no length of time, so both sliders are illustrative.',
        'The Matthew effect: the network grows one node at a time. Each newcomer brings a fixed number of links and attaches them to existing nodes with probability proportional to the links those nodes already have. A newcomer may by chance link twice to the same node.',
        'The network starts as a small star. The power-law exponent is estimated from the best-connected nodes only, by maximum likelihood.',
        'The widow\'s mite: the widow gives 2 mites out of 2, as the text says. The text gives no figures for the rich, so those are illustrative.',
      ]}
      limits={[
        'The parables are not lessons in finance or network science. The arithmetic shows the shape of the story, not its meaning.',
        'The Matthew effect model shows that inequality can arise from one simple rule, with no difference in merit. It does not show that real inequality has this cause, or that it is just or unjust.',
        'The lost sheep and the widow\'s mite are labelled Structure. The numbers match the passages, and they prove nothing about them.',
      ]}
      sources={SOURCES}
    >
      <ErrorNote message={talents.error ?? sheep.error ?? mite.error ?? job.error} />

      <Section
        label="Model"
        title="The talents"
        intro="Three servants receive five talents, two and one. Two of them trade. One buries his talent in the ground."
        controls={
          <>
            <h3>Trading</h3>
            <SliderField label="Gain per period" value={rate} min={0} max={1} step={0.01} display={formatPercent(rate, 3)} onChange={(value) => set({ rate: tidy(value, 3) })} />
            <SliderField label="Periods" value={periods} min={1} max={50} step={1} display={formatInt(periods)} hint="The text says only: after a long time." onChange={(value) => set({ periods: value })} />
            <p className="note">
              Both values are <Illustrative />. The parable gives neither.
            </p>
          </>
        }
      >
        <Scripture
          text="And unto one he gave five talents, to another two, and to another one; to every man according to his several ability; and straightway took his journey."
          reference="Matthew 25:15"
        />
        {t ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Money grows" value={`× ${formatNumber(t.factor, { digits: 3, style: 'plain' })}`} sub={`At ${formatPercent(t.rate, 3)} for ${formatInt(t.periods)} periods`} />
                <Stat
                  big
                  label="Periods to double"
                  value={t.doubling_periods === null ? 'Never' : formatNumber(t.doubling_periods, { digits: 3, style: 'plain' })}
                  sub={`To double in ${formatInt(t.periods)} periods takes ${formatPercent(t.rate_to_double, 3)} a period`}
                />
                <Stat big label="Gap, first to last" value={`${talentsText(t.gap_start)} → ${talentsText(t.gap_end)}`} sub="Talents between the first servant and the third, at the start and after the reckoning" />
              </div>
            </div>
            <ChartCard
              title="Three servants over time"
              description="Talents held by each servant while the master is away."
              height={300}
              summary={
                <>
                  At {formatPercent(t.rate, 3)} a period for {formatInt(t.periods)} periods, five talents become{' '}
                  {talentsText(t.stages[1].five)} and two become {talentsText(t.stages[1].two)}. The buried talent stays
                  at 1. In the parable itself both traders exactly double their money: 5 becomes{' '}
                  {formatInt(t.parable.five)} and 2 becomes {formatInt(t.parable.two)}.
                </>
              }
              actions={<ResultActions rows={t.rows} filename="talents.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={t.rows} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="period" type="number" domain={[0, t.periods]} allowDecimals={false} tick={CHART.tick} label={{ value: 'Period', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }} />
                  <YAxis tick={CHART.tick} width={48} tickFormatter={(value: number) => formatNumber(value, { digits: 3, style: 'plain' })} />
                  <Tooltip {...TOOLTIP} formatter={(value: number, name: string) => [`${talentsText(value)} talents`, name]} labelFormatter={(value: number) => `Period ${value}`} />
                  <Line dataKey="five" name="Five talents, traded" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <Line dataKey="two" name="Two talents, traded" stroke={CHART.teal} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <Line dataKey="one_buried" name="One talent, buried" stroke={CHART.amber} strokeWidth={3} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>Five talents, traded</span>
              </li>
              <li style={{ color: CHART.teal }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>Two talents, traded</span>
              </li>
              <li style={{ color: CHART.amber }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>One talent, buried</span>
              </li>
            </ul>
            <div className="card stack">
              <h3 className="card-title">The reckoning</h3>
              <div className="table-wrap">
                <table className="table table-cards">
                  <caption className="sr-only">Talents held by each servant at three moments.</caption>
                  <thead>
                    <tr>
                      <th scope="col">Moment</th>
                      <th scope="col" className="right">
                        First servant
                      </th>
                      <th scope="col" className="right">
                        Second servant
                      </th>
                      <th scope="col" className="right">
                        Third servant
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {t.stages.map((stage) => (
                      <tr key={stage.stage}>
                        <th scope="row">{stage.stage}</th>
                        <td className="right" data-label="First">
                          <span className="num">{talentsText(stage.five)}</span>
                        </td>
                        <td className="right" data-label="Second">
                          <span className="num">{talentsText(stage.two)}</span>
                        </td>
                        <td className="right" data-label="Third">
                          <span className="num">{talentsText(stage.one)}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="note">At the reckoning the master takes the buried talent and gives it to the first servant (Matthew 25:28).</p>
            </div>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        label="Model"
        title="The Matthew effect"
        intro="The sociologist Robert Merton named the rich-get-richer pattern after the verse below. A very simple rule produces it. Newcomers to a network prefer to link to those who already have many links."
        controls={
          <>
            <h3>The network</h3>
            <SliderField
              label="Nodes"
              value={nodes}
              min={100}
              max={100000}
              scale="log"
              display={formatInt(nodes)}
              onChange={(value) => set({ nodes: Math.round(Number(value.toPrecision(2))) })}
            />
            <SliderField label="Links per newcomer" value={m} min={1} max={5} step={1} display={formatInt(m)} onChange={(value) => set({ m: value })} />
            <NumberField label="Seed" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed grows the same network." onChange={(value) => set({ seed: value })} />
          </>
        }
      >
        <Scripture
          text="For unto every one that hath shall be given, and he shall have abundance: but from him that hath not shall be taken away even that which he hath."
          reference="Matthew 25:29"
        />
        {job.status === 'running' && !net ? <ProgressBar value={job.progress} label="Growing the network" /> : null}
        {net ? (
          <>
            <div className="card">
              <div className="grid-4" aria-live="polite">
                <Stat
                  label={`Nodes with only ${net.m} ${net.m === 1 ? 'link' : 'links'}`}
                  value={formatPercent(net.min_degree_share, 3)}
                  sub={`Theory for a large network: ${formatPercent(net.min_degree_theory, 3)}`}
                />
                <Stat label="Best-connected node" value={`${formatInt(net.max_degree)} links`} sub={`The average node has ${formatNumber(net.mean_degree, { digits: 3, style: 'plain' })}`} />
                <Stat label="Top 1% of nodes hold" value={formatPercent(net.top_percent_share, 3)} sub="Of all link ends" />
                <Stat label="Gini coefficient" value={formatFixed(net.gini, 3)} sub="0 is perfect equality, 1 is one node holding all" />
              </div>
            </div>
            <ChartCard
              title="How many nodes have how many links"
              description="Both axes are logarithmic. A straight line on this chart is a power law."
              height={340}
              summary={
                <>
                  In a network of {formatInt(net.nodes)} nodes, {formatPercent(net.min_degree_share, 3)} have only{' '}
                  {net.m} {net.m === 1 ? 'link' : 'links'}, while one node has {formatInt(net.max_degree)}. The first 1% of
                  nodes to arrive hold {formatPercent(net.earliest_percent_share, 3)} of all link ends: arriving early
                  matters more than anything else in this model.
                  {net.fit.alpha !== null && net.fit.standard_error !== null
                    ? ` The fitted power-law exponent is ${formatFixed(net.fit.alpha, 2)} (standard error ${formatFixed(net.fit.standard_error, 2)}), from the ${formatInt(net.fit.tail_nodes)} nodes with at least ${formatInt(net.fit.k_min)} links. Theory gives ${formatFixed(net.theory_exponent, 0)} for very large networks.`
                    : ''}
                </>
              }
              actions={<ResultActions rows={net.distribution} filename="matthew-effect-degrees.csv" params={params} />}
            >
              {/* Screen readers get the summary below and the CSV instead of the drawing. */}
              <div className="chart-quiet" aria-hidden="true">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={net.distribution} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                    <CartesianGrid stroke={CHART.grid} />
                    <XAxis
                      dataKey="k"
                      type="number"
                      scale="log"
                      domain={[net.m, kMax]}
                      ticks={[net.m, ...powerTicks(net.m + 1, kMax)]}
                      tick={CHART.tick}
                      tickFormatter={(value: number) => formatInt(value)}
                      label={{ value: 'Links per node', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                    />
                    <YAxis
                      type="number"
                      scale="log"
                      domain={[yLo, 1]}
                      ticks={powerTicks(yLo, 1)}
                      allowDataOverflow
                      tick={CHART.tick}
                      width={52}
                      tickFormatter={(value: number) => formatPowerOfTen(Math.log10(value), 1)}
                    />
                    <Tooltip
                      {...TOOLTIP}
                      formatter={(value: number, name: string) => [formatNumber(value, { digits: 3 }), name]}
                      labelFormatter={(value: number) => `${formatInt(value)} links`}
                    />
                    <Line dataKey="theory" name="Theory" stroke={CHART.grey} strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
                    <Line dataKey="fit" name="Fitted power law" stroke={CHART.amber} strokeWidth={2.5} dot={false} isAnimationActive={false} connectNulls={false} />
                    <Scatter dataKey="share" name="Share of nodes" fill={CHART.navy} isAnimationActive={false} shape={<circle r={2.6} />} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>Share of nodes with that many links</span>
              </li>
              <li style={{ color: CHART.amber }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>Fitted power law</span>
              </li>
              <li style={{ color: CHART.grey }}>
                <i className="dash" />
                <span style={{ color: 'var(--ink-2)' }}>Theory</span>
              </li>
            </ul>
            <p className="callout">
              Every node follows the same rule and none is more able than another. The inequality comes from timing
              and chance alone. That is what the model shows, and all it shows.
            </p>
          </>
        ) : (
          <Loader label="Growing the network" />
        )}
      </Section>

      <Section label="Structure" title="The lost sheep" intro="One sheep in a hundred is missing. The shepherd leaves the ninety-nine and goes after the one.">
        {sheep.data ? (
          <div className="grid-2">
            <div className="card stack-lg">
              <div className="flock" role="img" aria-label={`${sheep.data.flock} dots. ${sheep.data.lost} is highlighted.`}>
                {Array.from({ length: sheep.data.flock }, (_, i) => (
                  <i key={i} className={i === 73 ? 'lost' : undefined} />
                ))}
              </div>
              <div className="grid-2">
                <Stat label="Lost" value={`${formatInt(sheep.data.lost)} in ${formatInt(sheep.data.flock)}`} sub={formatPercent(sheep.data.lost_share, 2)} />
                <Stat label="Safe" value={formatInt(sheep.data.safe)} sub={formatPercent(sheep.data.safe_share, 2)} />
              </div>
            </div>
            <div className="card stack">
              <Scripture
                text="What man of you, having an hundred sheep, if he lose one of them, doth not leave the ninety and nine in the wilderness, and go after that which is lost, until he find it?"
                reference="Luke 15:4"
              />
              <p className="prose">
                By the numbers, the one is {formatPercent(sheep.data.lost_share, 2)} of the flock. A careful accountant
                would stay with the {formatInt(sheep.data.safe)}. The parable is striking because the shepherd does not
                count that way. The arithmetic shows what is being set aside. It does not tell us whether to set it
                aside.
              </p>
            </div>
          </div>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        label="Structure"
        title="The widow's mite"
        intro="Rich people give large sums. A poor widow gives two small coins. Who gave more depends on how you count."
        controls={
          <>
            <h3>A rich giver</h3>
            <SliderField
              label="Wealth, in mites"
              value={wealth}
              min={100}
              max={1e7}
              scale="log"
              display={formatInt(Math.round(wealth))}
              onChange={(value) => set({ wealth: Number(value.toPrecision(2)) })}
            />
            <SliderField
              label="Share given"
              value={share}
              min={0.001}
              max={1}
              scale="log"
              display={formatPercent(share, 2)}
              onChange={(value) => set({ share: Number(value.toPrecision(2)) })}
            />
            <p className="note">
              Both values are <Illustrative />. The text gives no figures for the rich.
            </p>
          </>
        }
      >
        {g ? (
          <>
            <div className="card stack-lg">
              <div className="stack">
                <h3 className="card-title">By amount</h3>
                <div className="compare">
                  <CompareBar label="The widow" value={g.widow.gift} max={Math.max(g.widow.gift, g.rich.gift)} text={`${formatInt(g.widow.gift)} mites`} colour={CHART.amber} />
                  <CompareBar label="A rich giver" value={g.rich.gift} max={Math.max(g.widow.gift, g.rich.gift)} text={`${formatInt(Math.round(g.rich.gift))} mites`} colour={CHART.navy} />
                </div>
              </div>
              <div className="stack">
                <h3 className="card-title">By share of what they had</h3>
                <div className="compare">
                  <CompareBar label="The widow" value={g.widow.share} max={1} text={formatPercent(g.widow.share, 3)} colour={CHART.amber} />
                  <CompareBar label="A rich giver" value={g.rich.share} max={1} text={formatPercent(g.rich.share, 2)} colour={CHART.navy} />
                </div>
              </div>
              <p className="prose" aria-live="polite">
                The rich giver gives {formatNumber(g.absolute_ratio, { digits: 3, style: 'plain' })} times as much money.
                {g.relative_ratio !== null && g.relative_ratio > 1
                  ? ` The widow gives ${formatNumber(g.relative_ratio, { digits: 3, style: 'plain' })} times as large a share of what she has.`
                  : ' Here the rich giver also gives everything, as the widow does.'}{' '}
                She is left with {formatInt(g.widow.left)} mites. The rich giver is left with {formatInt(Math.round(g.rich.left))}. To
                match her, the rich giver would have to give all {formatInt(Math.round(g.rich_gift_to_match))}.
              </p>
              <div className="actions">
                <ResultActions
                  rows={[
                    { giver: 'The widow', gift_mites: g.widow.gift, wealth_mites: g.widow.wealth, share: g.widow.share, left_mites: g.widow.left },
                    { giver: 'A rich giver (illustrative)', gift_mites: g.rich.gift, wealth_mites: g.rich.wealth, share: g.rich.share, left_mites: g.rich.left },
                  ]}
                  filename="widows-mite.csv"
                  params={params}
                />
              </div>
            </div>
            <Scripture
              text="Verily I say unto you, That this poor widow hath cast more in, than all they which have cast into the treasury: For all they did cast in of their abundance; but she of her want did cast in all that she had, even all her living."
              reference="Mark 12:43-44"
            />
          </>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
