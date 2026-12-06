import { useEffect } from 'react';
import { Area, AreaChart, CartesianGrid, ComposedChart, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Illustrative, Scripture, Segmented, Stat } from '../../components/Controls';
import { PlayMove } from '../../experience/PlayMove';
import { FoldLadder } from './FoldLadder';
import './mustard-seed.css';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader, ProgressBar } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { useJob } from '../../hooks/useJob';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatLarge, formatNumber, formatPercent, formatPowerOfTen, superscript } from '../../utils/format';
import type { AncestorsResult, CurvesResponse, FoldingResponse } from './types';

const DEFAULTS = { td: 1, lK: 6, scale: 'linear', k: 42, n: 2000, seed: 1 };

const STATIC_SOURCES: Source[] = [
  {
    citation: 'Verhulst, P.-F. (1838). Notice sur la loi que la population suit dans son accroissement. Correspondance mathématique et physique 10, 113-121.',
    note: 'The logistic growth curve.',
  },
  {
    citation: 'Chang, J. T. (1999). Recent common ancestors of all present-day individuals. Advances in Applied Probability 31, 1002-1026.',
    url: 'https://doi.org/10.1239/aap/1029955256',
    note: 'The random-mating model and its two limits.',
  },
  {
    citation: 'Rohde, D. L. T., Olson, S. and Chang, J. T. (2004). Modelling the recent common ancestry of all living humans. Nature 431, 562-566.',
    url: 'https://doi.org/10.1038/nature02842',
    note: 'Adds geography and migration to the model.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));
const plain = (value: number, digits = 3) => formatNumber(value, { digits, style: 'plain' });

/** A length given in kilometres, written in the unit that suits its size. */
function distance(km: number): string {
  const mm = km * 1e6;
  if (mm < 1000) return `${plain(mm)} mm`;
  if (km < 1) return `${plain(km * 1000)} m`;
  if (km < 1e6) return `${plain(km)} km`;
  return `${formatLarge(km, 3)} km`;
}

const days = (value: number, digits = 3) => `${plain(value, digits)} ${Number(plain(value, digits)) === 1 ? 'day' : 'days'}`;

/** Round tick positions from 0 up to max: 0, 5, 10, 15, 20. */
function niceTicks(max: number, target = 5): number[] {
  const raw = max / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((value) => value >= raw) ?? raw;
  const ticks: number[] = [];
  for (let value = 0; value <= max + 1e-9; value += step) ticks.push(Number(value.toPrecision(12)));
  return ticks;
}

const powerTicks = (lo: number, hi: number, every = 1) => {
  const ticks: number[] = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.floor(Math.log10(hi) + 1e-9); e += every) ticks.push(10 ** e);
  return ticks;
};

export default function MustardSeedPage() {
  const [p, set] = useUrlState(DEFAULTS);
  const td = clamp(p.td, 0.1, 100);
  const lK = clamp(p.lK, 1, 12);
  const capacity = 10 ** lK;
  const logScale = p.scale === 'log';
  const folds = Math.round(clamp(p.k, 0, 60));
  const n = Math.round(clamp(p.n, 100, 20000));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const params = { td, lK, scale: logScale ? 'log' : 'linear', k: folds, n, seed };

  const curves = useApi<CurvesResponse>('/growth/curves', { td, K: capacity });
  const folding = useApi<FoldingResponse>('/growth/folding', { k: folds });
  const job = useJob<AncestorsResult>('ancestors');
  const { run } = job;
  useEffect(() => {
    const timer = window.setTimeout(() => run({ n, seed }), 300);
    return () => window.clearTimeout(timer);
  }, [n, seed, run]);

  const c = curves.data;
  const f = folding.data;
  const a = job.result;
  const moon = f?.landmarks.find((mark) => mark.id === 'moon');
  const sun = f?.landmarks.find((mark) => mark.id === 'sun');
  const sources: Source[] = [
    ...STATIC_SOURCES,
    ...(f?.landmarks.map((mark) => ({ citation: mark.source.citation, url: mark.source.url, note: `${mark.name}: ${mark.detail}` })) ?? []),
  ];
  const curveRows = c
    ? c.rows.map((row) => ({ ...row, exponential: logScale ? row.exponential : Math.min(row.exponential, c.capacity * 3) }))
    : [];
  const sweep = a?.sweep.map((row) => ({ ...row, x: row.n }));
  const last = a?.history[a.history.length - 1];

  return (
    <ModulePage
      slug="mustard-seed"
      lede="The smallest of seeds becomes a tree. Doubling is the mathematics behind that image: slow at first, then startling. This page follows doubling in three places: a growing population, a folded sheet of paper, and your own family tree."
      assumptions={[
        'Growth curves: both start from one unit and share the same doubling time. The logistic curve adds one thing, a carrying capacity that growth cannot pass. The doubling time and the capacity are illustrative.',
        'Paper folding: the sheet is 0.1 mm thick and each fold exactly doubles the stack. Distances come from the cited sources.',
        'Common ancestors: the population has a constant size. Every person has two parents, drawn at random from the whole previous generation. There is no geography, no marriage pattern and no migration.',
        'The ancestor simulation is random. The same seed gives the same result.',
      ]}
      limits={[
        'No real sheet of paper can be folded 42 times. This is arithmetic about doubling, not a claim about paper.',
        'Real people do not choose partners at random from the whole world. The random-mating model gives the fastest possible mixing, so real common ancestors lie further back than it suggests.',
        'A common ancestor of everyone is a fact about family trees. It is not a first human, not a single first couple, and not evidence for or against one.',
        'The parable is about the kingdom of heaven. The mathematics of growth illustrates its image and proves nothing about its subject.',
      ]}
      sources={sources}
    >
      <ErrorNote message={curves.error ?? folding.error ?? job.error} />

      <Section
        title="Growth without limit, and with one"
        intro="Something that doubles again and again soon outgrows any container. In nature, growth slows as it nears a limit. The two curves start together and then part."
        controls={
          <>
            <h3>Growth</h3>
            <SliderField label="Doubling time" value={td} min={0.1} max={100} scale="log" display={days(td, 2)} onChange={(value) => set({ td: tidy(value, 2) })} />
            <SliderField label="Carrying capacity" value={lK} min={1} max={12} step={0.1} display={formatPowerOfTen(lK, 2)} hint="The largest size the surroundings can support." onChange={(value) => set({ lK: tidy(value, 3) })} />
            <Segmented
              label="Vertical axis"
              value={logScale ? 'log' : 'linear'}
              options={[
                { value: 'linear', label: 'Linear' },
                { value: 'log', label: 'Log' },
              ]}
              onChange={(value) => set({ scale: value })}
            />
            <p className="note">
              Both values are <Illustrative />.
            </p>
          </>
        }
      >
        <Scripture
          text="The kingdom of heaven is like to a grain of mustard seed, which a man took, and sowed in his field: Which indeed is the least of all seeds: but when it is grown, it is the greatest among herbs, and becometh a tree, so that the birds of the air come and lodge in the branches thereof."
          reference="Matthew 13:31-32"
        />
        {c ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Doublings to reach the limit" value={plain(c.doublings_to_capacity)} sub={`From 1 to ${formatPowerOfTen(lK, 2)}: ${days(c.exponential_reaches_capacity)}`} />
                <Stat big label="Limited growth is halfway at" value={days(c.midpoint_time)} sub="After this it slows down" />
                <Stat big label="And nearly full at" value={days(c.near_capacity_time)} sub="99% of the carrying capacity" />
              </div>
            </div>
            <ChartCard
              title="Exponential and logistic growth"
              description={logScale ? 'On a log axis, steady doubling is a straight line.' : 'The exponential curve leaves the top of the chart.'}
              height={320}
              summary={
                <>
                  Doubling every {days(td, 2)}, unchecked growth passes {formatPowerOfTen(lK, 2)} after{' '}
                  {days(c.exponential_reaches_capacity)}. The logistic curve follows it closely at first, reaches
                  half the capacity at {days(c.midpoint_time)}, and then levels off. By day{' '}
                  {plain(c.rows[c.rows.length - 1].time)} unchecked growth would be{' '}
                  {formatNumber(c.exponential_at_end / c.capacity, { digits: 2 })} times the capacity.
                </>
              }
              actions={<ResultActions rows={c.rows} filename="growth-curves.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curveRows} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="time"
                    type="number"
                    domain={[0, c.rows[c.rows.length - 1].time]}
                    ticks={niceTicks(c.rows[c.rows.length - 1].time)}
                    tick={CHART.tick}
                    tickFormatter={(value: number) => plain(value, 2)}
                    label={{ value: 'Days', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                  />
                  {logScale ? (
                    <YAxis
                      type="number"
                      scale="log"
                      domain={[1, 10 ** Math.ceil(Math.log10(c.exponential_at_end))]}
                      ticks={powerTicks(1, c.exponential_at_end * 10, Math.ceil(Math.log10(c.exponential_at_end) / 6))}
                      tick={CHART.tick}
                      width={52}
                      tickFormatter={(value: number) => formatPowerOfTen(Math.log10(value), 1)}
                    />
                  ) : (
                    <YAxis type="number" domain={[0, c.capacity * 1.25]} allowDataOverflow tick={CHART.tick} width={64} tickFormatter={(value: number) => formatNumber(value, { digits: 2 })} />
                  )}
                  <Tooltip
                    {...TOOLTIP}
                    formatter={(value: number, name: string) => [formatNumber(value, { digits: 3 }), name]}
                    labelFormatter={(value: number) => `Day ${plain(value)}`}
                  />
                  <ReferenceLine y={c.capacity} stroke={CHART.grey} strokeDasharray="4 4" label={{ value: 'Carrying capacity', position: 'insideTopLeft', fontSize: 11, fill: CHART.ink }} />
                  <Line dataKey="exponential" name="Exponential" stroke={CHART.amber} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <Line dataKey="logistic" name="Logistic" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.amber }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>Exponential: no limit</span>
              </li>
              <li style={{ color: CHART.navy }}>
                <i />
                <span style={{ color: 'var(--ink-2)' }}>Logistic: levels off at the carrying capacity</span>
              </li>
            </ul>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Folding paper to the Moon"
        intro="Fold a sheet of paper in half and it is twice as thick. Fold it again and it is four times as thick. How many folds until the stack reaches the Moon?"
        controls={
          <>
            <h3>Folds</h3>
            <SliderField label="Number of folds" value={folds} min={0} max={60} step={1} display={formatInt(folds)} onChange={(value) => set({ k: value })} />
            {sun ? <PlayMove label="Fold it, from one sheet" from={{ k: 0 }} to={{ k: sun.folds_needed }} ms={8000} /> : null}
            <div className="row">
              {[10, 20, 30, 42, 51].map((value) => (
                <button key={value} type="button" className={`btn btn-small${value === folds ? ' btn-primary' : ''}`} aria-pressed={value === folds} onClick={() => set({ k: value })}>
                  {value}
                </button>
              ))}
            </div>
          </>
        }
      >
        {f && moon && sun ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label={`Thickness after ${formatInt(f.folds)} folds`} value={distance(f.thickness_km)} sub={`${plain(f.paper_thickness_mm)} mm × 2${superscript(f.folds)}`} />
                <Stat big label="Layers of paper" value={formatLarge(f.layers, 3)} />
                <Stat
                  big
                  label="Compared with the Moon"
                  value={moon.reached ? 'Past it' : formatPercent(moon.ratio, 2)}
                  sub={moon.reached ? `${plain(moon.ratio)} times the distance of ${formatInt(moon.distance_km)} km` : `Of the ${formatInt(moon.distance_km)} km to the Moon`}
                />
              </div>
            </div>
            <div className="fold-pair">
            <FoldLadder folding={f} distance={distance} />
            <ChartCard
              title="Thickness of the folded stack"
              description="The vertical axis is logarithmic: each step up is a thousand times thicker."
              height={320}
              summary={
                <>
                  A sheet {plain(f.paper_thickness_mm)} mm thick, folded {formatInt(moon.folds_needed)} times, is{' '}
                  {distance(moon.thickness_at_folds_km)} thick, beyond the Moon at {formatInt(moon.distance_km)} km. It
                  takes {formatInt(sun.folds_needed)} folds to pass the Sun. At {formatInt(f.folds)} folds the stack is{' '}
                  {distance(f.thickness_km)}.
                </>
              }
              actions={<ResultActions rows={f.rows} filename="paper-folding.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={f.rows} margin={{ top: 14, right: 16, bottom: 18, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="folds" type="number" domain={[0, 60]} ticks={[0, 10, 20, 30, 40, 50, 60]} tick={CHART.tick} label={{ value: 'Folds', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }} />
                  <YAxis
                    type="number"
                    scale="log"
                    domain={[1e-7, 1e12]}
                    ticks={[1e-6, 1e-3, 1, 1e3, 1e6, 1e9, 1e12]}
                    tick={CHART.tick}
                    width={64}
                    tickFormatter={(value: number) => distance(value)}
                  />
                  <Tooltip {...TOOLTIP} formatter={(value: number) => [distance(value), 'Thickness']} labelFormatter={(value: number) => `${value} folds`} />
                  <ReferenceLine y={moon.distance_km} stroke={CHART.grey} strokeDasharray="4 4" label={{ value: 'The Moon', position: 'insideTopLeft', fontSize: 11, fill: CHART.ink }} />
                  <ReferenceLine y={sun.distance_km} stroke={CHART.grey} strokeDasharray="4 4" label={{ value: 'The Sun', position: 'insideTopLeft', fontSize: 11, fill: CHART.ink }} />
                  <Line dataKey="thickness_km" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <ReferenceDot x={f.folds} y={f.thickness_km} r={6} fill={CHART.amber} stroke="#fff" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
            </div>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="The ancestor of everyone"
        intro="Doubling runs backwards too. You have two parents, four grandparents, eight great-grandparents. Soon your family tree needs more people than were alive, so it must overlap with everyone else's."
        controls={
          <>
            <h3>The population</h3>
            <SliderField
              label="People per generation"
              value={n}
              min={100}
              max={20000}
              scale="log"
              display={formatInt(n)}
              onChange={(value) => set({ n: Math.round(Number(value.toPrecision(2))) })}
            />
            <NumberField label="Seed" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed gives the same family trees." onChange={(value) => set({ seed: value })} />
          </>
        }
      >
        {job.status === 'running' ? <ProgressBar value={job.progress} label="Tracing family trees" /> : null}
        {a && last && sweep ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="First ancestor of everyone" value={formatInt(a.T)} sub={`Generations back. Chang's limit for large populations: ${plain(a.chang_T)}`} />
                <Stat big label="All share the same ancestors" value={formatInt(a.U)} sub={`Generations back. Chang's limit for large populations: ${plain(a.chang_U)}`} />
                <Stat big label="At that point" value={formatPercent(last.all, 3)} sub={`Are ancestors of everyone alive. The other ${formatPercent(last.none, 3)} have no living descendants.`} />
              </div>
            </div>
            <ChartCard
              title="Going back in time"
              description={`A population of ${formatInt(a.n)}. Each band is a share of the people alive that many generations ago.`}
              height={320}
              summary={
                <>
                  Going back {formatInt(a.T)} generations, the first person appears who is an ancestor of all{' '}
                  {formatInt(a.n)} people alive today. By {formatInt(a.U)} generations back, everyone is either an
                  ancestor of all living people ({formatPercent(last.all, 3)}) or of none ({formatPercent(last.none, 3)}).
                  From then on, all living people have exactly the same ancestors.
                </>
              }
              actions={<ResultActions rows={a.history} filename="common-ancestors.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={a.history} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="generation" type="number" domain={[0, a.U]} ticks={niceTicks(a.U)} tick={CHART.tick} label={{ value: 'Generations back', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }} />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={CHART.tick} width={44} tickFormatter={(value: number) => formatPercent(value, 2)} />
                  <Tooltip {...TOOLTIP} formatter={(value: number, name: string) => [formatPercent(value, 3), name]} labelFormatter={(value: number) => `${value} generations back`} />
                  <Area dataKey="all" name="Ancestor of everyone" stackId="1" stroke="#fff" fill={CHART.navy} fillOpacity={0.95} isAnimationActive={false} />
                  <Area dataKey="some" name="Ancestor of some" stackId="1" stroke="#fff" fill={CHART.navyLight} fillOpacity={0.7} isAnimationActive={false} />
                  <Area dataKey="none" name="Ancestor of no one alive" stackId="1" stroke="#fff" fill="#d5dbe6" fillOpacity={1} isAnimationActive={false} />
                  <ReferenceLine x={a.T} stroke={CHART.amber} strokeDasharray="4 4" />
                </AreaChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>Ancestor of everyone alive</span>
              </li>
              <li style={{ color: CHART.navyLight }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>Ancestor of some</span>
              </li>
              <li style={{ color: '#b9c1cf' }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>No living descendants</span>
              </li>
              <li style={{ color: CHART.amber }}>
                <i className="dash" />
                <span style={{ color: 'var(--ink-2)' }}>First ancestor of everyone</span>
              </li>
            </ul>
            <ChartCard
              title="Bigger populations, barely longer waits"
              description="One simulated population at each size, beside Chang's limits for very large populations."
              height={300}
              summary={
                <>
                  The number of generations grows with the logarithm of the population: multiplying the population by
                  ten adds only about {plain(Math.log2(10), 2)} generations to the first common ancestor. Chang proved
                  that for very large populations the two times approach log₂ n and {formatFixed(a.chang.u_limit, 2)}{' '}
                  log₂ n. At these sizes the simulation runs a few generations above the second limit. For{' '}
                  {formatInt(a.n)} people: {formatInt(a.T)} against {plain(a.chang_T)}, and {formatInt(a.U)} against{' '}
                  {plain(a.chang_U)}.
                </>
              }
              actions={<ResultActions rows={a.sweep} filename="common-ancestors-by-size.csv" params={params} />}
            >
              {/* Screen readers get the summary below and the CSV instead of the drawing. */}
              <div className="chart-quiet" aria-hidden="true">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={sweep} margin={{ top: 8, right: 16, bottom: 18, left: 0 }}>
                    <CartesianGrid stroke={CHART.grid} vertical={false} />
                    <XAxis
                      dataKey="x"
                      type="number"
                      scale="log"
                      domain={[100, Math.max(200, a.n)]}
                      ticks={[100, 1000, 10000].filter((value) => value <= a.n)}
                      tick={CHART.tick}
                      tickFormatter={(value: number) => formatInt(value)}
                      label={{ value: 'People per generation', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                    />
                    <YAxis type="number" domain={[0, 'auto']} tick={CHART.tick} width={36} allowDecimals={false} />
                    <Tooltip {...TOOLTIP} formatter={(value: number, name: string) => [plain(value), name]} labelFormatter={(value: number) => `${formatInt(value)} people`} />
                    <Line dataKey="chang_T" name="Limit: log₂ n" stroke={CHART.navy} strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
                    <Line dataKey="chang_U" name={`Limit: ${formatFixed(a.chang.u_limit, 2)} log₂ n`} stroke={CHART.teal} strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
                    <Scatter dataKey="T" name="First ancestor of everyone" fill={CHART.navy} isAnimationActive={false} />
                    <Scatter dataKey="U" name="All share the same ancestors" fill={CHART.teal} isAnimationActive={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>First ancestor of everyone</span>
              </li>
              <li style={{ color: CHART.teal }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>All share the same ancestors</span>
              </li>
              <li style={{ color: CHART.grey }}>
                <i className="dash" />
                <span style={{ color: 'var(--ink-2)' }}>Chang's limits</span>
              </li>
            </ul>
          </>
        ) : (
          <Loader label="Tracing family trees" />
        )}
      </Section>

      <Section title="Family trees are not genes" intro="The result above is easy to misread. Three cautions.">
        <div className="grid-3">
          <div className="card stack">
            <h3 className="card-title">A tree is not a genome</h3>
            <p className="prose">
              A genealogical ancestor is anyone in your family tree. A genetic ancestor is one whose DNA actually
              reached you. Twenty generations back your tree has {formatInt(2 ** 20)} places, but DNA is passed on in
              a limited number of pieces. Most distant ancestors left you no DNA at all.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">Not a first couple</h3>
            <p className="prose">
              Mitochondrial Eve is the most recent woman from whom all living people descend through mothers only.
              Y-chromosomal Adam is the same for men, through fathers only. They were not a couple. Nothing requires
              them to have lived at the same time. Each lived among many other people who are also our ancestors.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">The real world mixes slowly</h3>
            <p className="prose">
              People mostly marry near home. Rohde, Olson and Chang (2004) added geography and migration to the model.
              Their simulations still place the most recent common ancestor of all living people surprisingly late,
              perhaps within the last few thousand years.
            </p>
          </div>
        </div>
      </Section>
    </ModulePage>
  );
}
