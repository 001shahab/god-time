import { Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { barEndLabel, CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Illustrative, Scripture, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { useElementWidth } from '../../hooks/useElementWidth';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber, formatPercent, formatPowerOfTen, formatProbability } from '../../utils/format';
import type { BirthdayResponse, CensusResponse, LargeNumbersResponse, LittlewoodResponse, PropertiesResponse } from './types';
import './numbers.css';

const DEFAULTS = { n: 153, limit: 1000, g: 23, trials: 20000, seed: 1, rate: 1, hours: 8, lp: -6, lN: 9.9 };
const QUICK = [153, 666, 7, 12, 40, 144, 1000];

const SOURCES: Source[] = [
  {
    citation: 'Diaconis, P. and Mosteller, F. (1989). Methods for studying coincidences. Journal of the American Statistical Association 84, 853-861.',
    url: 'https://doi.org/10.1080/01621459.1989.10478847',
    note: 'The law of truly large numbers: with a large enough sample, any outrageous thing is likely to happen.',
  },
  {
    citation: "Littlewood, J. E. (1986). Littlewood's Miscellany, edited by B. Bollobás. Cambridge University Press.",
    note: 'The source of the reasoning behind what is now called Littlewood\'s law.',
  },
  {
    citation: 'Dyson, F. (2004). One in a million. The New York Review of Books, 25 March 2004.',
    note: 'States the law in its popular form: about one miracle a month.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

function people(log10: number): string {
  const value = 10 ** log10;
  if (value >= 1e9) return `${formatNumber(value / 1e9, { digits: 2, style: 'plain' })} billion`;
  if (value >= 1e6) return `${formatNumber(value / 1e6, { digits: 2, style: 'plain' })} million`;
  return formatInt(Math.round(value));
}

function CensusChart({ rows }: { rows: CensusResponse['per_property'] }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const narrow = width > 0 && width < 460;
  return (
    <div ref={ref} style={{ width: '100%', height: '100%' }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: narrow ? 44 : 64, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={CHART.grid} horizontal={false} />
          <XAxis type="number" tick={CHART.tick} tickCount={narrow ? 3 : 5} tickFormatter={(value: number) => formatInt(value)} />
          <YAxis
            type="category"
            dataKey="name"
            tick={{ ...CHART.tick, fontSize: narrow ? 10.5 : 11.5 }}
            width={narrow ? 112 : 150}
            tickLine={false}
            axisLine={false}
            interval={0}
          />
          <Bar dataKey="count" fill={CHART.navyLight} radius={[0, 5, 5, 0]} isAnimationActive={false} barSize={16}>
            <LabelList dataKey="count" content={(labelProps) => barEndLabel({ ...labelProps, value: formatInt(Number(labelProps.value)) })} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function NumbersPage() {
  const [p, set] = useUrlState(DEFAULTS);
  const n = Math.round(clamp(p.n, 1, 1_000_000));
  const limit = Math.round(clamp(p.limit, 100, 1_000_000));
  const group = Math.round(clamp(p.g, 2, 100));
  const trials = Math.round(clamp(p.trials, 100, 200_000));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const rate = clamp(p.rate, 0.1, 10);
  const hours = clamp(p.hours, 1, 24);
  const lp = clamp(p.lp, -12, -1);
  const lN = clamp(p.lN, 0, 10);
  const params = { n, limit, g: group, trials, seed, rate, hours, lp, lN };

  const props = useApi<PropertiesResponse>('/numbers/properties', { n });
  const census = useApi<CensusResponse>('/numbers/census', { limit });
  const birthday = useApi<BirthdayResponse>('/numbers/birthday', { n: group, trials, seed }, { debounceMs: 200 });
  const little = useApi<LittlewoodResponse>('/numbers/littlewood', { rate, hours });
  const large = useApi<LargeNumbersResponse>('/numbers/large-numbers', { lp, lN });
  const error = props.error ?? census.error ?? birthday.error ?? little.error ?? large.error;
  const held = props.data?.properties.filter((row) => row.holds) ?? [];
  const missed = props.data?.properties.filter((row) => !row.holds) ?? [];
  const c = census.data;
  const bd = birthday.data;

  return (
    <ModulePage
      slug="numbers"
      lede="Scripture is full of numbers, and some of them have striking properties. 153 is one. 666 is another. Before reading meaning into a number, it helps to ask how many numbers are striking in some way."
      assumptions={[
        'The list of properties is fixed in advance and is the same for every number. It is a selection. A longer list would make even more numbers look special.',
        'Palindromes and repeated digits depend on writing numbers in base ten, which is a human convention.',
        'The birthday problem assumes 365 equally likely birthdays and no twins.',
        "Littlewood's law uses his own rough assumptions: one event a second for eight alert hours a day, and a miracle defined as a one in a million event.",
      ]}
      limits={[
        'A numerology warning. A mathematical property of a number tells us nothing about what an author meant by it. With enough properties to choose from, almost any number can be made to look significant.',
        'It does not show that the numbers in scripture are meaningless. Ancient authors did use numbers symbolically. That is a question for history and literature, and counting cannot settle it.',
        'It does not show that remarkable events never happen. It shows that remarkable-looking events are expected by chance, more often than intuition suggests.',
      ]}
      sources={SOURCES}
    >
      <ErrorNote message={error} />

      <Section
        title="What is special about this number?"
        intro="Enter any whole number up to one million. It is tested against a fixed list of fourteen properties."
        controls={
          <>
            <h3>The number</h3>
            <NumberField label="A whole number" value={n} min={1} max={1_000_000} integer onChange={(value) => set({ n: value })} />
            <div className="row">
              {QUICK.map((value) => (
                <button
                  key={value}
                  type="button"
                  className={`btn btn-small${value === n ? ' btn-primary' : ''}`}
                  aria-pressed={value === n}
                  onClick={() => set({ n: value })}
                >
                  {formatInt(value)}
                </button>
              ))}
            </div>
          </>
        }
      >
        {props.data ? (
          <div className="card stack-lg">
            <div className="numbers-head" aria-live="polite">
              <span className="numbers-big">{formatInt(props.data.n)}</span>
              <span className="muted">
                has {props.data.count} of the {props.data.total} properties
              </span>
            </div>
            {held.length > 0 ? (
              <ul className="numbers-list">
                {held.map((row) => (
                  <li key={row.id}>
                    <strong>{row.name}</strong>
                    <span>{row.detail}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="prose">None of the listed properties holds. On this list, most numbers are like this one.</p>
            )}
            <p className="note">Not on this number's list: {missed.map((row) => row.name.toLowerCase()).join(', ')}.</p>
            <div className="actions">
              <ResultActions
                rows={props.data.properties.map((row) => ({ n: props.data?.n, property: row.name, holds: row.holds, detail: row.detail }))}
                filename={`number-${props.data.n}.csv`}
                params={params}
              />
            </div>
          </div>
        ) : (
          <Loader />
        )}
        <div className="grid-2">
          <Scripture
            text="Simon Peter went up, and drew the net to land full of great fishes, an hundred and fifty and three: and for all there were so many, yet was not the net broken."
            reference="John 21:11"
          />
          <Scripture
            text="Here is wisdom. Let him that hath understanding count the number of the beast: for it is the number of a man; and his number is Six hundred threescore and six."
            reference="Revelation 13:18"
          />
        </div>
      </Section>

      <Section
        title="The honesty step"
        intro="153 and 666 are remarkable. But how many numbers would have looked remarkable if they had appeared instead?"
        controls={
          <>
            <h3>The range</h3>
            <SliderField
              label="Count the numbers from 1 to"
              value={limit}
              min={100}
              max={1_000_000}
              scale="log"
              display={formatInt(limit)}
              onChange={(value) => set({ limit: Math.round(Number(value.toPrecision(2))) })}
            />
          </>
        }
      >
        {c ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Have at least one property" value={formatInt(c.with_any)} sub={`of the ${formatInt(c.limit)} numbers: ${formatPercent(c.share)}`} />
                <Stat big label="Not counting primes" value={formatInt(c.with_any_besides_prime)} sub="Have some property other than being prime" />
                <Stat big label="Have two or more" value={formatInt(c.with_two_or_more)} sub="Doubly special" />
              </div>
            </div>
            <ChartCard
              title="How many numbers have each property"
              description={`Counted among the numbers from 1 to ${formatInt(c.limit)}.`}
              height={440}
              summary={
                <>
                  Between 1 and {formatInt(c.limit)}, {formatInt(c.with_any)} numbers ({formatPercent(c.share)}) have at
                  least one of the {c.properties_tested} properties. That is about one number in{' '}
                  {formatInt(Math.max(1, Math.round(1 / c.share)))}. A longer list of properties would catch even
                  more.
                </>
              }
              actions={<ResultActions rows={c.per_property} filename="numbers-census.csv" params={params} />}
            >
              <CensusChart rows={c.per_property} />
            </ChartCard>
            <p className="callout warn">
              <strong>A numerology warning. </strong>
              In this range {formatPercent(c.share, 2)} of all numbers have a notable property. So
              finding one in a text is weak evidence of hidden meaning. The property was found
              after the number was chosen, from a list that could always be made longer.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="The birthday problem"
        intro="Coincidences are more common than they feel. In a small group, a shared birthday is likely, because every pair of people is a chance for a match."
        controls={
          <>
            <h3>The group</h3>
            <SliderField label="People in the room" value={group} min={2} max={100} step={1} display={formatInt(group)} onChange={(value) => set({ g: value })} />
            <SliderField
              label="Simulated rooms"
              value={trials}
              min={1000}
              max={200_000}
              scale="log"
              display={formatInt(trials)}
              hint="Each simulated room draws random birthdays and checks for a match."
              onChange={(value) => set({ trials: Math.round(Number(value.toPrecision(2))) })}
            />
            <NumberField label="Seed" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed gives the same simulation." onChange={(value) => set({ seed: value })} />
          </>
        }
      >
        {bd ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Exact probability" value={formatProbability(bd.exact)} sub="Of at least one shared birthday" />
                <Stat big label="Simulated" value={formatProbability(bd.simulated)} sub={`${formatInt(bd.trials)} rooms, seed ${bd.seed}`} />
                <Stat big label="Pairs of people" value={formatInt(bd.pairs)} sub="Each pair is one chance of a match" />
              </div>
            </div>
            <ChartCard
              title="Chance of a shared birthday"
              description="The exact probability for every group size from 1 to 100."
              height={300}
              summary={
                <>
                  With {formatInt(bd.group)} people the exact probability of a shared birthday is{' '}
                  {formatProbability(bd.exact)}. The simulation gives {formatProbability(bd.simulated)}, within the
                  expected sampling error of about {formatNumber(bd.standard_error, { digits: 2 })}. The chance passes
                  one half at 23 people.
                </>
              }
              actions={<ResultActions rows={bd.curve} filename="birthday-problem.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={bd.curve} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="group" type="number" domain={[0, 100]} ticks={[0, 20, 40, 60, 80, 100]} tick={CHART.tick} label={{ value: 'People in the room', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }} />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={CHART.tick} width={44} />
                  <Tooltip {...TOOLTIP} formatter={(value: number) => [formatProbability(value), 'Probability']} labelFormatter={(value: number) => `${value} people`} />
                  <ReferenceLine y={0.5} stroke={CHART.grey} strokeDasharray="4 4" />
                  <Line dataKey="probability" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <ReferenceDot x={bd.group} y={bd.exact} r={6} fill={CHART.amber} stroke="#fff" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="A miracle a month"
        intro="The mathematician J. E. Littlewood reasoned that anyone who pays attention should expect a one in a million event about once a month."
        controls={
          <>
            <h3>Littlewood's assumptions</h3>
            <SliderField label="Events noticed per second" value={rate} min={0.1} max={10} scale="log" display={formatNumber(rate, { digits: 2 })} onChange={(value) => set({ rate: tidy(value, 2) })} />
            <SliderField label="Alert hours per day" value={hours} min={1} max={24} step={0.5} display={formatFixed(hours, 1)} onChange={(value) => set({ hours: value })} />
            <h3>Truly large numbers</h3>
            <SliderField label="Chance per person" value={lp} min={-12} max={-1} step={0.1} display={`1 in ${formatPowerOfTen(-lp)}`} onChange={(value) => set({ lp: tidy(value, 3) })} />
            <SliderField
              label="People (illustrative)"
              value={lN}
              min={0}
              max={10}
              step={0.1}
              display={people(lN)}
              onChange={(value) => set({ lN: tidy(value, 3) })}
            />
          </>
        }
      >
        {little.data && large.data ? (
          <>
            <div className="card stack-lg">
              <h3 className="card-title">Littlewood's law</h3>
              <div className="grid-3" aria-live="polite">
                <Stat label="Events per day" value={formatInt(Math.round(little.data.events_per_day))} sub={`${formatNumber(rate, { digits: 2 })} a second for ${formatFixed(hours, 1)} hours`} />
                <Stat big label="One miracle every" value={`${formatNumber(little.data.days_per_miracle, { digits: 3 })} days`} sub="A miracle here means a one in a million event" />
                <Stat label="Miracles per year" value={formatNumber(little.data.miracles_per_year, { digits: 3 })} />
              </div>
            </div>
            <div className="card stack-lg">
              <h3 className="card-title">The law of truly large numbers</h3>
              <div className="grid-2" aria-live="polite">
                <Stat
                  big
                  label="Expected number of people it happens to"
                  value={
                    <>
                      {large.data.expected >= 100 ? formatInt(Math.round(large.data.expected)) : formatNumber(large.data.expected, { digits: 2 })}{' '}
                      <Illustrative />
                    </>
                  }
                  sub={`A 1 in ${formatPowerOfTen(-lp)} event, among ${people(lN)} people`}
                />
                <Stat big label="Chance it happens to someone" value={formatProbability(large.data.at_least_one)} />
              </div>
              <p className="callout">
                With a large enough number of chances, any outrageous thing is likely to happen
                (Diaconis and Mosteller 1989). A story that begins "what are the odds?" usually
                leaves out how many other things could have happened and would have been told
                instead.
              </p>
              <div className="actions">
                <ResultActions
                  rows={[
                    {
                      events_per_day: little.data.events_per_day,
                      days_per_miracle: little.data.days_per_miracle,
                      chance_per_person: 10 ** lp,
                      people: 10 ** lN,
                      expected: large.data.expected,
                      chance_someone: large.data.at_least_one,
                    },
                  ]}
                  filename="littlewood.csv"
                  params={params}
                />
              </div>
            </div>
          </>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
