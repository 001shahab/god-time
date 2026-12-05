import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, Segmented, Stat, Switch } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { useElementWidth } from '../../hooks/useElementWidth';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import {
  formatFixed,
  formatHoursMinutes,
  formatNumber,
  formatPercent,
  formatYears,
} from '../../utils/format';
import { Timeline } from './Timeline';
import type {
  ConstantsResponse,
  ConvertResponse,
  CurveResponse,
  EventRow,
  EventsResponse,
  MappingResponse,
} from './types';
import './six-days.css';

const DEFAULTS = { A: 13.8, r: 2, dir: 'd', x: 3, scale: 'linear', compare: false };

const PAPER: Source = {
  citation:
    'Anbarjafari, G. Six Days and Thirteen Billion Years: A Lorentz-Invariant Reconciliation of Biblical and Cosmological Time.',
  url: 'https://philarchive.org/rec/ANBSDA',
};

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

const STATUS_CLASS: Record<EventRow['status'], string> = {
  aligns: 'status status-good',
  'does not align': 'status status-bad',
  'no counterpart': 'status status-neutral',
};

function listNames(names: string[]): string {
  if (names.length <= 1) return names.join('');
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

export default function SixDays() {
  const [p, set, reset] = useUrlState(DEFAULTS);
  const A = clamp(p.A, 13, 14.5);
  const r = clamp(p.r, 1.1, 4);
  const model = { A, r };
  const direction = p.dir === 'c' ? 'c' : 'd';
  const x = direction === 'c' ? clamp(p.x, 0, A) : clamp(p.x, 0, 6);
  const allParams = { A, r, dir: direction, x, scale: p.scale, compare: p.compare };

  const mapping = useApi<MappingResponse>('/time/mapping', model);
  const constants = useApi<ConstantsResponse>('/time/constants', model);
  const eventsApi = useApi<EventsResponse>('/time/events', model);
  const curve = useApi<CurveResponse>('/time/curve', model);
  const convert = useApi<ConvertResponse>(
    '/time/convert',
    direction === 'c' ? { ...model, cosmic_gyr: x } : { ...model, divine_days: x },
    { post: true, debounceMs: 0 },
  );
  const [barRef, barWidth] = useElementWidth<HTMLDivElement>();

  const days = mapping.data?.days;
  const events = eventsApi.data?.events;
  const c = constants.data;
  const conv = convert.data;
  const error = mapping.error ?? constants.error ?? eventsApi.error ?? curve.error ?? convert.error;

  const longest = days ? days.reduce((a, b) => (b.duration_gyr > a.duration_gyr ? b : a)) : undefined;
  const shareText = longest
    ? longest.share_of_total > 0.5
      ? 'more than half of cosmic history'
      : `${formatPercent(longest.share_of_total)} of cosmic history`
    : '';

  const comparable = events?.filter((event) => event.status !== 'no counterpart') ?? [];
  const aligned = comparable.filter((event) => event.status === 'aligns');
  const strained = comparable.filter((event) => event.status === 'does not align');
  const inLastDay = events?.filter((event) => event.model_day === 6) ?? [];

  const sources: Source[] = [
    PAPER,
    ...(events ?? []).map((event) => event.source),
    ...(mapping.data ? [mapping.data.schroeder.source] : []),
  ].filter((source, index, all) => all.findIndex((s) => s.citation === source.citation) === index);

  const logScale = p.scale === 'log';
  const curvePoints = (curve.data?.points ?? []).filter((point) => !logScale || point.cosmic_gyr > 0);
  const schroeder = mapping.data?.schroeder;
  const widest = schroeder && mapping.data ? Math.max(schroeder.total_gyr, mapping.data.total_gyr) : 1;

  return (
    <ModulePage
      slug="six-days"
      lede="Genesis counts six days. Cosmology counts about 13.8 billion years. The author's model reads these as two clocks for one history, and lets each day last twice as long, in cosmic time, as the day before."
      assumptions={[
        'The six days follow one another and do not overlap.',
        'The end of day 6 is set to the present age of the universe, A. The default is 13.8 billion years. The Planck 2018 result is 13.797, plus or minus 0.023.',
        'Each day lasts r times as long, in cosmic time, as the day before. The published model uses r = 2. This doubling rule is a choice. Physics does not require it.',
        'One year is 365.25 days.',
        'The "divine frame" is pictured as a clock moving very close to the speed of light. This is a modelling picture, not a statement about the nature of God.',
        'Events are placed by their measured dates. Which Genesis day speaks of the same kind of thing is a reading of the text.',
      ]}
      limits={[
        'It does not prove that Genesis is a scientific account, and it does not prove the opposite. The paper itself calls the mapping a model, not a proof.',
        'The mapping is fixed by two end points only: the beginning and now. It is not fitted to the events. With r = 2 most dated events fall in day 6, not in the Genesis day that mentions them.',
        'It does not remove differences of order. In Genesis, plants (day 3) come before the Sun (day 4).',
        'Another rule for the day lengths gives another mapping. Schroeder’s model, shown below, runs the opposite way.',
      ]}
      sources={sources}
    >
      <ErrorNote message={error} />

      <Section
        title="Two clocks"
        intro="The top track is the divine clock: six equal days. The bottom track is the cosmic clock, drawn to scale. The bands show how each day stretches."
        controls={
          <>
            <h3>The model</h3>
            <SliderField
              label="Cosmic age A"
              value={A}
              min={13}
              max={14.5}
              step={0.01}
              display={`${formatFixed(A, 2)} billion years`}
              onChange={(value) => set({ A: tidy(value), x: direction === 'c' ? Math.min(x, value) : x })}
            />
            <SliderField
              label="Ratio r between days"
              value={r}
              min={1.1}
              max={4}
              step={0.1}
              display={`× ${formatFixed(r, 1)}`}
              hint="How many times longer each day is than the one before."
              onChange={(value) => set({ r: tidy(value, 3) })}
            />
            <Stat label="Number of days" value="6" sub="Fixed by Genesis 1" />
            {r !== 2 ? (
              <p className="callout warn">
                Exploring a variation. The author's published model uses r = 2.
              </p>
            ) : null}
            <button type="button" className="btn" onClick={reset}>
              Reset to the published model
            </button>
          </>
        }
      >
        {days && events ? (
          <ChartCard
            title="Six days, drawn twice"
            description="Numbered pins are dated events. The orange line is the moment set in the converter below."
            summary={
              longest ? (
                <>
                  Day {longest.day} spans {formatNumber(longest.duration_gyr)} billion years,{' '}
                  {shareText}. Day 1 spans {formatNumber(days[0].duration_gyr)} billion years.{' '}
                  {inLastDay.length} of the {events.length} dated events fall in day 6.
                </>
              ) : null
            }
            actions={
              <ResultActions
                rows={days.map((day) => ({
                  day: day.day,
                  genesis: day.genesis.headline,
                  reference: day.genesis.reference,
                  start_gyr: day.start_gyr,
                  end_gyr: day.end_gyr,
                  duration_gyr: day.duration_gyr,
                }))}
                filename="six-days-mapping.csv"
                params={allParams}
              />
            }
          >
            <Timeline
              days={days}
              events={events}
              age={A}
              marker={conv ? { divine: conv.divine_days, cosmic: conv.cosmic_gyr } : undefined}
            />
          </ChartCard>
        ) : (
          <Loader />
        )}

        <div className="card stack-lg">
          <div className="chart-head" style={{ marginBottom: 0 }}>
            <div>
              <h3>Time converter</h3>
              <p>Move either slider. The other clock follows.</p>
            </div>
            <div className="actions">
              <ResultActions
                rows={
                  conv
                    ? [
                        {
                          divine_days: conv.divine_days,
                          day: conv.divine.day,
                          hours: conv.divine.hours,
                          minutes: conv.divine.minutes,
                          cosmic_gyr: conv.cosmic_gyr,
                          years_ago: conv.years_ago,
                          nearest_event: conv.nearest_event.name,
                        },
                      ]
                    : undefined
                }
                filename="six-days-conversion.csv"
                params={allParams}
              />
            </div>
          </div>
          {conv ? (
            <>
              <div className="converter-readout" aria-live="polite">
                <Stat
                  big
                  label="Divine clock"
                  value={`Day ${conv.divine.day}, ${formatHoursMinutes(conv.divine.hours, conv.divine.minutes)}`}
                  sub={`${formatFixed(conv.divine_days, 4)} days from the beginning`}
                />
                <span className="converter-equals" aria-hidden="true">
                  =
                </span>
                <Stat
                  big
                  label="Cosmic clock"
                  value={formatYears(conv.cosmic_years)}
                  sub={`after the Big Bang, ${formatYears(Math.max(0, conv.years_ago))} ago`}
                />
              </div>
              <SliderField
                label="Divine time"
                value={direction === 'd' ? x : conv.divine_days}
                min={0}
                max={6}
                step={0.0005}
                display={`Day ${conv.divine.day}, ${formatHoursMinutes(conv.divine.hours, conv.divine.minutes)}`}
                onChange={(value) => set({ dir: 'd', x: tidy(value) })}
              />
              <SliderField
                label="Cosmic time"
                value={direction === 'c' ? x : conv.cosmic_gyr}
                min={0}
                max={A}
                step={0.001}
                display={`${formatFixed(conv.cosmic_gyr, 3)} billion years`}
                onChange={(value) => set({ dir: 'c', x: tidy(value) })}
              />
              <p className="callout">
                <strong>Nearest dated event: </strong>
                {conv.nearest_event.name}.{' '}
                {Math.abs(conv.nearest_event.offset_years) < 1
                  ? 'It is exactly here.'
                  : `It comes ${formatYears(Math.abs(conv.nearest_event.offset_years), 3)} ${
                      conv.nearest_event.offset_years > 0 ? 'later' : 'earlier'
                    }.`}
              </p>
            </>
          ) : (
            <Loader />
          )}
        </div>
      </Section>

      <Section
        title="The mapping curve"
        intro="One formula links the two clocks. On a linear scale it curves upward. On a logarithmic scale it is almost a straight line, which is what steady multiplication looks like."
      >
        <ChartCard
          title="Divine time against cosmic time"
          description="Dashed lines mark the end of each day."
          height={340}
          summary={
            c && days ? (
              <>
                Day 1 lasts T₀ = {formatNumber(c.t0_gyr, { digits: 4 })} billion years. By the end of
                day 3 only {formatNumber(days[2].end_gyr)} billion years have passed. The curve reaches{' '}
                {formatFixed(A, 2)} billion years at the end of day 6.
              </>
            ) : null
          }
          actions={
            <>
              <Segmented
                label="Vertical scale"
                hideLabel
                onWhite
                value={logScale ? 'log' : 'linear'}
                options={[
                  { value: 'linear', label: 'Linear' },
                  { value: 'log', label: 'Log' },
                ]}
                onChange={(value) => set({ scale: value })}
              />
              <ResultActions rows={curve.data?.points} filename="six-days-curve.csv" params={allParams} />
            </>
          }
        >
          {curve.data ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curvePoints} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                <CartesianGrid stroke={CHART.grid} vertical={false} />
                <XAxis
                  dataKey="divine_days"
                  type="number"
                  domain={[0, 6]}
                  ticks={[0, 1, 2, 3, 4, 5, 6]}
                  tick={CHART.tick}
                  label={{ value: 'Divine time (days)', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                />
                <YAxis
                  type="number"
                  scale={logScale ? 'log' : 'linear'}
                  domain={logScale ? [0.001, 20] : [0, Math.ceil(A)]}
                  ticks={logScale ? [0.001, 0.01, 0.1, 1, 10] : undefined}
                  allowDataOverflow
                  tick={CHART.tick}
                  width={52}
                  tickFormatter={(value: number) => formatNumber(value, { style: 'plain' })}
                  label={{ value: 'Billion years', angle: -90, position: 'insideLeft', offset: 12, fontSize: 12, fill: CHART.ink }}
                />
                <Tooltip
                  {...TOOLTIP}
                  formatter={(value: number) => [`${formatNumber(value, { digits: 4, style: 'plain' })} billion years`, 'Cosmic time']}
                  labelFormatter={(value: number) => `Divine time: ${formatFixed(value, 2)} days`}
                />
                {curve.data.boundaries.slice(1).map((boundary) => (
                  <ReferenceLine
                    key={boundary.day}
                    x={boundary.day}
                    stroke={CHART.grey}
                    strokeDasharray="4 4"
                  />
                ))}
                {conv ? <ReferenceLine x={conv.divine_days} stroke={CHART.amber} strokeWidth={2} /> : null}
                <Line
                  type="monotone"
                  dataKey="cosmic_gyr"
                  stroke={CHART.navy}
                  strokeWidth={3}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Loader />
          )}
        </ChartCard>
        <p className="note">
          The formula: t<sub>S</sub> = T₀ (r<sup>t</sup> − 1) / (r − 1), with T₀ = A (r − 1) / (r⁶ − 1).
          Here t is divine time in days and t<sub>S</sub> is cosmic time. With r = 2 this is the
          published form, t<sub>S</sub> = T₀ (2<sup>t</sup> − 1).
        </p>
      </Section>

      <Section
        title="How long each day lasts"
        intro="Every day is r times as long as the day before. Small differences at the start become very large by the end."
      >
        <ChartCard
          title="Cosmic length of each day"
          height={320}
          summary={
            longest && days ? (
              <>
                Day {longest.day} spans {formatNumber(longest.duration_gyr)} billion years, {shareText}.
                The six days add up to {formatFixed(mapping.data?.total_gyr ?? A, 2)} billion years.
              </>
            ) : null
          }
          actions={
            <ResultActions
              rows={days?.map((day) => ({
                day: day.day,
                duration_gyr: day.duration_gyr,
                share_of_total: day.share_of_total,
                ratio_to_previous: day.ratio_to_previous,
              }))}
              filename="six-days-durations.csv"
              params={allParams}
            />
          }
        >
          <div ref={barRef} style={{ width: '100%', height: '100%' }}>
            {days ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={days.map((day) => ({
                    name: `Day ${day.day}`,
                    duration: day.duration_gyr,
                    note:
                      day.ratio_to_previous === null
                        ? 'T₀'
                        : barWidth >= 680
                          ? `× ${formatFixed(day.ratio_to_previous, 1)} of the previous day`
                          : `×${formatFixed(day.ratio_to_previous, 1)}`,
                  }))}
                  margin={{ top: 24, right: 8, bottom: 4, left: 4 }}
                >
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="name" tick={CHART.tick} tickLine={false} />
                  <YAxis
                    tick={CHART.tick}
                    width={52}
                    label={{ value: 'Billion years', angle: -90, position: 'insideLeft', offset: 12, fontSize: 12, fill: CHART.ink }}
                  />
                  <Tooltip
                    {...TOOLTIP}
                    cursor={{ fill: 'rgba(31, 56, 100, 0.06)' }}
                    formatter={(value: number) => [`${formatNumber(value, { digits: 4, style: 'plain' })} billion years`, 'Length']}
                  />
                  <Bar dataKey="duration" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                    {days.map((day, index) => (
                      <Cell key={day.day} fill={CHART.days[index]} />
                    ))}
                    <LabelList dataKey="note" position="top" fontSize={11} fill={CHART.ink} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <Loader />
            )}
          </div>
        </ChartCard>
      </Section>

      <Section
        title="Where it fits and where it strains"
        intro="Each event is placed by its measured date, not by hand. The table then asks a plain question: does it land in the Genesis day that speaks of the same kind of thing?"
      >
        {events ? (
          <>
            <p className="callout">
              <strong>The honest count. </strong>
              With r = {formatFixed(r, 1)}, {aligned.length} of {comparable.length} comparable events
              land in the matching Genesis day ({listNames(aligned.map((event) => event.short_name))}
              ). {strained.length} do not. {listNames(inLastDay.map((event) => event.short_name))}{' '}
              {inLastDay.length === 1 ? 'falls' : 'all fall'} in day 6, because day 6 covers{' '}
              {days ? formatPercent(days[5].share_of_total) : ''} of cosmic history.
            </p>
            <div className="table-wrap">
              <table className="table table-cards" style={{ minWidth: 680 }}>
                <caption className="sr-only">
                  Dated events, the creation day each lands in under the model, and the Genesis day
                  that mentions the same kind of thing.
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Event</th>
                    <th scope="col">When</th>
                    <th scope="col">Lands in</th>
                    <th scope="col">Genesis speaks of it on</th>
                    <th scope="col">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((event) => (
                    <tr key={event.id}>
                      <th scope="row">
                        {event.name}
                        {event.uncertain ? <span className="tag pin-tag">uncertain</span> : null}
                      </th>
                      <td data-label="When">
                        <div>
                          <span className="num">{formatYears(event.years_after_big_bang)}</span> after
                          the Big Bang
                          <br />
                          <span className="note">{event.uncertainty}</span>
                        </div>
                      </td>
                      <td data-label="Lands in">
                        <div>
                          <strong className="num">Day {event.model_day}</strong>
                          <br />
                          <span className="note num">
                            {formatHoursMinutes(event.hours, event.minutes)} in
                          </span>
                        </div>
                      </td>
                      <td data-label="Genesis">
                        {event.genesis_day === null ? (
                          <span className="muted">{event.genesis_theme}</span>
                        ) : (
                          <div>
                            <strong className="num">Day {event.genesis_day}</strong>
                            <br />
                            <span className="note">{event.genesis_theme}</span>
                          </div>
                        )}
                      </td>
                      <td data-label="Status">
                        <div>
                          <span className={STATUS_CLASS[event.status]}>
                            {event.status === 'aligns' ? 'Aligns' : event.status === 'does not align' ? 'Does not align' : 'No counterpart'}
                          </span>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="actions">
              <ResultActions
                rows={events.map((event) => ({
                  id: event.id,
                  event: event.name,
                  years_after_big_bang: event.years_after_big_bang,
                  divine_days: event.divine_days,
                  lands_in_day: event.model_day,
                  genesis_day: event.genesis_day,
                  status: event.status,
                  source: event.source.citation,
                }))}
                filename="six-days-events.csv"
                params={allParams}
              />
            </div>
            <p className="prose">
              The published paper pairs the Sun and the solar system with day 4. By its own dates
              the Sun forms about {formatNumber((events.find((e) => e.id === 'sun')?.cosmic_gyr ?? 0), { digits: 3 })}{' '}
              billion years after the Big Bang, which is inside day 6. The book's Chapter 1 says so
              plainly, and so does this table. Try other values of r to see how the fit changes. No
              value puts every event in its Genesis day.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="The relativity reading"
        intro="Six days and A billion years differ by a fixed factor. In special relativity such a factor is called a Lorentz factor, written γ."
      >
        {c ? (
          <div className="card stack-lg">
            <div className="grid-3">
              <Stat label={<>Lorentz factor <span className="keep-case">γ</span></>} value={formatNumber(c.gamma)} sub="Cosmic age divided by six days" />
              <Stat
                label={<>Speed, <span className="keep-case">v/c</span></>}
                value={<span className="nines">0.{'9'.repeat(c.beta_nines)}…</span>}
                sub={`${c.beta_nines} nines after the decimal point`}
              />
              <Stat label={<>Gap to light speed, <span className="keep-case">1 − v/c</span></>} value={formatNumber(c.one_minus_beta, { digits: 2 })} />
            </div>
            <p className="callout">
              A clock moving this close to the speed of light would tick one second while about{' '}
              {formatNumber(c.years_per_moving_second)} years pass for us.
            </p>
            <p className="note">
              The gap 1 − v/c is too small for ordinary computer arithmetic, which rounds v/c to
              exactly 1. It is computed here from the series 1/(2γ²) + 1/(8γ⁴). One year is taken as{' '}
              {c.days_per_year} days.
            </p>
          </div>
        ) : (
          <Loader />
        )}
        <Scripture
          text="For a thousand years in thy sight are but as yesterday when it is past, and as a watch in the night."
          reference="Psalm 90:4"
        />
      </Section>

      <Section
        title="Another author's model"
        intro="Gerald Schroeder proposed a different mapping in The Science of God (1997). It is shown here for comparison. It is his model, not the author's."
        controls={
          <Switch
            label="Compare with Schroeder"
            checked={p.compare}
            onChange={(checked) => set({ compare: checked })}
          />
        }
      >
        {p.compare && days && schroeder ? (
          <>
            <div className="card compare-bars">
              {[
                { name: `Anbarjafari (r = ${formatFixed(r, 1)}): ${formatFixed(mapping.data?.total_gyr ?? A, 2)} billion years in total`, rows: days },
                { name: `${schroeder.author} (1997): ${formatFixed(schroeder.total_gyr, 2)} billion years in total`, rows: schroeder.days },
              ].map((model) => (
                <div className="compare-row" key={model.name}>
                  <h4>{model.name}</h4>
                  <div className="compare-track" role="img" aria-label={`${model.name}. Day lengths in billions of years: ${model.rows.map((d) => formatNumber(d.duration_gyr)).join(', ')}.`}>
                    {model.rows.map((day, index) => (
                      <div
                        key={day.day}
                        className="compare-seg"
                        style={{
                          width: `${(day.duration_gyr / widest) * 100}%`,
                          background: CHART.days[index],
                          color: index >= 4 ? '#fff' : '#111827',
                        }}
                        title={`Day ${day.day}: ${formatNumber(day.duration_gyr)} billion years`}
                      >
                        {(day.duration_gyr / widest) > 0.06 ? day.day : ''}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
              <div className="table-wrap">
                <table className="table">
                  <caption className="sr-only">Length of each day in the two models, in billions of years</caption>
                  <thead>
                    <tr>
                      <th scope="col">Day</th>
                      <th scope="col" className="right">Anbarjafari</th>
                      <th scope="col" className="right">Schroeder</th>
                    </tr>
                  </thead>
                  <tbody>
                    {days.map((day, index) => (
                      <tr key={day.day}>
                        <th scope="row">Day {day.day}</th>
                        <td className="right">{formatFixed(day.duration_gyr, 3)}</td>
                        <td className="right">{formatFixed(schroeder.days[index].duration_gyr, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="actions">
                <ResultActions
                  rows={days.map((day, index) => ({
                    day: day.day,
                    anbarjafari_gyr: day.duration_gyr,
                    schroeder_gyr: schroeder.days[index].duration_gyr,
                  }))}
                  filename="six-days-comparison.csv"
                  params={allParams}
                />
              </div>
            </div>
            <p className="callout">
              <strong>The difference in one sentence. </strong>
              In the author's model each day is {r === 2 ? 'twice' : `${formatFixed(r, 1)} times`} as
              long as the one before, so the last day is the longest. In Schroeder's model each day
              is half as long as the one before, so the first day is the longest.
            </p>
          </>
        ) : (
          <p className="note">Turn on the comparison to see both models side by side.</p>
        )}
      </Section>
    </ModulePage>
  );
}
