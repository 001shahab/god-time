import { CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber, formatYears } from '../../utils/format';
import { SpacetimeDiagram } from './SpacetimeDiagram';
import type { GammaCurveResponse, GpsResponse, TwinResponse, VerseResponse } from './types';

const DEFAULTS = { v: 0.8, T: 10 };
const MAX_BETA = 0.999999;

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

/** Speed as a fraction of c, with enough digits to tell the nines apart. */
function formatBeta(beta: number): string {
  if (beta === 0) return '0';
  const nines = -Math.log10(1 - beta);
  const places = Math.min(6, Math.max(2, Math.ceil(nines) + 1));
  const scale = 10 ** places;
  return (Math.floor(beta * scale + 1e-9) / scale).toFixed(places);
}

const SOURCES: Source[] = [
  {
    citation: 'Einstein, A. (1905). Zur Elektrodynamik bewegter Körper. Annalen der Physik 322(10), 891-921.',
    url: 'https://doi.org/10.1002/andp.19053221004',
  },
];

export default function ThousandYears() {
  const [p, set, reset] = useUrlState(DEFAULTS);
  const beta = clamp(p.v, 0, MAX_BETA);
  const years = clamp(p.T, 1, 1000);
  const params = { v: beta, T: years };

  const twinApi = useApi<TwinResponse>('/relativity/twin', params);
  const curve = useApi<GammaCurveResponse>('/relativity/gamma-curve');
  const verse = useApi<VerseResponse>('/relativity/verse');
  const gpsApi = useApi<GpsResponse>('/relativity/gps');
  const twin = twinApi.data;
  const gps = gpsApi.data;
  const v = verse.data;
  const error = twinApi.error ?? curve.error ?? verse.error ?? gpsApi.error;
  const nines = -Math.log10(1 - beta);

  return (
    <ModulePage
      slug="thousand-years"
      lede="Time is not the same for everyone. A clock that moves runs slow, and a clock high above the Earth runs fast. This is measured every day. It gives a precise shape to an old line of scripture, without proving it."
      assumptions={[
        'Special relativity holds. This is one of the best tested theories in physics.',
        'The traveller moves at one steady speed out and back. The turn-round is treated as instant.',
        'The twin at home stays in one inertial frame. That is why the two twins are not on an equal footing.',
        'The GPS figures use a circular orbit and the constants printed in Ashby (2003).',
      ]}
      limits={[
        'It does not show that God is a fast-moving observer, or that God is inside time at all. The verse is poetry about patience and eternity. The physics only shows that "one day here, a thousand years there" is not a contradiction.',
        'It does not explain how any observer could reach such speeds.',
        'It says nothing about whether the verse was meant as a statement about physics. Most readers through history have not taken it that way.',
      ]}
      sources={[...SOURCES, ...(gps ? [gps.source] : [])]}
    >
      <ErrorNote message={error} />

      <Section
        title="The twin paradox"
        intro="One twin stays at home. The other flies away and back at high speed. When they meet again, the traveller is younger. Both clocks worked perfectly."
        controls={
          <>
            <h3>The journey</h3>
            <SliderField
              label="Speed"
              value={nines}
              min={0}
              max={6}
              step={0.01}
              display={`${formatBeta(beta)} c`}
              hint="As a fraction of light speed, c. The slider adds one more 9 with each step to the right: 0.9, 0.99, 0.999."
              onChange={(value) => set({ v: tidy(clamp(1 - 10 ** -value, 0, MAX_BETA), 8) })}
            />
            <SliderField
              label="Trip length"
              value={years}
              min={1}
              max={1000}
              scale="log"
              display={`${formatNumber(years, { digits: 3, style: 'plain' })} years`}
              hint="Measured on the clock that stays at home."
              onChange={(value) => set({ T: tidy(value, 3) })}
            />
            <button type="button" className="btn" onClick={reset}>
              Reset
            </button>
          </>
        }
      >
        {twin ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Twin at home ages" value={formatYears(twin.home_years, 3)} />
                <Stat big label="Traveller ages" value={formatYears(twin.traveller_years, 3)} />
                <Stat
                  big
                  label={<>Lorentz factor <span className="keep-case">γ</span></>}
                  value={formatNumber(twin.gamma, { digits: 4, style: 'plain' })}
                  sub="How many times slower the moving clock runs"
                />
              </div>
            </div>
            <ChartCard
              title="The two journeys through spacetime"
              description="Time runs upward. Each dot is one tick of that twin's own clock."
              summary={
                <>
                  At {formatBeta(twin.beta)} of light speed, γ is{' '}
                  {formatNumber(twin.gamma, { digits: 4, style: 'plain' })}. While{' '}
                  {formatYears(twin.home_years, 3)} pass at home, the traveller lives through{' '}
                  {formatYears(twin.traveller_years, 3)} and comes back{' '}
                  {formatYears(twin.difference_years, 3)} younger than the twin who stayed.
                </>
              }
              actions={
                <ResultActions
                  rows={[
                    {
                      speed_fraction_of_c: twin.beta,
                      home_years: twin.home_years,
                      gamma: twin.gamma,
                      traveller_years: twin.traveller_years,
                      difference_years: twin.difference_years,
                      turn_distance_light_years: twin.turn_distance_light_years,
                    },
                  ]}
                  filename="twin-paradox.csv"
                  params={params}
                />
              }
            >
              <SpacetimeDiagram twin={twin} />
              <ul className="key" style={{ marginTop: 12, justifyContent: 'center' }}>
                <li style={{ color: CHART.navy }}>
                  <i /> <span>Twin at home</span>
                </li>
                <li style={{ color: CHART.teal }}>
                  <i /> <span>Traveller</span>
                </li>
                <li style={{ color: CHART.amber }}>
                  <i className="dash" /> <span>Light, at 45°</span>
                </li>
              </ul>
            </ChartCard>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="How fast is fast enough?"
        intro="At everyday speeds γ is almost exactly 1, and nobody notices. It grows without limit as the speed approaches that of light."
      >
        <ChartCard
          title="The Lorentz factor against speed"
          description="Each step to the right adds one more 9 to the speed."
          height={300}
          summary={
            twin ? (
              <>
                γ = 1 / √(1 − v²/c²). At your chosen speed γ is{' '}
                {formatNumber(twin.gamma, { digits: 4, style: 'plain' })}. At 0.999999 c it is about{' '}
                {curve.data ? formatNumber(curve.data.points[curve.data.points.length - 1].gamma, { digits: 3, style: 'plain' }) : ''}.
              </>
            ) : null
          }
          actions={<ResultActions rows={curve.data?.points} filename="lorentz-factor.csv" params={params} />}
        >
          {curve.data ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curve.data.points} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                <CartesianGrid stroke={CHART.grid} vertical={false} />
                <XAxis
                  dataKey="nines"
                  type="number"
                  domain={[0, 6]}
                  ticks={[0, 1, 2, 3, 4, 5, 6]}
                  tick={CHART.tick}
                  tickFormatter={(value: number) => (value === 0 ? '0' : `0.${'9'.repeat(value)}`)}
                  label={{ value: 'Speed (fraction of light speed)', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                />
                <YAxis
                  scale="log"
                  domain={[1, 1000]}
                  ticks={[1, 10, 100, 1000]}
                  tick={CHART.tick}
                  width={48}
                  tickFormatter={(value: number) => formatInt(value)}
                  label={{ value: 'γ', position: 'insideLeft', offset: 14, fontSize: 13, fill: CHART.ink }}
                />
                <Tooltip
                  {...TOOLTIP}
                  formatter={(value: number) => [formatNumber(value, { digits: 4, style: 'plain' }), 'γ']}
                  labelFormatter={(value: number) => `Speed: ${formatBeta(1 - 10 ** -value)} c`}
                />
                <Line type="monotone" dataKey="gamma" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                {twin ? <ReferenceDot x={nines} y={twin.gamma} r={6} fill={CHART.amber} stroke="#fff" strokeWidth={2} /> : null}
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Loader />
          )}
        </ChartCard>
      </Section>

      <Section
        title="The verse, read as a ratio"
        intro="A thousand years to one day is a ratio. Special relativity says exactly what speed gives that ratio."
      >
        <Scripture
          text="But, beloved, be not ignorant of this one thing, that one day is with the Lord as a thousand years, and a thousand years as one day."
          reference="2 Peter 3:8"
        />
        {v ? (
          <div className="card stack-lg">
            <div className="grid-3">
              <Stat label={<>Ratio, <span className="keep-case">γ</span></>} value={formatInt(v.gamma)} sub={`1,000 years of ${v.days_per_year} days, to one day`} />
              <Stat
                label={<>Speed needed, <span className="keep-case">v/c</span></>}
                value={<span className="nines">0.{'9'.repeat(v.beta_nines)}…</span>}
                sub={`${v.beta_nines} nines after the decimal point`}
              />
              <Stat label={<>Gap to light speed, <span className="keep-case">1 − v/c</span></>} value={formatNumber(v.one_minus_beta, { digits: 2 })} />
            </div>
            <p className="callout">
              <strong>Structure, not proof. </strong>
              The mathematics shows that two clocks can honestly disagree by this much. It does not
              show that the verse is about clocks.
            </p>
          </div>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Every day, in your pocket"
        intro="Satellite navigation only works because engineers correct for relativity. The clocks on GPS satellites do not keep the same time as clocks on the ground."
      >
        {gps ? (
          <div className="card stack-lg">
            <div className="grid-3">
              <Stat
                label="Weaker gravity in orbit"
                value={`+${formatFixed(gps.gravity_us_per_day, 1)} μs per day`}
                sub="The satellite clock runs fast"
              />
              <Stat
                label="Orbital speed"
                value={`−${formatFixed(gps.speed_us_per_day, 1)} μs per day`}
                sub={`The clock runs slow at ${formatFixed(gps.orbit_speed_km_s, 2)} km per second`}
              />
              <Stat
                label="Net effect"
                value={`+${formatFixed(gps.net_us_per_day, 1)} μs per day`}
                sub="Microseconds gained each day"
              />
            </div>
            <p className="callout">
              Left uncorrected, an error of {formatFixed(gps.net_us_per_day, 1)} microseconds a day
              would shift positions by about {formatFixed(gps.position_error_km_per_day, 1)} km per
              day, because light covers that distance in that time.
            </p>
            <p className="note">
              These values are computed from the constants in Ashby (2003), for an orbit of radius{' '}
              {formatInt(gps.orbit_radius_km)} km. The figures often quoted are{' '}
              {formatFixed(gps.quoted.gravity, 1)}, {formatFixed(gps.quoted.speed, 1)} and{' '}
              {formatFixed(gps.quoted.net, 1)} microseconds per day. The first differs slightly
              from the value computed here, because it depends on the exact orbit radius used.
            </p>
            <div className="actions">
              <ResultActions
                rows={[
                  {
                    gravity_us_per_day: gps.gravity_us_per_day,
                    speed_us_per_day: gps.speed_us_per_day,
                    net_us_per_day: gps.net_us_per_day,
                    position_error_km_per_day: gps.position_error_km_per_day,
                  },
                ]}
                filename="gps-clock-offsets.csv"
                params={params}
              />
            </div>
          </div>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
