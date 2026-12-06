import { useState } from 'react';
import type { CSSProperties } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, SelectField, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatInt, formatLarge, formatNumber, formatPercent } from '../../utils/format';
import type { CoverageResponse, ExamplesResponse, GottResponse } from './types';
import './doomsday.css';

const DEFAULTS = { t: 200000, unit: 'years', c: 0.95, w: 1, trials: 100000, seed: 1 };
type Unit = 'years' | 'months' | 'days';
const UNITS: { value: Unit; label: string }[] = [
  { value: 'years', label: 'Years' },
  { value: 'months', label: 'Months' },
  { value: 'days', label: 'Days' },
];

const STATIC_SOURCES: Source[] = [
  {
    citation: 'Bostrom, N. (2002). Anthropic Bias: Observation Selection Effects in Science and Philosophy. Routledge.',
    note: 'A full treatment of the reference class problem and the Self-Indication Assumption.',
  },
  {
    citation: 'Leslie, J. (1996). The End of the World: The Science and Ethics of Human Extinction. Routledge.',
    note: 'The philosophical form of the Doomsday Argument.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

function amount(value: number): string {
  if (value >= 1e6) return formatLarge(value, 3);
  if (value >= 100) return formatInt(Math.round(value));
  return formatNumber(value, { digits: 3, style: 'plain' });
}

const multiple = (value: number) => formatNumber(value, { digits: 3, style: 'plain' });

export default function DoomsdayPage() {
  const [p, set] = useUrlState(DEFAULTS);
  // Where the reader places themselves in the lifetime, as a share of it that is over.
  const [here, setHere] = useState(0.5);
  const tPast = clamp(p.t, 0.001, 1e12);
  const unit: Unit = UNITS.some((option) => option.value === p.unit) ? (p.unit as Unit) : 'years';
  const c = clamp(p.c, 0.5, 0.99);
  const windowShare = clamp(p.w, 0.05, 1);
  const trials = Math.round(clamp(p.trials, 1000, 500000));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const params = { t: tPast, unit, c, w: windowShare, trials, seed };

  const gott = useApi<GottResponse>('/doomsday/gott', { t_past: tPast, c });
  const check = useApi<CoverageResponse>('/doomsday/coverage', { c, window: windowShare, trials, seed }, { debounceMs: 200 });
  const examples = useApi<ExamplesResponse>('/doomsday/examples');
  const g = gott.data;
  const hereInside = g ? here >= g.position_low && here <= g.position_high : true;
  const k = check.data;
  const ninetyFive = g?.table.find((row) => row.confidence === 0.95);
  const sources: Source[] = [
    ...(examples.data ? [{ citation: examples.data.source.citation, url: examples.data.source.url, note: 'The delta-t argument and both worked examples.' }] : []),
    ...STATIC_SOURCES,
  ];

  return (
    <ModulePage
      slug="doomsday"
      lede="How long will something last, if all you know is how long it has lasted so far? One short argument gives a surprisingly definite answer. It is clever, it is simple, and it may well be wrong."
      assumptions={[
        'You meet the thing at a moment that is in no way special within its lifetime. Every moment of its life is equally likely to be the one at which you look.',
        'You know nothing else about it: not what it is, not why it exists, not what usually happens to things of its kind.',
        'The bounds leave out equal chances at both ends. At 95 per cent confidence, 2.5 per cent of observers are too early and 2.5 per cent are too late.',
        'The check by simulation gives things random lifetimes and observes each one once. The same seed gives the same result.',
      ]}
      limits={[
        'It does not predict the end of the world, or the end of anything. It turns one assumption into a range. If the assumption fails, so does the range.',
        'It does not use any actual knowledge. We know a great deal about walls, species and stars, and that knowledge should count for more than this argument.',
        'It is labelled Structure. The arithmetic is exact, but whether you are a random observer of the human story is a question of philosophy, not of mathematics.',
        'It has no bearing on what scripture says about the end. The verse quoted here makes the opposite claim: that the time is not known.',
      ]}
      sources={sources}
    >
      <ErrorNote message={gott.error ?? check.error ?? examples.error} />

      <Section
        title="How long will it last?"
        intro="Enter how long something has existed. If you are seeing it at a random moment of its life, you are probably not at the very beginning or the very end."
        controls={
          <>
            <h3>So far</h3>
            <NumberField label="It has lasted" value={tPast} min={0.001} max={1e12} onChange={(value) => set({ t: value })} />
            <SelectField label="Unit" value={unit} options={UNITS} onChange={(value) => set({ unit: value })} />
            <SliderField label="Confidence" value={c} min={0.5} max={0.99} step={0.01} display={formatPercent(c, 2)} onChange={(value) => set({ c: tidy(value, 3) })} />
            {examples.data ? (
              <div className="field">
                <span className="field-label">Gott's examples</span>
                <div className="row">
                  {examples.data.examples.map((example) => (
                    <button
                      key={example.id}
                      type="button"
                      className={`btn btn-small${example.t_past === tPast && example.confidence === c && unit === example.unit ? ' btn-primary' : ''}`}
                      aria-pressed={example.t_past === tPast && example.confidence === c && unit === example.unit}
                      onClick={() => set({ t: example.t_past, c: example.confidence, unit: example.unit })}
                    >
                      {example.name}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}
          </>
        }
      >
        {g ? (
          <>
            <div className="card stack-lg">
              <div className="range" aria-live="polite">
                <Stat big label="It will last at least" value={amount(g.low)} sub={`more ${unit}: the past ÷ ${multiple(g.high_factor)}`} />
                <Stat big label="And at most" value={amount(g.high)} sub={`more ${unit}: the past × ${multiple(g.high_factor)}`} />
              </div>
              <p className="prose">
                With {formatPercent(g.confidence, 2)} confidence, if the assumption holds. Something that has lasted{' '}
                {amount(g.t_past)} {unit} is as likely as not to last another {amount(g.median_future)} {unit}.
              </p>
              <div className="actions">
                <ResultActions rows={g.table.map((row) => ({ past: g.t_past, unit, ...row }))} filename="doomsday-bounds.csv" params={params} />
              </div>
            </div>
            <div className="card stack-lg">
              <h3 className="card-title">Why: where are you in its lifetime?</h3>
              <p className="prose">
                If the moment is random, you are probably somewhere in the dark part of its life, and not in the
                first or last {formatPercent(g.position_low, 2)}.
              </p>
              <div className="life">
                <div className="life-bar" role="img" aria-label={`A lifetime from start to end. The middle ${formatPercent(g.confidence, 2)} is marked.`}>
                  <div className="tail" style={{ width: `${g.position_low * 100}%` }} />
                  <div className="middle" style={{ width: `${g.confidence * 100}%` }}>
                    {formatPercent(g.confidence, 2)}
                  </div>
                  <div className="tail" style={{ width: `${g.position_low * 100}%` }} />
                </div>
                <label className="life-here" style={{ '--here': `${here * 100}%` } as CSSProperties}>
                  <span className="life-you" aria-hidden="true">
                    You
                  </span>
                  <span className="sr-only">Where you are in its lifetime</span>
                  <input
                    type="range"
                    min={0.01}
                    max={0.99}
                    step={0.01}
                    value={here}
                    aria-valuetext={`${formatPercent(here, 2)} of its life is over`}
                    onChange={(event) => setHere(Number(event.target.value))}
                  />
                </label>
                <div className="life-ends">
                  <span>Its beginning</span>
                  <span>Its end</span>
                </div>
              </div>
              <p className={`life-read ${hereInside ? 'holds' : 'fails'}`} aria-live="polite">
                Drag the marker. If you are here, {formatPercent(here, 2)} of its life is over, and it will last another{' '}
                <strong>
                  {amount((g.t_past * (1 - here)) / here)} {unit}
                </strong>
                . {hereInside ? 'That is inside the range above: the prediction holds.' : 'That is outside the range above: the prediction fails.'}
              </p>
              <div className="life-notes">
                <div>
                  At the left edge, {formatPercent(g.position_low, 2)} of its life is over. The future is{' '}
                  {multiple(g.high_factor)} times the past.
                </div>
                <div>
                  At the right edge, {formatPercent(g.position_high, 3)} is over. The future is the past divided by{' '}
                  {multiple(g.high_factor)}.
                </div>
              </div>
            </div>
            <div className="card stack">
              <h3 className="card-title">The bounds at standard confidence levels</h3>
              <div className="table-wrap">
                <table className="table table-cards">
                  <caption className="sr-only">Bounds on the future duration at four confidence levels.</caption>
                  <thead>
                    <tr>
                      <th scope="col">Confidence</th>
                      <th scope="col" className="right">
                        Factor
                      </th>
                      <th scope="col" className="right">
                        At least
                      </th>
                      <th scope="col" className="right">
                        At most
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {g.table.map((row) => (
                      <tr key={row.confidence}>
                        <th scope="row">{formatPercent(row.confidence, 2)}</th>
                        <td className="right" data-label="Factor">
                          <span className="num">{multiple(row.high_factor)}</span>
                        </td>
                        <td className="right" data-label="At least">
                          <span className="num">
                            {amount(row.low)} {unit}
                          </span>
                        </td>
                        <td className="right" data-label="At most">
                          <span className="num">
                            {amount(row.high)} {unit}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="note">The lower bound is the past divided by the factor. The upper bound is the past multiplied by it.</p>
            </div>
            {examples.data ? (
              <div className="grid-2">
                {examples.data.examples.map((example) => (
                  <div className="card stack" key={example.id}>
                    <h3 className="card-title">{example.name}</h3>
                    <p className="prose">
                      {example.detail} At {formatPercent(example.confidence, 2)} confidence the argument gives between{' '}
                      {amount(example.low)} and {amount(example.high)} more {example.unit}.
                    </p>
                    {example.outcome ? (
                      <p className="prose">
                        {example.outcome}{' '}
                        <span className={`status ${example.held ? 'status-good' : 'status-bad'}`}>{example.held ? 'Inside the range' : 'Outside the range'}</span>
                      </p>
                    ) : (
                      <p className="prose">No one can check this one.</p>
                    )}
                  </div>
                ))}
              </div>
            ) : null}
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Does it work?"
        intro="The argument can be tested. Give many things random lifetimes, look at each one once, make the prediction, and count how often it comes true."
        controls={
          <>
            <h3>The observer</h3>
            <SliderField
              label="Arrives within the first"
              value={windowShare}
              min={0.05}
              max={1}
              step={0.05}
              display={formatPercent(windowShare, 2)}
              hint="100% means any moment of the lifetime is equally likely, as the argument assumes. Lower values mean the observer tends to arrive early."
              onChange={(value) => set({ w: tidy(value, 3) })}
            />
            <SliderField label="Things observed" value={trials} min={1000} max={500000} scale="log" display={formatInt(trials)} onChange={(value) => set({ trials: Math.round(Number(value.toPrecision(2))) })} />
            <NumberField label="Seed" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed gives the same result." onChange={(value) => set({ seed: value })} />
          </>
        }
      >
        {k ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Predictions that came true" value={formatPercent(k.simulated, 3)} sub={`Promised: ${formatPercent(k.confidence, 2)}. Exact value for this observer: ${formatPercent(k.exact, 3)}`} />
                <Stat big label="Ended sooner" value={formatPercent(k.ended_sooner, 2)} sub="The thing ended before the lower bound" />
                <Stat big label="Lasted longer" value={formatPercent(k.lasted_longer, 2)} sub="The thing outlived the upper bound" />
              </div>
            </div>
            <ChartCard
              title="Where the observer stood, and whether the prediction held"
              description="Each bar is a slice of the lifetime, from its beginning on the left to its end on the right."
              height={280}
              summary={
                k.window >= 1 ? (
                  <>
                    When observers arrive at random moments, {formatPercent(k.simulated, 3)} of predictions come true,
                    as promised. The failures are exactly the observers who arrived in the first or the last{' '}
                    {formatPercent((1 - k.confidence) / 2, 2)} of the lifetime. The arithmetic is sound. Everything
                    rests on the assumption.
                  </>
                ) : (
                  <>
                    When observers always arrive within the first {formatPercent(k.window, 2)} of the lifetime, only{' '}
                    {formatPercent(k.simulated, 3)} of predictions come true, against a promise of{' '}
                    {formatPercent(k.confidence, 2)}. Things last longer than predicted {formatPercent(k.lasted_longer, 2)} of
                    the time. The argument fails when the moment of observation is special.
                  </>
                )
              }
              actions={<ResultActions rows={k.histogram} filename="doomsday-check.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={k.histogram} margin={{ top: 8, right: 12, bottom: 18, left: 0 }} barCategoryGap={2}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="position"
                    type="number"
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tick={CHART.tick}
                    tickFormatter={(value: number) => formatPercent(value, 2)}
                    label={{ value: 'Share of the lifetime already over', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                  />
                  <YAxis tick={CHART.tick} width={52} tickFormatter={(value: number) => formatInt(value)} />
                  <Tooltip
                    {...TOOLTIP}
                    cursor={{ fill: 'rgba(31, 56, 100, 0.05)' }}
                    formatter={(value: number, name: string) => [formatInt(value), name]}
                    labelFormatter={(value: number) => `Around ${formatPercent(value, 2)} of the lifetime`}
                  />
                  <Bar dataKey="correct" name="Prediction held" stackId="1" fill={CHART.navy} isAnimationActive={false} />
                  <Bar dataKey="wrong" name="Prediction failed" stackId="1" fill={CHART.amber} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>Prediction held</span>
              </li>
              <li style={{ color: CHART.amber }}>
                <i className="dot" />
                <span style={{ color: 'var(--ink-2)' }}>Prediction failed</span>
              </li>
            </ul>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section title="The main criticisms" intro="The arithmetic is not in dispute. The argument stands or falls on whether you may treat yourself as a random sample, and of what.">
        <div className="grid-3">
          <div className="card stack">
            <h3 className="card-title">The reference class problem</h3>
            <p className="prose">
              A random sample of what? All humans? All mammals? All thinking beings? All people who have heard of
              this argument? Each choice gives a different past, and so a different prediction. The argument does not
              say which class is right, and no one has found a rule that does.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">The Self-Indication Assumption</h3>
            <p className="prose">
              Your existence is itself evidence. If many people will ever live, there are more chances for you to be
              one of them. On this view a long future is more likely from the start, and that cancels the shift
              towards an early end. Whether the assumption is right is still argued.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">It ignores what we know</h3>
            <p className="prose">
              The same formula gives the same answer for a wall, a species and a star of equal age. Real predictions
              use real knowledge. Seen at a wedding, a marriage one hour old is not expected to end within{' '}
              {ninetyFive ? multiple(ninetyFive.high_factor) : 'a few'} hours. The moment of observation was not random.
            </p>
          </div>
        </div>
        <Scripture text="But of that day and hour knoweth no man, no, not the angels of heaven, but my Father only." reference="Matthew 24:36" />
      </Section>
    </ModulePage>
  );
}
