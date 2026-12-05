import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Illustrative, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber, formatPowerOfTen, formatProbability } from '../../utils/format';
import type { BayesResponse, CromwellResponse, IndependenceResponse, PassagesResponse, PresetsResponse } from './types';

const DEFAULTS = {
  lo: 0,
  h1: 0.9, n1: 0.01, h2: 0.9, n2: 0.005, h3: 0.9, n3: 0.02,
  k: 8, p: 0.1, rho: 0.3, M: 300, pm: 0.01,
};

const SOURCES: Source[] = [
  { citation: 'Good, I. J. (1950). Probability and the Weighing of Evidence. Charles Griffin.', note: 'On the weight of evidence and the deciban.' },
  { citation: 'Lindley, D. V. (1985). Making Decisions, 2nd edition. Wiley.', note: "The source of the name Cromwell's rule." },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));
const NAMES = ['Passage 1', 'Passage 2', 'Passage 3'];

export default function Prophecy() {
  const [p, set, reset] = useUrlState(DEFAULTS);
  const lo = clamp(p.lo, -12, 12);
  const prior = 1 / (1 + 10 ** -lo);
  const priorComplement = 1 / (1 + 10 ** lo);
  const passages = [
    { name: NAMES[0], p_e_given_h: clamp(p.h1, 0.01, 1), p_e_given_not_h: clamp(p.n1, 1e-6, 1) },
    { name: NAMES[1], p_e_given_h: clamp(p.h2, 0.01, 1), p_e_given_not_h: clamp(p.n2, 1e-6, 1) },
    { name: NAMES[2], p_e_given_h: clamp(p.h3, 0.01, 1), p_e_given_not_h: clamp(p.n3, 1e-6, 1) },
  ];
  const k = Math.round(clamp(p.k, 1, 50));
  const pEach = clamp(p.p, 1e-6, 0.99);
  const rho = clamp(p.rho, 0, 1);
  const M = Math.round(clamp(p.M, 1, 5000));
  const pMatch = clamp(p.pm, 1e-5, 0.5);
  const params = {
    lo, h1: passages[0].p_e_given_h, n1: passages[0].p_e_given_not_h, h2: passages[1].p_e_given_h,
    n2: passages[1].p_e_given_not_h, h3: passages[2].p_e_given_h, n3: passages[2].p_e_given_not_h,
    k, p: pEach, rho, M, pm: pMatch,
  };

  const presets = useApi<PresetsResponse>('/prophecy/presets');
  const bayes = useApi<BayesResponse>('/prophecy/bayes', { prior, passages }, { post: true });
  const b = bayes.data;
  const cromwell = useApi<CromwellResponse>(b ? '/prophecy/cromwell' : null, { db: b ? tidy(b.total_decibans, 6) : 0 });
  const indep = useApi<IndependenceResponse>('/prophecy/independence', { k, p: pEach, rho });
  const many = useApi<PassagesResponse>('/prophecy/passages', { M, p: pMatch });
  const error = presets.error ?? bayes.error ?? cromwell.error ?? indep.error ?? many.error;

  const setPassage = (index: number, key: 'h' | 'n', value: number) => {
    set({ [`${key}${index + 1}`]: tidy(value, 4) } as Partial<typeof DEFAULTS>);
  };
  const activePreset = presets.data?.presets.find((preset) =>
    preset.passages.every(
      (passage, i) =>
        Math.abs(passage.p_e_given_h - passages[i].p_e_given_h) < 1e-9 &&
        Math.abs(passage.p_e_given_not_h - passages[i].p_e_given_not_h) < 1e-9,
    ),
  );

  return (
    <ModulePage
      slug="prophecy"
      lede="How much should a fulfilled prophecy change your mind? Bayes' rule gives a clean way to keep the books. It also shows why a believer and a sceptic can look at the same passage and both be reasoning correctly."
      assumptions={[
        'H is the claim that the passages are genuine foreknowledge. The alternative covers everything else: chance, vague wording, later editing, selective reading.',
        'For each passage you judge two numbers: how likely the match is if H is true, and how likely if it is not. These are judgements. Nobody can measure them.',
        'Adding the weights treats the passages as independent pieces of evidence. If they are not, the total is too large.',
        'All preset numbers are illustrative. They live in an editable file and were chosen to match the worked example in Chapter 17.',
      ]}
      limits={[
        'It does not show that any prophecy is genuine, or that none is. The answer follows from the two numbers you put in for each passage, and people disagree about them for serious reasons.',
        'It does not tell you which passages to count. Counting only the hits and ignoring the misses inflates the result.',
        'The correlated estimate uses a simple rule of thumb. It shows the direction of the effect and little more.',
      ]}
      sources={SOURCES}
    >
      <ErrorNote message={error} />

      <Section
        title="Weighing the evidence"
        intro="Start with how plausible you find the claim. Each passage then adds or removes weight, measured in decibans. Ten decibans multiply your odds by ten."
        controls={
          <>
            <h3>Start as</h3>
            <div className="row">
              {presets.data?.presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className={`btn btn-small${activePreset?.id === preset.id ? ' btn-primary' : ''}`}
                  aria-pressed={activePreset?.id === preset.id}
                  onClick={() =>
                    set({
                      h1: preset.passages[0].p_e_given_h, n1: preset.passages[0].p_e_given_not_h,
                      h2: preset.passages[1].p_e_given_h, n2: preset.passages[1].p_e_given_not_h,
                      h3: preset.passages[2].p_e_given_h, n3: preset.passages[2].p_e_given_not_h,
                    })
                  }
                >
                  {preset.name}
                </button>
              ))}
            </div>
            {activePreset ? <p className="field-hint">{activePreset.description}</p> : null}
            <SliderField
              label="Your prior for H"
              value={lo}
              min={-12}
              max={12}
              step={0.1}
              display={formatProbability(prior, priorComplement)}
              hint="The slider stops at one in a trillion at each end. See Cromwell's rule below."
              onChange={(value) => set({ lo: tidy(value, 4) })}
            />
            {passages.map((passage, index) => (
              <div className="stack" key={passage.name}>
                <h3>
                  {passage.name} <Illustrative />
                </h3>
                <SliderField
                  label="Match, if genuine"
                  value={passage.p_e_given_h}
                  min={0.01}
                  max={1}
                  step={0.01}
                  display={formatFixed(passage.p_e_given_h, 2)}
                  onChange={(value) => setPassage(index, 'h', value)}
                />
                <SliderField
                  label="Match, if not"
                  value={passage.p_e_given_not_h}
                  min={1e-6}
                  max={1}
                  scale="log"
                  display={formatNumber(passage.p_e_given_not_h, { digits: 2 })}
                  onChange={(value) => setPassage(index, 'n', value)}
                />
              </div>
            ))}
            <button type="button" className="btn" onClick={reset}>
              Reset
            </button>
          </>
        }
      >
        {b ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="Before" value={formatProbability(b.prior, priorComplement)} sub="Your prior probability of H" />
                <Stat
                  big
                  label="Weight of evidence"
                  value={`${b.total_decibans >= 0 ? '+' : '−'}${formatFixed(Math.abs(b.total_decibans), 1)} db`}
                  sub={`Odds multiplied by ${formatPowerOfTen(b.total_likelihood_ratio_log10, 3)}`}
                />
                <Stat big label="After" value={formatProbability(b.posterior, b.posterior_complement)} sub="Your posterior probability of H" />
              </div>
            </div>
            <ChartCard
              title="Weight of each passage, in decibans"
              description="Prior odds × likelihood ratio = posterior odds. In decibans, the weights simply add."
              height={280}
              summary={
                <>
                  {b.steps.map((step) => `${step.name}: ${formatFixed(step.decibans, 1)}`).join('. ')}. Total:{' '}
                  {formatFixed(b.total_decibans, 1)} decibans, which moves a prior of{' '}
                  {formatProbability(b.prior, priorComplement)} to {formatProbability(b.posterior, b.posterior_complement)}.
                </>
              }
              actions={
                <ResultActions
                  rows={b.steps.map((step) => ({
                    passage: step.name,
                    p_e_given_h: step.p_e_given_h,
                    p_e_given_not_h: step.p_e_given_not_h,
                    likelihood_ratio: step.likelihood_ratio,
                    decibans: step.decibans,
                    cumulative_decibans: step.cumulative_decibans,
                    posterior_after: step.posterior,
                  }))}
                  filename="prophecy-weights.csv"
                  params={params}
                />
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[
                    ...b.steps.map((step) => ({ name: step.name, value: step.decibans, total: false })),
                    { name: 'Total', value: b.total_decibans, total: true },
                  ]}
                  margin={{ top: 22, right: 8, bottom: 4, left: 4 }}
                >
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="name" tick={CHART.tick} tickLine={false} />
                  <YAxis tick={CHART.tick} width={44} label={{ value: 'Decibans', angle: -90, position: 'insideLeft', offset: 10, fontSize: 12, fill: CHART.ink }} />
                  <Bar dataKey="value" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                    {[...b.steps, null].map((step, index) => (
                      <Cell key={index} fill={step ? CHART.navyLight : CHART.navy} />
                    ))}
                    <LabelList dataKey="value" position="top" fontSize={12} fontWeight={700} fill="#111827" formatter={(value: number) => formatFixed(value, 1)} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <div className="table-wrap">
              <table className="table">
                <caption className="sr-only">Step by step update for each passage</caption>
                <thead>
                  <tr>
                    <th scope="col">Step</th>
                    <th scope="col" className="right">Likelihood ratio</th>
                    <th scope="col" className="right">Decibans</th>
                    <th scope="col" className="right">Probability of H</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Prior</th>
                    <td className="right" />
                    <td className="right" />
                    <td className="right">{formatProbability(b.prior, priorComplement)}</td>
                  </tr>
                  {b.steps.map((step) => (
                    <tr key={step.name}>
                      <th scope="row">{step.name}</th>
                      <td className="right">{formatNumber(step.likelihood_ratio, { digits: 3 })}</td>
                      <td className="right">{formatFixed(step.decibans, 1)}</td>
                      <td className="right">{formatProbability(step.posterior, step.posterior_complement)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="callout">
              <strong>Same rule, different inputs. </strong>
              {presets.data
                ? presets.data.presets
                    .map((preset) => `The ${preset.name.toLowerCase()} preset gives ${preset.weights.map((w) => formatFixed(w, 1)).join(', ')} decibans (total ${formatFixed(preset.total_decibans, 1)})`)
                    .join('. ') + '. '
                : ''}
              The gap between them comes from one judgement: how easily a match could arise if the
              prophecy is not genuine.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Are the predictions independent?"
        intro="Multiplying small probabilities gives impressive numbers. The multiplication is only valid if the events have nothing to do with each other."
        controls={
          <>
            <h3>The predictions</h3>
            <SliderField label="Number of predictions, k" value={k} min={1} max={50} step={1} display={formatInt(k)} onChange={(value) => set({ k: value })} />
            <SliderField
              label="Chance of each, p"
              value={pEach}
              min={1e-6}
              max={0.99}
              scale="log"
              display={formatNumber(pEach, { digits: 2 })}
              onChange={(value) => set({ p: tidy(value, 3) })}
            />
            <SliderField
              label="Correlation, ρ"
              value={rho}
              min={0}
              max={1}
              step={0.01}
              display={formatFixed(rho, 2)}
              hint="0 means unrelated events. 1 means they all stand or fall together."
              onChange={(value) => set({ rho: tidy(value, 3) })}
            />
          </>
        }
      >
        {indep.data ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat label="Naive product" value={formatPowerOfTen(indep.data.naive_log10)} sub={<>p multiplied by itself k times</>} />
                <Stat label="Effective number of events" value={formatFixed(indep.data.k_eff, 2)} sub="k / (1 + (k − 1) ρ)" />
                <Stat
                  label="With correlation"
                  value={
                    <>
                      {formatPowerOfTen(indep.data.correlated_log10)} <Illustrative />
                    </>
                  }
                  sub={`${formatPowerOfTen(indep.data.ratio_log10)} times larger than the naive product`}
                />
              </div>
            </div>
            <ChartCard
              title="How the answer depends on correlation"
              description="Probability that all k predictions come true, on a logarithmic scale."
              height={300}
              summary={
                <>
                  With {formatInt(k)} predictions of probability {formatNumber(pEach, { digits: 2 })} each, the naive
                  product is {formatPowerOfTen(indep.data.naive_log10)}. At a correlation of {formatFixed(rho, 2)} they
                  behave like {formatFixed(indep.data.k_eff, 2)} independent events, and the estimate rises to{' '}
                  {formatPowerOfTen(indep.data.correlated_log10)}. This is a simple illustrative approximation, not an
                  exact result.
                </>
              }
              actions={<ResultActions rows={indep.data.curve} filename="prophecy-independence.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={indep.data.curve} margin={{ top: 8, right: 16, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="rho"
                    type="number"
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tick={CHART.tick}
                    label={{ value: 'Correlation ρ', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                  />
                  <YAxis
                    tick={CHART.tick}
                    width={64}
                    domain={[Math.floor(indep.data.naive_log10), 0]}
                    tickFormatter={(value: number) => formatPowerOfTen(value, 1)}
                  />
                  <Tooltip
                    {...TOOLTIP}
                    formatter={(value: number) => [formatPowerOfTen(value), 'Probability']}
                    labelFormatter={(value: number) => `ρ = ${formatFixed(value, 2)}`}
                  />
                  <Line dataKey="log10_probability" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <ReferenceDot x={rho} y={indep.data.correlated_log10} r={6} fill={CHART.amber} stroke="#fff" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Many passages, many chances"
        intro="A long text offers many places where a match could be found. Even if each one is unlikely, a few matches by chance are to be expected."
        controls={
          <>
            <h3>The search</h3>
            <SliderField
              label="Passages examined, M"
              value={M}
              min={1}
              max={5000}
              scale="log"
              display={formatInt(M)}
              onChange={(value) => set({ M: Math.round(value) })}
            />
            <SliderField
              label="Chance of a match in each, p"
              value={pMatch}
              min={1e-5}
              max={0.5}
              scale="log"
              display={formatNumber(pMatch, { digits: 2 })}
              onChange={(value) => set({ pm: tidy(value, 3) })}
            />
          </>
        }
      >
        {many.data ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                <Stat big label="At least one match" value={formatProbability(many.data.at_least_one)} sub="By chance alone" />
                <Stat big label="At least three" value={formatProbability(many.data.at_least_three)} sub="By chance alone" />
                <Stat big label="Expected matches" value={formatNumber(many.data.expected, { digits: 3 })} sub="M × p" />
              </div>
            </div>
            <ChartCard
              title="Number of chance matches"
              description="The binomial distribution for K, the number of passages that match by chance."
              height={280}
              summary={
                <>
                  Among {formatInt(M)} passages that each match by chance with probability{' '}
                  {formatNumber(pMatch, { digits: 2 })}, the probability of at least one match is{' '}
                  {formatProbability(many.data.at_least_one)} and of at least three is{' '}
                  {formatProbability(many.data.at_least_three)}. A handful of striking matches is what chance predicts.
                </>
              }
              actions={<ResultActions rows={many.data.pmf} filename="prophecy-chance-matches.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={many.data.pmf} margin={{ top: 8, right: 8, bottom: 18, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="k" tick={CHART.tick} tickLine={false} label={{ value: 'Matches by chance, K', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }} />
                  <YAxis tick={CHART.tick} width={48} tickFormatter={(value: number) => formatNumber(value, { style: 'plain', digits: 2 })} />
                  <Tooltip
                    {...TOOLTIP}
                    cursor={{ fill: 'rgba(31, 56, 100, 0.06)' }}
                    formatter={(value: number) => [formatNumber(value, { digits: 3 }), 'Probability']}
                    labelFormatter={(value: number) => `${value} matches`}
                  />
                  <Bar dataKey="probability" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    {many.data.pmf.map((row) => (
                      <Cell key={row.k} fill={row.k === 0 ? CHART.grey : row.k >= 3 ? CHART.navy : CHART.navyLight} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Cromwell's rule"
        intro="If you are completely certain, no evidence can ever move you. That is a property of the arithmetic, and it applies to believers and sceptics alike."
      >
        {cromwell.data ? (
          <>
            <div className="table-wrap">
              <table className="table">
                <caption className="sr-only">The same evidence applied to five different priors</caption>
                <thead>
                  <tr>
                    <th scope="col">Prior</th>
                    <th scope="col" className="right">Before</th>
                    <th scope="col" className="right">After {formatFixed(cromwell.data.total_decibans, 1)} decibans</th>
                  </tr>
                </thead>
                <tbody>
                  {cromwell.data.rows.map((row) => (
                    <tr key={row.label}>
                      <th scope="row">{row.label}</th>
                      <td className="right">{formatProbability(row.prior, 1 - row.prior)}</td>
                      <td className="right">
                        {formatProbability(row.posterior, row.posterior_complement)}
                        {row.moved ? null : <span className="tag" style={{ marginLeft: 8 }}>cannot move</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="callout">
              A prior of exactly 0 or exactly 1 stays where it is, whatever the evidence. So the
              prior slider above stops at 10⁻¹² and at 1 − 10⁻¹². Leave a little room for being
              wrong.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
