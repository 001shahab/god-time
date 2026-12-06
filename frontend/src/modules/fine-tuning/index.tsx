import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from 'recharts';
import { barEndLabel, CHART, ChartCard } from '../../components/ChartCard';
import { Illustrative, Segmented, Stat, Switch } from '../../components/Controls';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatNumber, formatPowerOfTen } from '../../utils/format';
import { BeliefFlow } from './BeliefFlow';
import './fine-tuning.css';
import type { Hypothesis, HypothesisResult, PosteriorResponse, PresetsResponse, Wording } from './types';

const DEFAULTS = { pc: 0.49, pd: 0.5, pm: 0.01, lf: -10, lN: 100, lped: -0.30103, w: 'some', log: false };

const NAMES: Record<Hypothesis, string> = { C: 'Chance', D: 'Design', M: 'Multiverse' };
const LONG: Record<Hypothesis, string> = {
  C: 'One universe, and it got lucky',
  D: 'The universe was made for life',
  M: 'Many universes, with varied settings',
};
const COLOURS: Record<Hypothesis, string> = { C: CHART.grey, D: CHART.navy, M: CHART.teal };
const ORDER: Hypothesis[] = ['C', 'D', 'M'];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

const power = formatPowerOfTen;

/** A probability with enough digits near 0 and near 1. */
function prob(h: HypothesisResult): string {
  if (h.log10_posterior === null) return '0';
  if (h.posterior < 1e-4) return power(h.log10_posterior);
  if (h.log10_complement === null) return '1';
  if (h.complement < 1e-3) {
    if (h.complement < 1e-9) return `1 − ${power(h.log10_complement)}`;
    const places = Math.ceil(-h.log10_complement);
    const scale = 10 ** places;
    return (Math.floor(h.posterior * scale) / scale).toFixed(places);
  }
  return formatNumber(h.posterior, { digits: 3, style: 'plain' });
}

function oddsText(log10: number | null, a: string, b: string): string {
  if (log10 === null) return 'not defined (a prior is zero)';
  return log10 >= 0 ? `${power(log10)} to 1 for ${a}` : `${power(-log10)} to 1 for ${b}`;
}

export default function FineTuning() {
  const [p, set, reset] = useUrlState(DEFAULTS);
  const priors: Record<Hypothesis, number> = { C: clamp(p.pc, 0, 1), D: clamp(p.pd, 0, 1), M: clamp(p.pm, 0, 1) };
  const lf = clamp(p.lf, -120, 0);
  const lN = clamp(p.lN, 0, 500);
  const lped = clamp(p.lped, -15, 0);
  const wording: Wording = p.w === 'this' ? 'this' : 'some';
  const params = { pc: priors.C, pd: priors.D, pm: priors.M, lf, lN, lped, w: wording };
  const api = useApi<PosteriorResponse>('/fine-tuning/posterior', params);
  const presets = useApi<PresetsResponse>('/fine-tuning/presets', { lf, lN });
  const d = api.data;

  // Move one prior. The other two keep their proportions and the three still sum to 1.
  const setPrior = (key: Hypothesis, value: number) => {
    const others = ORDER.filter((h) => h !== key);
    const rest = 1 - value;
    const sum = priors[others[0]] + priors[others[1]];
    const next: Record<Hypothesis, number> = { ...priors, [key]: value };
    if (sum > 0) {
      next[others[0]] = (priors[others[0]] / sum) * rest;
      next[others[1]] = rest - next[others[0]];
    } else {
      next[others[0]] = rest / 2;
      next[others[1]] = rest / 2;
    }
    set({ pc: tidy(next.C, 5), pd: tidy(next.D, 5), pm: tidy(Math.max(0, next.M), 5) });
  };

  const floor = d
    ? Math.min(-6, ...ORDER.map((h) => Math.floor((d.hypotheses[h].log10_posterior ?? 0) - 0.5)))
    : -6;
  const bars = d
    ? ORDER.map((h) => {
        const item = d.hypotheses[h];
        return {
          key: h,
          name: NAMES[h],
          value: p.log ? (item.log10_posterior === null ? 0 : item.log10_posterior - floor) : item.posterior,
          text: prob(item),
        };
      })
    : [];
  const activePreset = presets.data?.presets.find(
    (preset) =>
      Math.abs(preset.priors.C - priors.C) < 1e-6 &&
      Math.abs(preset.priors.D - priors.D) < 1e-6 &&
      Math.abs(preset.priors.M - priors.M) < 1e-6 &&
      Math.abs(preset.log10_p_e_given_d - lped) < 1e-4,
  );

  return (
    <ModulePage
      slug="fine-tuning"
      lede="The constants of physics allow life, and many small changes would not. Is that chance, design, or one universe among very many? Bayes' rule can weigh the three. It cannot choose your starting point for you."
      assumptions={[
        'Exactly three explanations are on the table: chance, design and a multiverse. Others are possible and are left out.',
        'The life-permitting fraction f is the share of possible universes that allow life. Nobody knows this number, or even how to measure it. The default is illustrative.',
        'Under chance, the probability of a life-permitting universe is f. Under the multiverse, each of N universes is an independent draw with the same f.',
        'P(E | D) is how likely a life-permitting universe is if there is a designer. This is a judgement, not a measurement.',
        'Your priors are your own. The calculation only tells you how the evidence should move them.',
      ]}
      limits={[
        'It does not show that design is true, or that the multiverse is true. The same rule gives opposite answers to readers who start in different places.',
        'It cannot supply f. There is no agreed measure over possible universes, so any value is a guess.',
        'It does not settle how the evidence should be worded. "Some universe has life" and "this universe has life" lead to different answers, and philosophers disagree about which is right (Hacking 1987, White 2000).',
        'It leaves out the possibility that the constants could not have been otherwise.',
      ]}
      sources={presets.data?.sources ?? []}
    >
      <ErrorNote message={api.error ?? presets.error} />

      <Section
        title="Three explanations, one rule"
        intro="Set how plausible you find each explanation before looking at the evidence. Then see where Bayes' rule takes you."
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
                    set({ pc: preset.priors.C, pd: preset.priors.D, pm: preset.priors.M, lped: tidy(preset.log10_p_e_given_d, 6) })
                  }
                >
                  {preset.name}
                </button>
              ))}
            </div>
            {activePreset ? <p className="field-hint">{activePreset.description}</p> : null}
            <h3>Your priors</h3>
            {ORDER.map((h) => (
              <SliderField
                key={h}
                label={NAMES[h]}
                value={priors[h]}
                min={0}
                max={1}
                step={0.001}
                display={formatFixed(priors[h], 3)}
                onChange={(value) => setPrior(h, value)}
              />
            ))}
            <p className="field-hint">The three always add up to 1. Move one and the other two share the rest.</p>
            <h3>The evidence</h3>
            <Segmented<Wording>
              label="What exactly was observed?"
              value={wording}
              options={[
                { value: 'some', label: 'Some universe has life' },
                { value: 'this', label: 'This universe has life' },
              ]}
              onChange={(value) => set({ w: value })}
            />
            <SliderField
              label="Fraction f (illustrative)"
              value={lf}
              min={-120}
              max={0}
              step={1}
              display={power(lf)}
              hint="The share of possible universes that permit life. Nobody knows this number."
              onChange={(value) => set({ lf: value })}
            />
            <SliderField
              label="Universes, N"
              value={lN}
              min={0}
              max={500}
              step={1}
              display={power(lN)}
              hint="How many universes the multiverse holds."
              onChange={(value) => set({ lN: value })}
            />
            <SliderField
              label="P(E | D)"
              value={lped}
              min={-15}
              max={0}
              step={0.01}
              display={power(lped)}
              hint="How likely a life-permitting universe is, if there is a designer."
              onChange={(value) => set({ lped: tidy(value, 5) })}
            />
            <button type="button" className="btn" onClick={reset}>
              Reset
            </button>
          </>
        }
      >
        {d ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                {ORDER.map((h) => (
                  <Stat
                    key={h}
                    big
                    label={NAMES[h]}
                    value={<span style={{ color: COLOURS[h] === CHART.grey ? '#374151' : COLOURS[h] }}>{prob(d.hypotheses[h])}</span>}
                    sub={`${LONG[h]}. Before the evidence: ${formatFixed(d.hypotheses[h].prior, 3)}`}
                  />
                ))}
              </div>
            </div>
            <ChartCard
              title="Belief, before and after"
              description="Each band is one explanation. Its height on the left is where you started. Its height on the right is where the evidence leaves you."
              summary={
                <>
                  Before the evidence: {ORDER.map((h) => `${NAMES[h].toLowerCase()} ${formatFixed(d.hypotheses[h].prior, 3)}`).join(', ')}.
                  After it: {ORDER.map((h) => `${NAMES[h].toLowerCase()} ${prob(d.hypotheses[h])}`).join(', ')}.
                </>
              }
            >
              <BeliefFlow
                items={ORDER.map((h) => ({
                  key: h,
                  name: NAMES[h],
                  colour: COLOURS[h],
                  prior: d.hypotheses[h].prior,
                  posterior: d.hypotheses[h].posterior,
                  priorText: formatFixed(d.hypotheses[h].prior, 3),
                  posteriorText: prob(d.hypotheses[h]),
                }))}
              />
            </ChartCard>
            <ChartCard
              title="Where the evidence leaves you"
              description={p.log ? 'Logarithmic scale: each step is ten times smaller.' : 'Posterior probability of each explanation.'}
              height={230}
              summary={
                <>
                  With these inputs and the wording "{wording === 'some' ? 'some universe has life' : 'this universe has life'}",{' '}
                  {NAMES[d.leader].toLowerCase()} comes out ahead at {prob(d.hypotheses[d.leader])}. Odds of design against
                  chance: {oddsText(d.log10_odds.D_to_C, 'design', 'chance')}. Design against the multiverse:{' '}
                  {oddsText(d.log10_odds.D_to_M, 'design', 'the multiverse')}.
                </>
              }
              actions={
                <>
                  <Switch label="Log scale" checked={p.log} onChange={(checked) => set({ log: checked })} />
                  <ResultActions
                    rows={ORDER.map((h) => ({
                      hypothesis: NAMES[h],
                      prior: d.hypotheses[h].prior,
                      log10_likelihood: d.hypotheses[h].log10_likelihood,
                      posterior: d.hypotheses[h].posterior,
                      log10_posterior: d.hypotheses[h].log10_posterior,
                      one_minus_posterior: d.hypotheses[h].complement,
                    }))}
                    filename="fine-tuning-posterior.csv"
                    params={{ ...params, log: p.log }}
                  />
                </>
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bars} layout="vertical" margin={{ top: 4, right: 96, bottom: 4, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} horizontal={false} />
                  <XAxis
                    type="number"
                    domain={p.log ? [0, -floor] : [0, 1]}
                    tick={CHART.tick}
                    tickCount={p.log ? 5 : 6}
                    tickFormatter={(value: number) => (p.log ? power(Math.round(value + floor)) : formatNumber(value, { style: 'plain' }))}
                  />
                  <YAxis type="category" dataKey="name" tick={{ ...CHART.tick, fontSize: 13, fill: '#111827' }} width={84} tickLine={false} axisLine={false} />
                  <Bar dataKey="value" radius={[0, 6, 6, 0]} isAnimationActive={false} barSize={30}>
                    {bars.map((bar) => (
                      <Cell key={bar.key} fill={COLOURS[bar.key]} />
                    ))}
                    <LabelList dataKey="text" content={barEndLabel} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <p className="callout">
              <strong>What decides the result. </strong>
              Three things you chose: your priors, the fraction f, and the wording of the evidence.
              The mathematics only connects them. Change the wording above and watch the multiverse
              rise or fall.
            </p>
            <p className="note">
              Likelihoods used: P(E | chance) = f = {power(d.hypotheses.C.log10_likelihood)} <Illustrative />, P(E | design) ={' '}
              {power(d.hypotheses.D.log10_likelihood)}, P(E | multiverse) = {power(d.hypotheses.M.log10_likelihood, 3)}. The
              multiverse would hold about {power(d.log10_expected_life_universes)} universes with life.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Why the wording matters"
        intro="A multiverse makes it almost certain that some universe has life. It does nothing to make this particular universe more likely to have it."
      >
        <div className="grid-2">
          <div className="panel stack">
            <h3>Some universe has life</h3>
            <p className="prose">
              P(E | M) = 1 − (1 − f)<sup>N</sup>. With enough universes this is nearly 1, and the
              multiverse explains the evidence well.
            </p>
          </div>
          <div className="panel stack">
            <h3>This universe has life</h3>
            <p className="prose">
              P(E | M) = f. Our universe is one draw, and other draws do not change its odds. The
              multiverse then explains no more than chance does. This is the point made by Hacking
              and by White.
            </p>
          </div>
        </div>
      </Section>

      <Section
        title="Three readers, two wordings"
        intro="The same rule, the same evidence, the book's three readers. All of their numbers are illustrative."
      >
        {presets.data ? (
          <>
            <div className="table-wrap">
              <table className="table table-cards">
                <caption className="sr-only">Posterior probabilities for the three readers under both wordings</caption>
                <thead>
                  <tr>
                    <th scope="col">Reader</th>
                    <th scope="col">Priors (C, D, M)</th>
                    <th scope="col">P(E | D)</th>
                    <th scope="col">Some universe has life</th>
                    <th scope="col">This universe has life</th>
                  </tr>
                </thead>
                <tbody>
                  {presets.data.presets.map((preset) => (
                    <tr key={preset.id}>
                      <th scope="row">{preset.name}</th>
                      <td data-label="Priors">
                        <span className="num">
                          {ORDER.map((h) => formatNumber(preset.priors[h], { style: 'plain' })).join(', ')}
                        </span>
                      </td>
                      <td data-label="P(E | D)">
                        <span className="num">{power(preset.log10_p_e_given_d)}</span>
                      </td>
                      {(['some', 'this'] as const).map((w) => {
                        const result = preset.results[w];
                        return (
                          <td key={w} data-label={w === 'some' ? 'Some' : 'This'}>
                            <div>
                              <strong>{NAMES[result.leader]} leads</strong>
                              <br />
                              <span className="note num">
                                {ORDER.map((h) => `${h} ${prob(result.hypotheses[h])}`).join(' · ')}
                              </span>
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="actions">
              <ResultActions
                rows={presets.data.presets.flatMap((preset) =>
                  (['some', 'this'] as const).map((w) => ({
                    reader: preset.name,
                    wording: w,
                    prior_c: preset.priors.C,
                    prior_d: preset.priors.D,
                    prior_m: preset.priors.M,
                    p_e_given_d: preset.p_e_given_d,
                    posterior_c: preset.results[w].hypotheses.C.posterior,
                    posterior_d: preset.results[w].hypotheses.D.posterior,
                    posterior_m: preset.results[w].hypotheses.M.posterior,
                  })),
                )}
                filename="fine-tuning-three-readers.csv"
                params={{ ...params, log: p.log }}
              />
            </div>
            <p className="note">
              C is chance, D is design, M is the multiverse. The table uses f = {power(presets.data.log10_f)} and N ={' '}
              {power(presets.data.log10_n)}, the values set above.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
