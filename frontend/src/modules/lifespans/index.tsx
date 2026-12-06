import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, Segmented, Stat, Switch } from '../../components/Controls';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { ResultActions } from '../../components/ResultActions';
import { useApi } from '../../hooks/useApi';
import { useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber } from '../../utils/format';
import type { LifespansResponse, Person } from './types';

const DEFAULTS = { fit: 'B', floor: 'free', band: true };
type FitName = 'A' | 'B' | 'C';
type FloorName = 'free' | '120' | '70';

interface Row {
  generation: number;
  curve?: number;
  band?: [number, number];
  plateau?: number;
  fixed?: number;
  straight?: number;
}

function PersonTooltip({ people, label, row }: { people: Person[]; label: number; row?: Row }) {
  const person = people.find((p) => Math.abs(p.generation - label) < 0.26);
  if (!person && row?.curve === undefined && row?.plateau === undefined) return null;
  return (
    <div style={{ ...TOOLTIP.contentStyle, background: '#fff' }}>
      {person ? (
        <>
          <div style={TOOLTIP.labelStyle}>{person.name}</div>
          <div style={TOOLTIP.itemStyle}>
            {formatInt(person.age)} years ({person.reference})
          </div>
          {person.excluded ? <div style={TOOLTIP.itemStyle}>Not used in the fits</div> : null}
        </>
      ) : (
        <div style={TOOLTIP.labelStyle}>Generation {formatFixed(label, 1)}</div>
      )}
      {row?.curve !== undefined ? (
        <div style={TOOLTIP.itemStyle}>Fitted: {formatFixed(row.curve, 0)} years</div>
      ) : null}
      {row?.plateau !== undefined ? (
        <div style={TOOLTIP.itemStyle}>Mean before the flood: {formatFixed(row.plateau, 1)} years</div>
      ) : null}
    </div>
  );
}

export default function Lifespans() {
  const [p, set] = useUrlState(DEFAULTS);
  const fit: FitName = p.fit === 'A' || p.fit === 'C' ? p.fit : 'B';
  const floor: FloorName = p.floor === '120' || p.floor === '70' ? p.floor : 'free';
  const params = { fit, floor, band: p.band };
  const api = useApi<LifespansResponse>('/lifespans');
  const d = api.data;

  let rows: Row[] = [];
  const fixed = d && floor !== 'free' ? d.fixed.find((f) => f.l_inf === Number(floor)) : undefined;
  if (d) {
    if (fit === 'A') {
      rows = d.fit_a.curve.map((point) => ({ generation: point.generation, curve: point.value, straight: point.line }));
    } else {
      const plateau: Row[] = [-10, -1].map((generation) => ({ generation, plateau: d.fit_b.plateau.mean }));
      const body: Row[] =
        fit === 'B'
          ? d.fit_b.curve.map((point, index) => ({
              generation: point.generation,
              curve: point.value,
              band: [point.low ?? point.value, point.high ?? point.value],
              fixed: fixed?.curve[index]?.value,
            }))
          : d.fit_c.curve.map((point) => ({ generation: point.generation, curve: point.value }));
      rows = [...plateau, ...body];
    }
  }
  const included = d?.people.filter((person) => !person.excluded) ?? [];
  const excluded = d?.people.filter((person) => person.excluded) ?? [];
  const b = d?.fit_b;

  return (
    <ModulePage
      slug="lifespans"
      lede="Genesis gives the age at death of each patriarch. Before the flood the ages stay near 900 years. After it they fall, generation by generation, towards a little over 100. The fall follows a smooth curve remarkably well."
      assumptions={[
        'The ages are taken from the King James Version as written. Where the text gives two figures (age at the birth of a son, and years lived after), the age is their sum.',
        'Generation 0 is Shem. Each man counts as one generation, whatever the real gap in years.',
        'Enoch is left out of every fit, because the text says he did not die: "God took him" (Genesis 5:24).',
        'The curve is L(g) = L∞ + A e^(−k g). L∞ is the floor that the ages settle towards.',
        'Other ancient text traditions (the Septuagint and the Samaritan Pentateuch) give different ages for some of these men. Only the KJV figures are used here.',
      ]}
      limits={[
        'A good fit says nothing about whether the ages are historical. Smooth numbers can come from real lives, from a literary scheme, or from a numerical tradition.',
        'The data cannot tell a floor of 120 years (Genesis 6:3) from a floor of 70 years (Psalm 90:10). Both fit almost equally well.',
        'With sixteen points and three parameters, the uncertainty is wide. The 95 per cent interval for the floor runs from about 44 to 176 years.',
        'The model does not say why lifespans would fall. It describes a shape and offers no cause.',
      ]}
      sources={d ? [d.source] : []}
    >
      <ErrorNote message={api.error} />

      <Section
        title="The ages, generation by generation"
        intro="Each dot is one man. Choose a way to describe the pattern and see how well it does."
        controls={
          <>
            <h3>The description</h3>
            <Segmented<FitName>
              label="Which fit"
              value={fit}
              options={[
                { value: 'B', label: 'Main fit' },
                { value: 'A', label: 'One curve' },
                { value: 'C', label: 'Steps' },
              ]}
              onChange={(value) => set({ fit: value })}
            />
            {fit === 'B' ? (
              <>
                <Segmented<FloorName>
                  label="Compare with a fixed floor"
                  value={floor}
                  options={[
                    { value: 'free', label: 'None' },
                    { value: '120', label: '120 years' },
                    { value: '70', label: '70 years' },
                  ]}
                  onChange={(value) => set({ floor: value })}
                />
                <Switch label="Show the 95 per cent band" checked={p.band} onChange={(checked) => set({ band: checked })} />
              </>
            ) : null}
            <p className="field-hint">
              {fit === 'B'
                ? 'A flat stretch before the flood, then a smooth fall from Shem to Moses. This is the main result.'
                : fit === 'A'
                  ? 'One smooth curve from Adam to Moses. It looks plausible, and it fails.'
                  : 'Four flat levels. It fits best, but the steps were placed by looking at the data.'}
            </p>
          </>
        }
      >
        {d && b ? (
          <>
            <ChartCard
              title="Age at death"
              description="Hover or tap a dot for the name and the verse. Dashed lines mark 120 and 70 years."
              height={380}
              summary={
                fit === 'B' ? (
                  <>
                    Before the flood the mean age is {formatFixed(b.plateau.mean, 1)} years. From Shem
                    to Moses the ages follow L(g) = {formatFixed(b.l_inf, 1)} +{' '}
                    {formatFixed(b.amplitude, 1)} e^(−{formatFixed(b.rate, 3)} g), with R² ={' '}
                    {formatFixed(b.r2, 3)}. The gap to the floor halves every{' '}
                    {formatFixed(b.half_life, 1)} generations.
                    {fixed
                      ? ` With the floor held at ${formatInt(fixed.l_inf)} years (${fixed.reference}), R² = ${formatFixed(fixed.r2, 3)}.`
                      : ''}
                  </>
                ) : fit === 'A' ? (
                  <>
                    One curve through all {d.fit_a.n} men gives R² = {formatFixed(d.fit_a.r2, 3)}. A
                    straight line gives {formatFixed(d.fit_a.linear.r2, 3)}, so the curve adds almost
                    nothing. Its floor is {formatInt(Math.round(d.fit_a.l_inf))} years, which is
                    impossible for a lifespan.
                  </>
                ) : (
                  <>
                    Four levels: {d.fit_c.levels.map((level) => `${level.label} ${formatFixed(level.level, 0)}`).join(', ')}{' '}
                    years. R² = {formatFixed(d.fit_c.r2, 3)}.
                  </>
                )
              }
              actions={
                <ResultActions
                  rows={rows.map((row) => ({
                    generation: row.generation,
                    fitted: row.curve ?? row.plateau,
                    band_low: row.band?.[0],
                    band_high: row.band?.[1],
                    fixed_floor_curve: row.fixed,
                    straight_line: row.straight,
                  }))}
                  filename={`lifespans-fit-${fit.toLowerCase()}.csv`}
                  params={params}
                />
              }
            >
              {/* Screen readers get the summary below and the CSV instead of the drawing. */}
              <div className="chart-quiet" aria-hidden="true">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={rows} margin={{ top: 22, right: 34, bottom: 18, left: 4 }}>
                    <CartesianGrid stroke={CHART.grid} vertical={false} />
                    <XAxis
                      dataKey="generation"
                      type="number"
                      domain={[-10.6, 15.6]}
                      ticks={[-10, -5, 0, 5, 10, 15]}
                      tick={CHART.tick}
                      label={{ value: 'Generation (0 is Shem)', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                    />
                    <YAxis
                      type="number"
                      domain={[0, 1000]}
                      ticks={[0, 200, 400, 600, 800, 1000]}
                      allowDataOverflow
                      tick={CHART.tick}
                      width={52}
                      tickFormatter={(value: number) => formatInt(value)}
                      label={{ value: 'Years', angle: -90, position: 'insideLeft', offset: 12, fontSize: 12, fill: CHART.ink }}
                    />
                    <Tooltip
                      cursor={{ stroke: CHART.grid }}
                      content={({ label, payload }) => (
                        <PersonTooltip people={d.people} label={Number(label)} row={payload?.[0]?.payload as Row | undefined} />
                      )}
                    />
                    <ReferenceLine x={-0.5} stroke={CHART.grey} strokeDasharray="2 4" label={{ value: 'The flood', position: 'top', fontSize: 11, fill: CHART.ink }} />
                    {d.reference_lines.map((line) => (
                      <ReferenceLine
                        key={line.years}
                        y={line.years}
                        stroke={CHART.amber}
                        strokeDasharray="5 4"
                        label={{ value: String(line.years), position: 'right', fontSize: 11, fill: CHART.amber }}
                      />
                    ))}
                    {fit === 'B' && p.band ? (
                      <Area dataKey="band" stroke="none" fill={CHART.navy} fillOpacity={0.12} isAnimationActive={false} connectNulls={false} />
                    ) : null}
                    {fit !== 'A' ? (
                      <Line dataKey="plateau" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                    ) : null}
                    {fit === 'A' ? (
                      <Line dataKey="straight" stroke={CHART.grey} strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
                    ) : null}
                    <Line
                      dataKey="curve"
                      type={fit === 'C' ? 'stepAfter' : 'monotone'}
                      stroke={CHART.navy}
                      strokeWidth={3}
                      dot={false}
                      isAnimationActive={false}
                    />
                    {fit === 'B' && fixed ? (
                      <Line dataKey="fixed" stroke={CHART.teal} strokeWidth={2.5} strokeDasharray="7 4" dot={false} isAnimationActive={false} />
                    ) : null}
                    <Scatter data={included} dataKey="age" fill={CHART.navy} stroke="#fff" strokeWidth={1.5} isAnimationActive={false} />
                    <Scatter data={excluded} dataKey="age" fill="#fff" stroke={CHART.grey} strokeWidth={2} isAnimationActive={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i className="dot" /> <span>Age in the text</span>
              </li>
              <li style={{ color: CHART.grey }}>
                <i className="dot" style={{ background: '#fff', border: '2px solid currentColor' }} />{' '}
                <span>Enoch, not used</span>
              </li>
              <li style={{ color: CHART.navy }}>
                <i /> <span>Fitted</span>
              </li>
              {fit === 'B' && fixed ? (
                <li style={{ color: CHART.teal }}>
                  <i className="dash" /> <span>Floor held at {formatInt(fixed.l_inf)}</span>
                </li>
              ) : null}
              {fit === 'A' ? (
                <li style={{ color: CHART.grey }}>
                  <i className="dash" /> <span>Straight line</span>
                </li>
              ) : null}
            </ul>

            {fit === 'B' ? (
              <div className="card stack-lg">
                <div className="grid-4">
                  <Stat label={<>Floor, <span className="keep-case">L∞</span></>} value={`${formatFixed(b.l_inf, 1)} years`} sub={`95 per cent interval: ${formatFixed(b.l_inf_low, 0)} to ${formatFixed(b.l_inf_high, 0)}`} />
                  <Stat label="Half-life" value={formatFixed(b.half_life, 1)} sub={`generations for the gap to halve (k = ${formatFixed(b.rate, 3)})`} />
                  <Stat label={<>Fit, <span className="keep-case">R²</span></>} value={formatFixed(b.r2, 3)} sub={`n = ${b.n} men`} />
                  <Stat label="Typical miss" value={`${formatFixed(b.rmse, 1)} years`} sub="Root mean square error" />
                </div>
              </div>
            ) : null}
            {fit === 'A' ? (
              <p className="callout warn">
                <strong>Why this fails. </strong>
                The ages do not fall from Adam onward. They stay level for ten generations and then
                drop. A single decay curve cannot bend that way, so it stretches into something
                close to a straight line and predicts a floor of{' '}
                {formatInt(Math.round(d.fit_a.l_inf))} years. R² = {formatFixed(d.fit_a.r2, 3)}{' '}
                against {formatFixed(d.fit_a.linear.r2, 3)} for a straight line.
              </p>
            ) : null}
            {fit === 'C' ? (
              <>
                <div className="card">
                  <div className="grid-3">
                    <Stat label="AIC, steps" value={formatFixed(d.fit_c.aic, 1)} sub={`${d.fit_c.k} levels counted as parameters`} />
                    <Stat label="AIC, smooth decay" value={formatFixed(b.aic, 1)} sub={`${b.k} parameters`} />
                    <Stat label="AIC, steps, positions counted" value={formatFixed(d.fit_c.aic_with_positions, 1)} sub="Three step positions added" />
                  </div>
                </div>
                <p className="callout warn">
                  <strong>A warning. </strong>
                  A lower AIC is better, and the steps score lower. But the step positions were
                  chosen by looking at the data, and the usual AIC does not count that choice. When
                  the three positions are counted as parameters the advantage shrinks. A pattern
                  found after looking is weaker evidence than one predicted in advance.
                </p>
              </>
            ) : null}
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Is the floor 120 or 70?"
        intro="Two verses name a human lifespan. The fitted floor lies between them. Can the data choose?"
      >
        {d && b ? (
          <>
            <div className="grid-2">
              {d.reference_lines.map((line) => (
                <Scripture key={line.reference} text={line.text} reference={line.reference} />
              ))}
            </div>
            <div className="card stack-lg">
              <div className="grid-3">
                <Stat label="Floor left free" value={`R² = ${formatFixed(b.r2, 3)}`} sub={`Best floor: ${formatFixed(b.l_inf, 1)} years`} />
                {d.fixed.map((item) => (
                  <Stat
                    key={item.l_inf}
                    label={`Floor held at ${formatInt(item.l_inf)}`}
                    value={`R² = ${formatFixed(item.r2, 3)}`}
                    sub={item.reference}
                  />
                ))}
              </div>
              <p className="callout">
                <strong>The honest answer: no. </strong>
                The three fits differ in the third decimal place. Sixteen ages cannot tell 120 from
                70. Both lie inside the 95 per cent interval of {formatFixed(b.l_inf_low, 0)} to{' '}
                {formatFixed(b.l_inf_high, 0)} years.
              </p>
            </div>
            <ChartCard
              title="Leave one man out"
              description="The fit is repeated sixteen times, each time without one man. Each bar is the floor that results."
              height={300}
              summary={
                <>
                  Leaving out a single man moves the floor between {formatFixed(d.leave_one_out.min, 0)}{' '}
                  and {formatFixed(d.leave_one_out.max, 0)} years. No single age decides the result,
                  but the floor is not pinned down tightly.
                </>
              }
              actions={<ResultActions rows={d.leave_one_out.rows} filename="lifespans-leave-one-out.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={d.leave_one_out.rows} margin={{ top: 8, right: 34, bottom: 40, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="omitted" tick={{ ...CHART.tick, fontSize: 11 }} interval={0} angle={-45} textAnchor="end" tickLine={false} />
                  <YAxis domain={[0, 160]} ticks={[0, 40, 80, 120, 160]} tick={CHART.tick} width={52} label={{ value: 'Floor (years)', angle: -90, position: 'insideLeft', offset: 12, fontSize: 12, fill: CHART.ink }} />
                  <Tooltip
                    {...TOOLTIP}
                    cursor={{ fill: 'rgba(31, 56, 100, 0.06)' }}
                    formatter={(value: number) => [`${formatFixed(value, 1)} years`, 'Floor']}
                    labelFormatter={(label: string) => `Without ${label}`}
                  />
                  {d.reference_lines.map((line) => (
                    <ReferenceLine key={line.years} y={line.years} stroke={CHART.amber} strokeDasharray="5 4" label={{ value: String(line.years), position: 'right', fontSize: 11, fill: CHART.amber }} />
                  ))}
                  <Bar dataKey="l_inf" fill={CHART.navyLight} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section title="The data" intro="Every age, with the verse it comes from.">
        {d ? (
          <>
            <div className="table-wrap">
              <table className="table">
                <caption className="sr-only">Ages at death of the patriarchs, King James Version</caption>
                <thead>
                  <tr>
                    <th scope="col">Name</th>
                    <th scope="col" className="right">Generation</th>
                    <th scope="col" className="right">Age</th>
                    <th scope="col">Verse</th>
                  </tr>
                </thead>
                <tbody>
                  {d.people.map((person) => (
                    <tr key={person.name}>
                      <th scope="row">
                        {person.name}
                        {person.excluded ? <span className="tag" style={{ marginLeft: 8 }}>not used</span> : null}
                      </th>
                      <td className="right">{formatNumber(person.generation, { style: 'plain' })}</td>
                      <td className="right">{formatInt(person.age)}</td>
                      <td>
                        {person.reference}
                        {person.note ? (
                          <>
                            <br />
                            <span className="note">{person.note}</span>
                          </>
                        ) : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="actions">
              <ResultActions
                rows={d.people.map((person) => ({
                  name: person.name,
                  generation: person.generation,
                  age: person.age,
                  reference: person.reference,
                  era: person.era,
                  used_in_fits: !person.excluded,
                }))}
                filename="lifespans-kjv.csv"
                params={params}
              />
            </div>
          </>
        ) : (
          <Loader />
        )}
      </Section>
    </ModulePage>
  );
}
