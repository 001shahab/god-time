import { useEffect, useRef } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Scripture, Segmented, SelectField, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { prefersStill } from '../../experience/Experience';
import { SliderField } from '../../components/SliderField';
import { useApi } from '../../hooks/useApi';
import { tidy, useUrlState } from '../../hooks/useUrlState';
import { formatFixed, formatInt, formatNumber, formatPercent } from '../../utils/format';
import { HullSection } from './HullSection';
import type { ArkResponse, ArkRow, HeatmapResponse } from './types';
import './ark.css';

const DEFAULTS = {
  L: 300, B: 50, D: 30, T: 15, cubit: 0.4445, kg: 0.5, rho: 1025, heel: 20,
  lb: 6, bd: 1.667, metric: 'gm',
};

type CubitChoice = '0.4445' | '0.4572' | '0.518' | 'custom';
const CUBITS: { value: CubitChoice; label: string }[] = [
  { value: '0.4445', label: 'Common cubit, 0.4445 m' },
  { value: '0.4572', label: 'Eighteen inches, 0.4572 m' },
  { value: '0.518', label: 'Royal cubit, 0.518 m' },
  { value: 'custom', label: 'Custom length' },
];

const SOURCES: Source[] = [
  {
    citation:
      "Hong, S. W. et al. (1994). Safety investigation of Noah's Ark in a seaway. CEN Technical Journal 8(1), 26-36.",
    note: 'Carried out at the Korea Research Institute of Ships and Engineering. The study was funded by a creationist association, which readers should weigh.',
  },
  {
    citation: 'Biran, A. and López-Pulido, R. (2014). Ship Hydrostatics and Stability, 2nd edition. Butterworth-Heinemann.',
    note: 'A standard textbook for the formulas KB, BM, GM and the righting arm.',
  },
  {
    citation: "Montgomery, D. R. (2012). The Rocks Don't Lie: A Geologist Investigates Noah's Flood. W. W. Norton.",
    note: 'On why geology does not support a worldwide flood.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

function heatColour(value: number | null, max: number): { background: string; color: string } {
  if (value === null || value <= 0) return { background: '#fbeaea', color: '#9b1c1c' };
  const share = Math.min(1, value / max);
  // The scale stops at a mid blue so that dark text stays easy to read on every cell.
  const light = 94 - share * 32;
  return { background: `hsl(219 45% ${light}%)`, color: '#111827' };
}

export default function Ark() {
  const [p, set, reset] = useUrlState(DEFAULTS);
  const L = clamp(p.L, 10, 2000);
  const B = clamp(p.B, 2, 1000);
  const D = clamp(p.D, 2, 1000);
  const T = clamp(p.T, 0.1, D * 0.98);
  const cubit = clamp(p.cubit, 0.3, 0.7);
  const kg = clamp(p.kg, 0, 1.5);
  const rho = p.rho === 1000 ? 1000 : 1025;
  const heel = Math.round(clamp(p.heel, 0, 90));
  const lb = clamp(p.lb, 3, 10);
  const bd = clamp(p.bd, 0.5, 4);
  const metric = p.metric === 'avs' ? 'avs' : 'gm';
  const params = { L, B, D, T, cubit, kg, rho, heel, lb, bd, metric };

  const api = useApi<ArkResponse>('/ark/stability', { L, B, D, T, cubit, kg, rho });
  const draftFraction = tidy(T / D, 4);
  const heat = useApi<HeatmapResponse>('/ark/heatmap', { L, draft: draftFraction, kg, cubit });
  const exploreB = L / lb;
  const exploreD = exploreB / bd;
  const explore = useApi<ArkResponse>('/ark/stability', {
    L, B: tidy(exploreB, 5), D: tidy(exploreD, 5), T: tidy(exploreD * draftFraction, 5), cubit, kg, rho,
  });
  const ark = api.data;
  const row = ark?.curve[heel];

  // When the reader lets go of the hull, it moves the way the righting arm sends it.
  const settling = useRef(0);
  const stopSettling = () => window.cancelAnimationFrame(settling.current);
  useEffect(() => stopSettling, []);
  const letGo = (curve: ArkRow[], from: number) => {
    stopSettling();
    if (prefersStill()) return;
    let angle = from;
    let shown = from;
    let last = performance.now();
    const step = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const arm = curve[Math.round(angle)]?.gz_m ?? 0;
      if (Math.abs(arm) < 1e-6) return;
      // Degrees per second for each metre of righting arm. Chosen for a calm, readable motion.
      angle = Math.min(90, Math.max(0, angle - arm * 14 * dt - Math.sign(arm) * 4 * dt));
      const rounded = Math.round(angle);
      if (rounded !== shown) {
        shown = rounded;
        set({ heel: rounded });
      }
      if (angle <= 0 || angle >= 90) return;
      settling.current = window.requestAnimationFrame(step);
    };
    settling.current = window.requestAnimationFrame(step);
  };
  const cubitChoice: CubitChoice = (['0.4445', '0.4572', '0.518'] as const).find((v) => Number(v) === cubit) ?? 'custom';
  const grid = heat.data;
  const cells = grid ? (metric === 'gm' ? grid.gm_m : grid.vanishing_angle) : [];
  const cellMax = metric === 'gm' ? Math.max(1, ...cells.flat().map((v) => v ?? 0)) : 90;
  const nearest = (values: number[], target: number) =>
    values.reduce((best, value, index) => (Math.abs(value - target) < Math.abs(values[best] - target) ? index : best), 0);
  const nearLb = grid ? nearest(grid.lb, lb) : -1;
  const nearBd = grid ? nearest(grid.bd, bd) : -1;

  return (
    <ModulePage
      slug="ark"
      lede="Genesis gives the ark three numbers: 300 cubits long, 50 wide, 30 high. Whether a box of that shape floats upright is a question for hydrostatics, and it has a clear answer."
      assumptions={[
        'The hull is a plain rectangular box with vertical sides and a flat bottom.',
        'The water is calm. Waves, wind, cargo shifting and structural strength are not modelled.',
        'The draft (how deep it floats) and the height of the centre of gravity are not in the text. Both are inputs. The defaults are half the depth.',
        'The length of the cubit is not certain. Three common values are offered.',
        'The comparison cube is solid and uniform, with half the density of water, so it floats half submerged.',
      ]}
      limits={[
        'A stable hull says nothing about whether a global flood happened. Mainstream geology rejects a worldwide flood: the rock record shows no single worldwide flood layer.',
        'It does not show that a wooden vessel of this size could be built, or that it could survive a storm.',
        'It does not address how animals would be housed, fed or gathered.',
        'It shows one thing only: the stated proportions are those of a hull that resists capsizing.',
      ]}
      sources={SOURCES}
    >
      <ErrorNote message={api.error ?? heat.error ?? explore.error} />
      <Scripture
        text="And this is the fashion which thou shalt make it of: The length of the ark shall be three hundred cubits, the breadth of it fifty cubits, and the height of it thirty cubits."
        reference="Genesis 6:15"
      />

      <Section
        title="Will it stay upright?"
        intro="Tilt the hull and watch two points. G is where the weight acts. B is the centre of the water pushed aside. When B moves further out than G, the hull is pushed back upright."
        controls={
          <>
            <h3>The hull</h3>
            <div className="ark-dims">
              <NumberField label="Length" value={L} min={10} max={2000} suffix="cubits" onChange={(value) => set({ L: value })} />
              <NumberField label="Breadth" value={B} min={2} max={1000} suffix="cubits" onChange={(value) => set({ B: value })} />
              <NumberField
                label="Depth"
                value={D}
                min={2}
                max={1000}
                suffix="cubits"
                onChange={(value) => set({ D: value, T: tidy(Math.min(T, value * 0.98)) })}
              />
            </div>
            <SliderField
              label="Draft"
              value={T}
              min={D * 0.05}
              max={D * 0.95}
              step={D / 200}
              display={`${formatFixed(T, 1)} cubits`}
              hint="How deep the hull sits in the water."
              onChange={(value) => set({ T: tidy(value, 4) })}
            />
            <SliderField
              label="Centre of gravity"
              value={kg}
              min={0.2}
              max={1}
              step={0.01}
              display={`${formatPercent(kg, 2)} of depth`}
              hint={`KG = ${formatFixed(kg * D, 1)} cubits above the keel. Heavy cargo low down lowers it.`}
              onChange={(value) => set({ kg: tidy(value, 3) })}
            />
            <SelectField<CubitChoice>
              label="Length of one cubit"
              value={cubitChoice}
              options={CUBITS}
              onChange={(value) => set({ cubit: value === 'custom' ? 0.5 : Number(value) })}
            />
            {cubitChoice === 'custom' ? (
              <NumberField label="Custom cubit" value={cubit} min={0.3} max={0.7} step={0.001} suffix="m" onChange={(value) => set({ cubit: value })} />
            ) : null}
            <Segmented
              label="Water"
              value={rho === 1000 ? 'fresh' : 'sea'}
              options={[
                { value: 'sea', label: 'Sea' },
                { value: 'fresh', label: 'Fresh' },
              ]}
              onChange={(value) => set({ rho: value === 'fresh' ? 1000 : 1025 })}
            />
            <button type="button" className="btn" onClick={reset}>
              Reset to Genesis 6:15
            </button>
          </>
        }
      >
        {ark && row ? (
          <>
            <div className="card stack-lg">
              <div className="grid-3" aria-live="polite">
                <Stat
                  big
                  label="Metacentric height, GM"
                  value={`${formatFixed(ark.gm_m, 2)} m`}
                  sub={`${formatFixed(ark.gm, 2)} cubits. Positive means stable.`}
                />
                <Stat
                  big
                  label="Upright"
                  value={<span className={ark.stable_upright ? 'status status-good ark-status' : 'status status-bad ark-status'}>{ark.stable_upright ? 'Stable' : 'Unstable'}</span>}
                  sub={`Stable while the centre of gravity is below ${formatPercent(ark.kg_limit_fraction, 2)} of the depth`}
                />
                <Stat
                  big
                  label="Displacement"
                  value={`${formatInt(Math.round(ark.displacement_tonnes))} t`}
                  sub={`${formatFixed(ark.size_m.length, 1)} × ${formatFixed(ark.size_m.breadth, 1)} × ${formatFixed(ark.size_m.depth, 1)} m`}
                />
              </div>
            </div>

            <ChartCard
              title="The hull, tilted"
              description="G is the centre of gravity. B is the centre of buoyancy."
              summary={
                <>
                  At {formatFixed(row.angle, 0)}° of heel the righting arm is {formatFixed(row.gz_m, 2)} m.{' '}
                  {Math.abs(row.gz_m) < 1e-6
                    ? 'The two forces are in line.'
                    : row.gz_m > 0
                      ? 'Buoyancy acts outside the weight and pushes the hull back upright.'
                      : 'Buoyancy acts inside the weight and pushes the hull further over.'}{' '}
                  The deck edge reaches the water at {formatFixed(ark.deck_edge_angle, 1)}°.
                </>
              }
            >
              <HullSection
                ark={ark}
                row={row}
                onHeel={(angle) => {
                  stopSettling();
                  set({ heel: angle });
                }}
                onRelease={() => letGo(ark.curve, heel)}
              />
              <p className="hull-hint">
                Drag the hull sideways to tilt it, then let go. It follows the righting arm: back upright where the arm
                is positive, over where it is negative. The speed of the motion is a sketch, not a simulation of waves.
              </p>
              <div style={{ marginTop: 16 }}>
                <SliderField
                  label="Heel angle"
                  value={heel}
                  min={0}
                  max={90}
                  step={1}
                  display={`${heel}°`}
                  onChange={(value) => set({ heel: value })}
                />
              </div>
            </ChartCard>

            <ChartCard
              title="Righting arm at every angle"
              description="Above zero, the hull is pushed back upright. Below zero, it is pushed over."
              height={340}
              summary={
                <>
                  The righting arm peaks at {formatFixed(ark.max_gz_m, 2)} m near{' '}
                  {formatFixed(ark.max_gz_angle, 0)}°.{' '}
                  {ark.vanishing_angle === null
                    ? 'With this centre of gravity the hull is not stable upright.'
                    : `It stays positive up to ${formatFixed(ark.vanishing_angle, 0)}°.`}{' '}
                  A solid cube of the same volume has GM = {formatFixed(ark.cube.gm_m, 2)} m. It will
                  not float flat, and rolls onto its edge.
                </>
              }
              actions={
                <ResultActions
                  rows={ark.curve.map((r) => ({
                    angle_deg: r.angle,
                    gz_m: r.gz_m,
                    gz_cubits: r.gz_cubits,
                    wall_sided_m: r.wall_sided_m,
                    cube_gz_m: r.cube_gz_m,
                  }))}
                  filename="ark-righting-arm.csv"
                  params={params}
                />
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={ark.curve} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="angle"
                    type="number"
                    domain={[0, 90]}
                    ticks={[0, 15, 30, 45, 60, 75, 90]}
                    tick={CHART.tick}
                    tickFormatter={(value: number) => `${value}°`}
                    label={{ value: 'Heel angle', position: 'insideBottom', offset: -10, fontSize: 12, fill: CHART.ink }}
                  />
                  <YAxis
                    tick={CHART.tick}
                    width={52}
                    tickFormatter={(value: number) => formatNumber(value, { style: 'plain' })}
                    label={{ value: 'Righting arm (m)', angle: -90, position: 'insideLeft', offset: 12, fontSize: 12, fill: CHART.ink }}
                  />
                  <Tooltip
                    {...TOOLTIP}
                    formatter={(value: number, name: string) => [`${formatFixed(value, 2)} m`, name]}
                    labelFormatter={(value: number) => `Heel ${value}°`}
                  />
                  <ReferenceLine y={0} stroke={CHART.grey} />
                  <ReferenceLine x={heel} stroke={CHART.grey} strokeDasharray="4 4" />
                  <Line name="Cube of equal volume" dataKey="cube_gz_m" stroke={CHART.amber} strokeWidth={2.5} dot={false} isAnimationActive={false} />
                  <Line name="Ark, exact geometry" dataKey="gz_m" stroke={CHART.navy} strokeWidth={3} dot={false} isAnimationActive={false} />
                  <Line name="Ark, wall-sided formula" dataKey="wall_sided_m" stroke="#ffffff" strokeWidth={1.5} strokeDasharray="3 5" dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
            <ul className="key">
              <li style={{ color: CHART.navy }}>
                <i /> <span>Ark</span>
              </li>
              <li style={{ color: CHART.amber }}>
                <i /> <span>Cube of equal volume</span>
              </li>
            </ul>
            <p className="note">
              The curve comes from exact geometry: the section is tilted, cut by the waterline at
              constant displaced area, and the centroid of the wet part is found. Below{' '}
              {formatFixed(ark.wall_sided_limit, 1)}° it agrees with the textbook wall-sided formula
              (the thin white dashes on the curve). KB = {formatFixed(ark.kb, 2)}, BM ={' '}
              {formatFixed(ark.bm, 2)}, KM = {formatFixed(ark.km, 2)}, KG = {formatFixed(ark.kg, 2)}{' '}
              cubits.
            </p>
          </>
        ) : (
          <Loader />
        )}
      </Section>

      <Section
        title="Why these proportions?"
        intro="Change the shape and see what happens to stability. The length stays fixed. Draft and centre of gravity keep the same share of the depth as above."
        controls={
          <>
            <h3>The shape</h3>
            <SliderField
              label="Length to breadth"
              value={lb}
              min={3}
              max={10}
              step={0.1}
              display={`${formatFixed(lb, 1)} to 1`}
              onChange={(value) => set({ lb: tidy(value, 3) })}
            />
            <SliderField
              label="Breadth to depth"
              value={bd}
              min={0.5}
              max={4}
              step={0.01}
              display={`${formatFixed(bd, 2)} to 1`}
              hint="Genesis gives 6 to 1 and about 1.67 to 1."
              onChange={(value) => set({ bd: tidy(value, 3) })}
            />
            <Segmented
              label="Show on the map"
              value={metric}
              options={[
                { value: 'gm', label: 'GM' },
                { value: 'avs', label: 'Capsize angle' },
              ]}
              onChange={(value) => set({ metric: value })}
            />
          </>
        }
      >
        {explore.data ? (
          <div className="card">
            <div className="grid-3" aria-live="polite">
              <Stat label="This shape" value={`${formatFixed(exploreB, 1)} × ${formatFixed(exploreD, 1)} cubits`} sub="Breadth by depth" />
              <Stat label="GM" value={`${formatFixed(explore.data.gm_m, 2)} m`} sub={explore.data.stable_upright ? 'Stable upright' : 'Unstable upright'} />
              <Stat
                label="Angle of vanishing stability"
                value={explore.data.vanishing_angle === null ? 'None' : `${formatFixed(explore.data.vanishing_angle, 0)}°`}
                sub="Beyond this angle the hull capsizes"
              />
            </div>
          </div>
        ) : (
          <Loader />
        )}
        {grid ? (
          <ChartCard
            title={metric === 'gm' ? 'GM across hull shapes, in metres' : 'Angle of vanishing stability across hull shapes, in degrees'}
            description="Columns: length to breadth. Rows: breadth to depth. The outlined cell is nearest to your sliders."
            summary={
              <>
                Wide, shallow hulls (lower rows) are stiff. Narrow, tall hulls (upper rows) are
                unstable and shown in red. The proportions in Genesis sit inside the stable region.
                {metric === 'avs'
                  ? ' A box floating at half its depth, with its centre of gravity at mid depth, is symmetric, so its righting arm returns to zero at exactly 90°. Raise the centre of gravity to see smaller angles.'
                  : ''}
              </>
            }
            actions={
              <ResultActions
                rows={grid.bd.flatMap((bdValue, i) =>
                  grid.lb.map((lbValue, j) => ({
                    length_to_breadth: lbValue,
                    breadth_to_depth: bdValue,
                    gm_m: grid.gm_m[i][j],
                    vanishing_angle_deg: grid.vanishing_angle[i][j],
                  })),
                )}
                filename="ark-shape-map.csv"
                params={params}
              />
            }
          >
            <table className="heat-table ark-heat">
              <caption className="sr-only">
                {metric === 'gm' ? 'Metacentric height in metres' : 'Angle of vanishing stability in degrees'} for each
                combination of length to breadth and breadth to depth.
              </caption>
              <thead>
                <tr>
                  <th scope="col">
                    <span className="sr-only">Breadth to depth</span>
                  </th>
                  {grid.lb.map((value) => (
                    <th scope="col" key={value}>
                      {formatFixed(value, 0)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {grid.bd.map((bdValue, i) => (
                  <tr key={bdValue}>
                    <th scope="row">{formatFixed(bdValue, 1)}</th>
                    {grid.lb.map((lbValue, j) => {
                      const value = cells[i][j];
                      const unstable = grid.gm_m[i][j] <= 0;
                      return (
                        <td
                          key={lbValue}
                          style={heatColour(unstable ? null : value, cellMax)}
                          className={i === nearBd && j === nearLb ? 'ark-selected' : undefined}
                        >
                          {unstable && metric === 'avs' ? 'no' : formatFixed(value ?? 0, metric === 'gm' ? 1 : 0)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </ChartCard>
        ) : (
          <Loader />
        )}
      </Section>

      <Section title="What a stable hull does and does not tell us">
        <p className="callout">
          <strong>What it shows. </strong>
          A box of 300 by 50 by 30 cubits, floating at half its depth, is very stable. A 1994 study
          at a Korean ship research institute, funded by a creationist association, also reported
          good stability (see Sources).
        </p>
        <p className="callout warn">
          <strong>What it does not show. </strong>
          That such a vessel existed, or that a flood covered the Earth. Mainstream geology rejects
          a worldwide flood. The mathematics here is about a shape, not about history.
        </p>
      </Section>
    </ModulePage>
  );
}
