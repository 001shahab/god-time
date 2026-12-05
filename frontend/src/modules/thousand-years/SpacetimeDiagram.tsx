import { formatNumber } from '../../utils/format';
import type { TwinResponse } from './types';

const W = 360;
const H = 470;
const LEFT = 58;
const TOP = 18;
const PLOT_H = 396;
// One year of time and one light year of distance get the same length,
// so that light travels at 45 degrees.
const PLOT_W = PLOT_H / 2;

/** A Minkowski diagram of the round trip: time runs upward, distance to the right. */
export function SpacetimeDiagram({ twin }: { twin: TwinResponse }) {
  const total = twin.home_years;
  const scale = PLOT_H / total;
  const px = (x: number) => LEFT + x * scale;
  const py = (t: number) => TOP + PLOT_H - t * scale;
  const path = (points: { x: number; t: number }[]) =>
    points.map((point, index) => `${index === 0 ? 'M' : 'L'}${px(point.x).toFixed(1)},${py(point.t).toFixed(1)}`).join(' ');
  const label = (value: number) => formatNumber(value, { digits: 3, style: 'plain' });
  const { diagram } = twin;

  return (
    <svg
      className="diagram"
      viewBox={`0 0 ${W} ${H}`}
      style={{ maxWidth: 420 }}
      role="img"
      aria-label={`Spacetime diagram. The twin at home moves straight up through ${label(total)} years. The traveller goes out ${label(twin.turn_distance_light_years)} light years and comes back, and ticks ${diagram.traveller_ticks.length} times while the twin at home ticks ${diagram.home_ticks.length} times.`}
    >
      {/* axes */}
      <line x1={LEFT} y1={py(0)} x2={LEFT + PLOT_W + 26} y2={py(0)} stroke="#cfd4dc" />
      <line x1={LEFT} y1={py(0)} x2={LEFT} y2={TOP - 6} stroke="#cfd4dc" />
      {[0, 0.5, 1].map((fraction) => (
        <g key={`t${fraction}`}>
          <line x1={LEFT - 5} y1={py(total * fraction)} x2={LEFT} y2={py(total * fraction)} stroke="#8b93a1" />
          <text x={LEFT - 9} y={py(total * fraction) + 4} textAnchor="end">
            {label(total * fraction)}
          </text>
        </g>
      ))}
      {[0.25, 0.5].map((fraction) => (
        <g key={`x${fraction}`}>
          <line x1={px(total * fraction)} y1={py(0)} x2={px(total * fraction)} y2={py(0) + 5} stroke="#8b93a1" />
          <text x={px(total * fraction)} y={py(0) + 19} textAnchor="middle">
            {label(total * fraction)}
          </text>
        </g>
      ))}
      <text x={LEFT + PLOT_W / 2} y={H - 8} textAnchor="middle">
        Distance (light years)
      </text>
      <text transform={`translate(14 ${TOP + PLOT_H / 2}) rotate(-90)`} textAnchor="middle">
        Time at home (years)
      </text>

      {/* light from the departure, at 45 degrees */}
      <path d={path(diagram.light)} stroke="#b45309" strokeWidth={2} strokeDasharray="6 5" fill="none" />
      <text x={px(total / 2) + 6} y={py(total / 2) + 4} fill="#b45309" style={{ fill: '#b45309' }}>
        light
      </text>

      {/* worldlines */}
      <path d={path(diagram.home)} stroke="#1f3864" strokeWidth={3} fill="none" strokeLinecap="round" />
      <path d={path(diagram.traveller)} stroke="#0f766e" strokeWidth={3} fill="none" strokeLinejoin="round" strokeLinecap="round" />
      {diagram.home_ticks.map((tick) => (
        <circle key={`h${tick.t}`} cx={px(tick.x)} cy={py(tick.t)} r={4.5} fill="#fff" stroke="#1f3864" strokeWidth={2} />
      ))}
      {diagram.traveller_ticks.map((tick) => (
        <circle key={`v${tick.t}`} cx={px(tick.x)} cy={py(tick.t)} r={4.5} fill="#fff" stroke="#0f766e" strokeWidth={2} />
      ))}
    </svg>
  );
}
