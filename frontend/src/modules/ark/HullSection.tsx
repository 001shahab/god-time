import { formatFixed } from '../../utils/format';
import type { ArkResponse, ArkRow } from './types';

const W = 420;
const H = 300;
const WATER_Y = 150;

/** The cross-section of the hull at one heel angle, floating at its true waterline. */
export function HullSection({ ark, row }: { ark: ArkResponse; row: ArkRow }) {
  const { breadth, depth, cubit_m: cubit } = ark.inputs;
  const theta = (row.angle * Math.PI) / 180;
  const sin = Math.sin(theta);
  const cos = Math.cos(theta);
  const reach = Math.hypot(breadth / 2, depth);
  const scale = Math.min((W / 2 - 24) / reach, (H / 2 - 16) / reach);
  // Hull coordinates (y to starboard, z up from the keel) to screen coordinates.
  const sx = (y: number, z: number) => W / 2 + (y * cos + z * sin - (depth / 2) * sin) * scale;
  const sy = (y: number, z: number) => WATER_Y - (-y * sin + z * cos - row.level) * scale;
  const corner = (y: number, z: number) => `${sx(y, z).toFixed(1)},${sy(y, z).toFixed(1)}`;
  const outline = [corner(-breadth / 2, 0), corner(breadth / 2, 0), corner(breadth / 2, depth), corner(-breadth / 2, depth)].join(' ');
  const g = { x: sx(0, ark.kg), y: sy(0, ark.kg) };
  const b = { x: sx(row.by, row.bz), y: sy(row.by, row.bz) };
  const righting = row.gz_m > 1e-9;
  const flat = Math.abs(row.gz_m) <= 1e-9;

  return (
    <svg
      className="diagram"
      viewBox={`0 0 ${W} ${H}`}
      style={{ maxWidth: 520 }}
      role="img"
      aria-label={`Cross-section of the hull heeled ${formatFixed(row.angle, 0)} degrees. The righting arm is ${formatFixed(row.gz_m, 2)} metres. ${flat ? 'The hull is in balance.' : righting ? 'Buoyancy pushes the hull back upright.' : 'Buoyancy pushes the hull further over.'}`}
    >
      <defs>
        <clipPath id="ark-under-water">
          <rect x={0} y={WATER_Y} width={W} height={H - WATER_Y} />
        </clipPath>
      </defs>
      <rect x={0} y={WATER_Y} width={W} height={H - WATER_Y} fill="#e9edf5" />
      <polygon points={outline} fill="#ffffff" stroke="#1f3864" strokeWidth={2.5} strokeLinejoin="round" />
      <polygon points={outline} fill="#96acd6" clipPath="url(#ark-under-water)" stroke="#1f3864" strokeWidth={2.5} strokeLinejoin="round" />
      <line x1={0} y1={WATER_Y} x2={W} y2={WATER_Y} stroke="#6d8bc2" strokeWidth={1.5} />
      {/* weight acts down through G, buoyancy acts up through B */}
      <line x1={g.x} y1={g.y} x2={g.x} y2={H - 14} stroke="#b45309" strokeWidth={1.5} strokeDasharray="5 4" />
      <line x1={b.x} y1={b.y} x2={b.x} y2={14} stroke="#0f766e" strokeWidth={1.5} strokeDasharray="5 4" />
      <circle cx={g.x} cy={g.y} r={6} fill="#b45309" stroke="#fff" strokeWidth={2} />
      <circle cx={b.x} cy={b.y} r={6} fill="#0f766e" stroke="#fff" strokeWidth={2} />
      <text x={g.x - 12} y={g.y + 4} textAnchor="end" className="strong">
        G
      </text>
      <text x={b.x + 12} y={b.y + 4} className="strong">
        B
      </text>
      <text x={12} y={22}>
        Heel {formatFixed(row.angle, 0)}°
      </text>
      <text x={W - 12} y={22} textAnchor="end">
        Righting arm {formatFixed(row.gz_m, 2)} m ({formatFixed(row.gz_m / cubit, 2)} cubits)
      </text>
    </svg>
  );
}
