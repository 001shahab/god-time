import type { CSSProperties } from 'react';
import { formatInt } from '../../utils/format';
import type { FoldingResponse } from './types';

interface FoldLadderProps {
  folding: FoldingResponse;
  /** Writes a distance in kilometres in everyday units. */
  distance: (km: number) => string;
}

// Round lengths that mark the way up, in kilometres.
const RUNGS = [1e-6, 1e-3, 1, 1e3, 1e6];

/**
 * The folded stack as a tower on a logarithmic ladder: each step up is a
 * thousand times higher. The landmarks are the cited distances of the model.
 */
export function FoldLadder({ folding, distance }: FoldLadderProps) {
  const sheet = folding.paper_thickness_mm / 1e6;
  const far = Math.max(...folding.landmarks.map((mark) => mark.distance_km));
  const lo = Math.log10(sheet);
  const hi = Math.log10(far) + 0.9;
  const place = (km: number) => `${Math.min(100, Math.max(0, ((Math.log10(km) - lo) / (hi - lo)) * 100))}%`;
  // A round length that would sit on top of a landmark is left out.
  const clear = (km: number) => folding.landmarks.every((mark) => Math.abs(Math.log10(km / mark.distance_km)) > 0.8);
  const top = place(Math.max(folding.thickness_km, sheet));

  return (
    <div
      className="ladder night"
      role="img"
      aria-label={`A tower of folded paper on a logarithmic scale. After ${formatInt(folding.folds)} folds it is ${distance(folding.thickness_km)} high. ${folding.landmarks.map((mark) => `${mark.name}: ${mark.reached ? 'passed' : 'not yet reached'}`).join('. ')}.`}
    >
      <div className="ladder-track" aria-hidden="true">
        {RUNGS.filter((km) => km > sheet && km < far && clear(km)).map((km) => (
          <span key={km} className="ladder-rung" style={{ bottom: place(km) }}>
            {distance(km)}
          </span>
        ))}
        {folding.landmarks.map((mark) => (
          <span key={mark.id} className={`ladder-mark${mark.reached ? ' is-reached' : ''}`} style={{ bottom: place(mark.distance_km) }}>
            <b>{mark.name}</b>
            <small>{formatInt(mark.folds_needed)} folds</small>
          </span>
        ))}
        <span className="ladder-stack" style={{ '--top': top } as CSSProperties}>
          <span className="ladder-tip">
            <b>{formatInt(folding.folds)} folds</b>
            <small>{distance(folding.thickness_km)}</small>
          </span>
        </span>
      </div>
    </div>
  );
}
