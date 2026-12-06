import { PlayIcon } from '../components/Icons';
import { moveControls } from '../hooks/useUrlState';
import { prefersStill } from './Experience';

type Patch = Record<string, number | string | boolean>;

interface PlayMoveProps {
  label: string;
  /** Settings applied at once, before the move starts. */
  from?: Patch;
  /** Settings the controls glide to. */
  to: Patch;
  /** How long the move takes, in milliseconds. */
  ms?: number;
}

/**
 * A button that plays one move of the controls, so the reader can watch the
 * model respond. Readers who ask for less motion go straight to the end.
 */
export function PlayMove({ label, from, to, ms = 6000 }: PlayMoveProps) {
  const play = () => {
    if (from) moveControls(from, 0);
    window.setTimeout(() => moveControls(to, prefersStill() ? 0 : ms), 60);
  };
  return (
    <button type="button" className="btn btn-small btn-play" onClick={play}>
      <PlayIcon />
      {label}
    </button>
  );
}
