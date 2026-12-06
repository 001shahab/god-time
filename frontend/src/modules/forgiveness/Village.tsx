import { useEffect, useMemo, useRef, useState } from 'react';
import { PauseIcon, PlayIcon } from '../../components/Icons';
import { prefersStill } from '../../experience/Experience';
import { formatInt } from '../../utils/format';
import type { StrategyId } from './types';

const DOTS = 200;
const STEP_MS = 90;

interface VillageProps {
  ids: StrategyId[];
  names: Record<StrategyId, string>;
  colours: Record<StrategyId, string>;
  /** One row for each recorded generation: the share of each strategy. */
  path: ({ generation: number } & Record<string, number>)[];
}

/** A fixed, scattered order for the dots, so that changes appear all over the village. */
function scatter(count: number): number[] {
  const order = Array.from({ length: count }, (_, index) => index);
  let state = 12345;
  for (let i = count - 1; i > 0; i -= 1) {
    state = (state * 1103515245 + 12345) % 2147483648;
    const j = state % (i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

/** Turn shares into whole numbers of dots that add up exactly (largest remainder). */
function allot(shares: number[], total: number): number[] {
  const sum = shares.reduce((a, b) => a + b, 0) || 1;
  const exact = shares.map((share) => (share / sum) * total);
  const counts = exact.map(Math.floor);
  let left = total - counts.reduce((a, b) => a + b, 0);
  const byRemainder = exact.map((value, index) => ({ index, rest: value - Math.floor(value) })).sort((a, b) => b.rest - a.rest);
  for (const { index } of byRemainder) {
    if (left <= 0) break;
    counts[index] += 1;
    left -= 1;
  }
  return counts;
}

/**
 * The population as a village of dots. Each dot is an equal share of the
 * population, coloured by its strategy. Press play to watch the generations pass.
 */
export function Village({ ids, names, colours, path }: VillageProps) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const order = useMemo(() => scatter(DOTS), []);
  const timer = useRef(0);
  const last = path.length - 1;
  const at = Math.min(step, last);
  const row = path[at];

  // A new tournament starts the village again from the first generation.
  useEffect(() => {
    setStep(0);
    setPlaying(false);
  }, [path]);

  useEffect(() => {
    if (!playing) return undefined;
    timer.current = window.setInterval(() => {
      setStep((current) => {
        if (current >= last) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, STEP_MS);
    return () => window.clearInterval(timer.current);
  }, [playing, last]);

  const counts = allot(ids.map((id) => row?.[id] ?? 0), DOTS);
  const colourOf: string[] = new Array(DOTS).fill('#d5dbe6');
  let filled = 0;
  ids.forEach((id, index) => {
    for (let k = 0; k < counts[index]; k += 1) colourOf[order[filled + k]] = colours[id];
    filled += counts[index];
  });

  const play = () => {
    if (prefersStill()) {
      setStep(last);
      return;
    }
    if (at >= last) setStep(0);
    setPlaying(!playing);
  };

  return (
    <div className="village night">
      <div className="village-head">
        <div>
          <h3>The village</h3>
          <p>
            {formatInt(DOTS)} dots, each an equal share of the population. Generation{' '}
            <strong>{formatInt(row?.generation ?? 0)}</strong>
          </p>
        </div>
        <button type="button" className="village-play" onClick={play} aria-label={playing ? 'Pause the generations' : 'Play the generations'}>
          {playing ? <PauseIcon /> : <PlayIcon />}
          <span>{playing ? 'Pause' : at >= last ? 'Play again' : 'Play'}</span>
        </button>
      </div>
      <div className="village-dots" role="img" aria-label={`The population at generation ${row?.generation ?? 0}: ${ids.map((id, index) => `${names[id]} ${counts[index]} of ${DOTS} dots`).join(', ')}.`}>
        {colourOf.map((colour, index) => (
          <i key={index} style={{ background: colour }} />
        ))}
      </div>
      <label className="village-scrub">
        <span className="sr-only">Generation</span>
        <input
          type="range"
          min={0}
          max={last}
          step={1}
          value={at}
          aria-valuetext={`Generation ${row?.generation ?? 0}`}
          onChange={(event) => {
            setPlaying(false);
            setStep(Number(event.target.value));
          }}
        />
      </label>
      <ul className="village-key">
        {ids.map((id, index) => (
          <li key={id} className={counts[index] === 0 ? 'gone' : undefined}>
            <i style={{ background: colours[id] }} />
            <span>{names[id]}</span>
            <strong>{counts[index]}</strong>
          </li>
        ))}
      </ul>
    </div>
  );
}
