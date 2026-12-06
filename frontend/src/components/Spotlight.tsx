import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { MODULES, findPart } from '../modules/registry';
import { Arrow, PauseIcon, PlayIcon } from './Icons';
import { Vignette } from './Vignette';

const SECONDS_PER_MODEL = 6;

/**
 * A card on the home page that shows one model at a time and moves on by itself.
 * It waits while the pointer or the keyboard focus is on it, it can be paused,
 * and it does not move at all for readers who ask for reduced motion.
 */
export function Spotlight() {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [held, setHeld] = useState(false);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const running = playing && !held && !still;

  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setTimeout(() => setIndex((value) => (value + 1) % MODULES.length), SECONDS_PER_MODEL * 1000);
    return () => window.clearTimeout(timer);
  }, [running, index]);

  const step = (by: number) => setIndex((value) => (value + by + MODULES.length) % MODULES.length);
  const module = MODULES[index];
  const part = findPart(module.part);

  return (
    <section
      className="spotlight"
      aria-label="A model to try"
      onPointerEnter={() => setHeld(true)}
      onPointerLeave={() => setHeld(false)}
      onFocus={() => setHeld(true)}
      onBlur={() => setHeld(false)}
    >
      <div className="spotlight-art" key={`art-${module.slug}`}>
        <Vignette slug={module.slug} />
      </div>
      <div className="spotlight-text" key={`text-${module.slug}`} aria-live={running ? 'off' : 'polite'}>
        <p className="eyebrow">
          Part {part?.roman} · {part?.title}
        </p>
        <p className="spotlight-question">{module.question}</p>
        <p className="spotlight-title">{module.title}</p>
      </div>
      <div className="spotlight-foot">
        <Link className="btn btn-light" to={`/models/${module.slug}`} aria-label={`Try this model: ${module.title}`}>
          Try this model
          <Arrow />
        </Link>
        <div className="spotlight-controls">
          <button type="button" className="round" aria-label="Previous model" onClick={() => step(-1)}>
            <Arrow back />
          </button>
          {still ? null : (
            <button
              type="button"
              className="round"
              aria-label={playing ? 'Pause the slideshow' : 'Play the slideshow'}
              onClick={() => setPlaying((value) => !value)}
            >
              {playing ? <PauseIcon /> : <PlayIcon />}
            </button>
          )}
          <button type="button" className="round" aria-label="Next model" onClick={() => step(1)}>
            <Arrow />
          </button>
        </div>
      </div>
      <div className="spotlight-progress" aria-hidden="true">
        <span className="num">
          {index + 1} / {MODULES.length}
        </span>
        <span className="spotlight-bar">
          <i key={index} className={running ? 'run' : undefined} style={{ animationDuration: `${SECONDS_PER_MODEL}s` }} />
        </span>
      </div>
    </section>
  );
}
