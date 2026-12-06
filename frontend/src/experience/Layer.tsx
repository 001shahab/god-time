import { Suspense, lazy, useEffect, useRef, useState } from 'react';
import { PauseIcon, PlayIcon } from '../components/Icons';
import { moveControls } from '../hooks/useUrlState';
import { prefersStill, useExperience, useSlice } from './Experience';
import { Spark } from './ExplainButton';
import { STORIES } from './story';

// The typesetter is loaded only when a reader opens "For mathematicians".
const Maths = lazy(() => import('./Maths'));

const TOAST_MS = 9000;
const GLIDE_MS = 1500;

function plain(text: string): string {
  return text.replace(/\u2019/g, "'").trim();
}

function findSection(title: string): HTMLElement | null {
  const wanted = plain(title);
  const sections = document.querySelectorAll<HTMLElement>('section.section[data-section]');
  for (const section of sections) {
    if (plain(section.dataset.section ?? '') === wanted) return section;
  }
  return null;
}

/** One line that says what the reader just changed and what moved because of it. */
export function ChangeToast() {
  const store = useExperience();
  const toast = useSlice((state) => state.toast, null);
  const available = useSlice((state) => state.status.available, false);
  const [held, setHeld] = useState(false);

  useEffect(() => {
    if (!toast || held) return undefined;
    const timer = window.setTimeout(() => store?.dismissToast(), TOAST_MS);
    return () => window.clearTimeout(timer);
  }, [toast, held, store]);

  return (
    <div className="change-live" role="status" aria-live="polite">
      {toast && store ? (
        <div
          className="change night"
          key={toast.id}
          onMouseEnter={() => setHeld(true)}
          onMouseLeave={() => setHeld(false)}
          onFocus={() => setHeld(true)}
          onBlur={() => setHeld(false)}
        >
          <div className="change-text">
            <p className="change-cause">
              You set <strong>{toast.control}</strong> to <strong>{toast.value}</strong>.
            </p>
            <ul>
              {toast.changes.map((change) => (
                <li key={change.label}>
                  <span>{change.label}</span>
                  <span className="change-move">
                    <s>{change.from}</s>
                    <svg width="14" height="10" viewBox="0 0 14 10" aria-hidden="true">
                      <path d="M1 5h11M8.5 1.5 12 5 8.5 8.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    <span className="sr-only"> became </span>
                    <strong>{change.to}</strong>
                  </span>
                </li>
              ))}
            </ul>
            {toast.more > 0 ? (
              <p className="change-more">
                and {toast.more} more {toast.more === 1 ? 'number' : 'numbers'} on the page.
              </p>
            ) : null}
          </div>
          <div className="change-buttons">
            {available ? (
              <button type="button" className="change-why" onClick={() => store.explainToast()}>
                <Spark size={14} />
                Why?
              </button>
            ) : null}
            <button type="button" className="change-close" onClick={() => store.dismissToast()} aria-label="Dismiss">
              <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
                <path d="M3 3l8 8M11 3l-8 8" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

/** The guided tour: it brings a section into view, moves a control and says one thing. */
export function TourBar() {
  const store = useExperience();
  const tour = useSlice((state) => state.tour, null);
  const index = tour?.index ?? -1;
  const playing = tour?.playing ?? false;
  const beat = tour ? tour.beats[tour.index] : undefined;
  const [progress, setProgress] = useState(0);
  const bar = useRef<HTMLDivElement>(null);

  // Carry out a beat: show its section, then move its controls.
  useEffect(() => {
    if (!beat) return undefined;
    const still = prefersStill();
    const section = findSection(beat.section);
    document.querySelectorAll('.is-touring').forEach((node) => node.classList.remove('is-touring'));
    const timers: number[] = [];
    // Bring the section to the top of the window, unless it is already there.
    const show = () => {
      if (!section) return;
      const header = document.querySelector('.header')?.getBoundingClientRect().height ?? 64;
      const offset = section.getBoundingClientRect().top - header - 8;
      if (Math.abs(offset) > 16) window.scrollBy({ top: offset, behavior: still ? 'auto' : 'smooth' });
    };
    if (section) {
      section.classList.add('in', 'is-touring');
      show();
    }
    if (beat.from) moveControls(beat.from, 0);
    if (beat.set) {
      const patch = beat.set;
      // Wait for the section to arrive before the controls start to move.
      timers.push(window.setTimeout(() => moveControls(patch, still || beat.jump ? 0 : GLIDE_MS), still ? 0 : 650));
    }
    // The page above can change height when the controls move. Look again once it has settled.
    timers.push(window.setTimeout(show, 2700));
    return () => timers.forEach((timer) => window.clearTimeout(timer));
  }, [beat]);

  useEffect(() => {
    if (tour) return undefined;
    document.querySelectorAll('.is-touring').forEach((node) => node.classList.remove('is-touring'));
    return undefined;
  }, [tour]);

  useEffect(() => {
    if (index >= 0) bar.current?.focus({ preventScroll: true });
  }, [index]);

  // While playing, each beat stays long enough to be read, then the next one comes.
  useEffect(() => {
    setProgress(0);
    if (!beat || !playing || prefersStill()) return undefined;
    const length = 3200 + beat.say.length * 55;
    const began = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const share = Math.min(1, (now - began) / length);
      setProgress(share);
      if (share >= 1) store?.goTour(index + 1);
      else frame = window.requestAnimationFrame(tick);
    };
    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [beat, playing, index, store]);

  useEffect(() => {
    if (!tour) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') store?.endTour();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tour, store]);

  if (!store || !tour || !beat) return null;
  const last = index === tour.beats.length - 1;
  const auto = playing && !prefersStill();

  return (
    <div className="tour night" role="region" aria-label="Guided tour" tabIndex={-1} ref={bar}>
      <div className="tour-progress" aria-hidden="true">
        {tour.beats.map((_, step) => (
          <span key={step} className={step < index ? 'done' : step === index ? 'now' : ''}>
            <i style={{ transform: `scaleX(${step < index ? 1 : step === index ? (auto ? progress : 1) : 0})` }} />
          </span>
        ))}
      </div>
      <p className="tour-count">
        Play the idea <span>{index + 1} of {tour.beats.length}</span>
      </p>
      <p className="tour-say" aria-live="polite" key={index}>
        {beat.say}
      </p>
      <div className="tour-buttons">
        <button type="button" className="tour-quiet" onClick={() => store.goTour(index - 1)} disabled={index === 0}>
          Back
        </button>
        {prefersStill() ? null : (
          <button type="button" className="tour-quiet tour-icon" onClick={() => store.playTour(!playing)} aria-label={playing ? 'Pause the tour' : 'Play the tour'}>
            {playing ? <PauseIcon /> : <PlayIcon />}
          </button>
        )}
        <button type="button" className="tour-next" onClick={() => store.goTour(index + 1)}>
          {last ? 'Your turn' : 'Next'}
        </button>
        <button type="button" className="tour-quiet" onClick={() => store.endTour()}>
          Skip
        </button>
      </div>
    </div>
  );
}

/** A small floating bar: play the tour, pin the results, open the guide. */
export function Dock() {
  const store = useExperience();
  const pinned = useSlice((state) => state.pinned, null);
  const touring = useSlice((state) => state.tour !== null, false);
  const guideOpen = useSlice((state) => state.guideOpen, false);
  const available = useSlice((state) => state.status.available, false);
  const [shown, setShown] = useState(false);

  // The dock appears once the reader has scrolled past the top of the page.
  useEffect(() => {
    const onScroll = () => setShown(window.scrollY > 520);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  if (!store || touring) return null;
  const hasTour = store.beats.length > 0;

  return (
    <div className={`dock night${shown ? ' is-shown' : ''}${guideOpen ? ' is-aside' : ''}`} role="toolbar" aria-label="Page tools">
      {hasTour ? (
        <button type="button" onClick={() => store.startTour()} tabIndex={shown ? 0 : -1}>
          <PlayIcon />
          <span>Play the idea</span>
        </button>
      ) : null}
      <button
        type="button"
        onClick={() => store.togglePin()}
        aria-pressed={pinned !== null}
        tabIndex={shown ? 0 : -1}
        title="Keep these results on screen while you change the controls"
      >
        <svg className="icon" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
          <path d="M6.5 2.500h5l-.8 4.5 2.3 2.500h-8l2.3-2.500zM9 9.500v6" fill={pinned ? 'currentColor' : 'none'} stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span>{pinned ? 'Unpin' : 'Pin results'}</span>
      </button>
      {available ? (
        <button type="button" className="dock-guide" onClick={() => (guideOpen ? store.closeGuide() : store.openGuide())} aria-pressed={guideOpen} tabIndex={shown ? 0 : -1}>
          <Spark />
          <span>Guide</span>
        </button>
      ) : null}
    </div>
  );
}

type Depth = 'sentence' | 'minute' | 'maths';
const DEPTHS: { value: Depth; label: string }[] = [
  { value: 'sentence', label: 'In one sentence' },
  { value: 'minute', label: 'In a minute' },
  { value: 'maths', label: 'For mathematicians' },
];

/** The idea of a model at three depths, with its hard words and a way to start. */
export function IdeaCard({ slug }: { slug: string }) {
  const store = useExperience();
  const available = useSlice((state) => state.status.available, false);
  const [depth, setDepth] = useState<Depth>('sentence');
  const [word, setWord] = useState<string | null>(null);
  const story = STORIES[slug];
  if (!story) return null;
  const meaning = story.glossary.find(([term]) => term === word)?.[1];
  const hasTour = (store?.beats.length ?? 0) > 0;

  return (
    <section className="idea" aria-label="The idea">
      <div className="idea-main">
        <div className="idea-tabs" role="tablist" aria-label="How deep to go">
          {DEPTHS.map((item) => (
            <button
              key={item.value}
              type="button"
              role="tab"
              id={`idea-tab-${item.value}`}
              aria-selected={depth === item.value}
              aria-controls="idea-panel"
              onClick={() => setDepth(item.value)}
            >
              {item.label}
            </button>
          ))}
        </div>
        <div className={`idea-text idea-${depth}`} role="tabpanel" id="idea-panel" aria-labelledby={`idea-tab-${depth}`} key={depth}>
          {depth === 'maths' ? (
            <Suspense fallback={<p className="idea-wait" />}>
              <Maths text={story.maths} />
            </Suspense>
          ) : (
            <p>{story[depth]}</p>
          )}
        </div>
        <div className="idea-start">
          {hasTour ? (
            <button type="button" className="btn btn-primary idea-play" onClick={() => store?.startTour()}>
              <PlayIcon />
              Play the idea
            </button>
          ) : null}
          {available ? (
            <button type="button" className="btn idea-ask" onClick={() => store?.openGuide()}>
              <Spark />
              Ask the guide
            </button>
          ) : null}
          {hasTour ? <span className="idea-hint">Three short steps. The page moves by itself.</span> : null}
        </div>
      </div>
      <div className="idea-side">
        <figure className="idea-picture">
          <figcaption>A picture from the book</figcaption>
          <p>{story.picture.text}</p>
          <cite>Retold from “{story.picture.heading}”</cite>
        </figure>
        <div className="idea-words">
          <h3>Words on this page</h3>
          <div className="idea-chips">
            {story.glossary.map(([term]) => (
              <button
                key={term}
                type="button"
                aria-expanded={word === term}
                aria-controls="idea-meaning"
                onClick={() => setWord(word === term ? null : term)}
              >
                {term}
              </button>
            ))}
          </div>
          <p className="idea-meaning" id="idea-meaning" aria-live="polite">
            {meaning ? (
              <>
                <strong>{word}.</strong> {meaning}
              </>
            ) : (
              <span className="idea-faint">Tap a word to see what it means.</span>
            )}
          </p>
        </div>
      </div>
    </section>
  );
}
