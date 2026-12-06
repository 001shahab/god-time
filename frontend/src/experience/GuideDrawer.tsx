import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { prefersStill, useExperience, useSlice } from './Experience';
import { Spark } from './ExplainButton';
import { STORIES } from './story';
import type { Turn } from './store';

const NONE: Turn[] = [];

/** Shows text as if it were being written, a few letters at a time. */
function useTyped(text: string, live: boolean): string {
  const [count, setCount] = useState(live ? 0 : text.length);
  const started = useRef(live);

  useEffect(() => {
    if (!started.current || prefersStill()) {
      setCount(text.length);
      return undefined;
    }
    let frame = 0;
    const step = () => {
      setCount((shown) => {
        if (shown >= text.length) return shown;
        // Catch up faster when the answer has run far ahead.
        return Math.min(text.length, shown + Math.max(2, Math.ceil((text.length - shown) / 18)));
      });
      frame = window.requestAnimationFrame(step);
    };
    frame = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(frame);
  }, [text]);

  return text.slice(0, count);
}

interface AnswerProps {
  turn: Turn;
  slug: string;
  label: string;
  /** Called as the answer grows, so the panel can keep it in view. */
  onGrow: () => void;
}

function Answer({ turn, slug, label, onGrow }: AnswerProps) {
  const typed = useTyped(turn.text, Boolean(turn.streaming));
  const writing = Boolean(turn.streaming) || typed.length < turn.text.length;
  const story = STORIES[slug];

  useEffect(() => {
    onGrow();
  }, [typed, writing, turn.error, onGrow]);

  if (turn.error) {
    return (
      <div className="guide-turn guide-answer">
        <p className="guide-error">{turn.error}</p>
        {story ? (
          <div className="guide-fallback">
            <strong>Meanwhile, the idea in a minute</strong>
            <p>{story.minute}</p>
          </div>
        ) : null}
      </div>
    );
  }

  const paragraphs = typed.split(/\n{2,}/).filter((part) => part.trim() !== '');
  return (
    <div className="guide-turn guide-answer" aria-live="polite" aria-busy={writing}>
      {paragraphs.length === 0 ? (
        <p className="guide-thinking" aria-label="The guide is thinking">
          <span />
          <span />
          <span />
        </p>
      ) : (
        paragraphs.map((part, index) => (
          <p key={index}>
            {part}
            {writing && index === paragraphs.length - 1 ? <span className="guide-caret" aria-hidden="true" /> : null}
          </p>
        ))
      )}
      {!writing ? (
        <footer className="guide-foot">
          {turn.sources && turn.sources.length > 0 ? (
            <p className="guide-sources">
              <strong>From the book: </strong>
              {turn.sources.map((source, index) => (
                <span key={`${source.heading}-${source.page}`}>
                  {index > 0 ? '; ' : ''}
                  {source.heading || source.section}, page {source.page}
                </span>
              ))}
            </p>
          ) : null}
          <p className="guide-label">{label}</p>
        </footer>
      ) : null}
    </div>
  );
}

/**
 * The guide: a panel beside the page where a reader can have any part of the
 * model explained, said more simply, taken deeper, or found in the book.
 */
export function GuideDrawer() {
  const store = useExperience();
  const open = useSlice((state) => state.guideOpen, false);
  const thread = useSlice((state) => state.thread, NONE);
  const busy = useSlice((state) => state.busy, false);
  const focus = useSlice((state) => state.focus, null);
  const status = useSlice((state) => state.status, null);
  const [question, setQuestion] = useState('');
  const panel = useRef<HTMLElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const opener = useRef<Element | null>(null);

  // Move focus into the guide when it opens, and back to where it came from after.
  useEffect(() => {
    if (open) {
      opener.current = document.activeElement;
      panel.current?.focus({ preventScroll: true });
    } else if (opener.current instanceof HTMLElement && document.contains(opener.current)) {
      opener.current.focus({ preventScroll: true });
    }
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') store?.closeGuide();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, store]);

  // A closed guide takes no focus and is skipped by screen readers.
  useEffect(() => {
    if (panel.current) panel.current.inert = !open;
  }, [open, store]);

  // Keep the newest words in view, unless the reader has scrolled back up.
  const stick = useRef(true);
  const follow = useCallback(() => {
    const node = scroller.current;
    if (node && stick.current) node.scrollTop = node.scrollHeight;
  }, []);
  useEffect(() => {
    stick.current = true;
    follow();
  }, [thread.length, follow]);

  useEffect(() => {
    document.body.classList.toggle('guide-open', open);
    return () => document.body.classList.remove('guide-open');
  }, [open]);

  if (!store || !status) return null;

  const send = (event: FormEvent) => {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    setQuestion('');
    store.ask('ask', undefined, text);
  };

  const answered = thread.some((turn) => turn.role === 'assistant' && !turn.streaming && !turn.error);

  return (
    <aside
      ref={panel}
      className={`guide night${open ? ' is-open' : ''}`}
      aria-label="Guide"
      aria-hidden={!open}
      tabIndex={-1}
    >
      <header className="guide-head">
        <span className="guide-mark">
          <Spark size={18} />
        </span>
        <div>
          <strong>Guide</strong>
          <small>{focus?.title ? `About: ${focus.title}` : 'Ask about this page'}</small>
        </div>
        <button type="button" className="guide-close" onClick={() => store.closeGuide()} aria-label="Close the guide">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <path d="M4.5 4.5l9 9M13.5 4.5l-9 9" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
          </svg>
        </button>
      </header>

      <div
        className="guide-body"
        ref={scroller}
        onScroll={(event) => {
          const node = event.currentTarget;
          stick.current = node.scrollHeight - node.scrollTop - node.clientHeight < 60;
        }}
      >
        {thread.length === 0 ? (
          <div className="guide-empty">
            <p>
              Press <em>Explain</em> on any section, chart or number. Or ask a question about this page below.
            </p>
            <p className="guide-label">{status.label}</p>
          </div>
        ) : (
          thread.map((turn) =>
            turn.role === 'user' ? (
              <p className="guide-turn guide-question" key={turn.id}>
                {turn.text}
              </p>
            ) : (
              <Answer key={turn.id} turn={turn} slug={store.slug} label={status.label} onGrow={follow} />
            ),
          )
        )}
      </div>

      <div className="guide-actions">
        {answered ? (
          <div className="guide-chips">
            <button type="button" disabled={busy} onClick={() => store.ask('simpler')}>
              Simpler
            </button>
            <button type="button" disabled={busy} onClick={() => store.ask('deeper')}>
              Go deeper
            </button>
            {status.book ? (
              <button type="button" disabled={busy} onClick={() => store.ask('book')}>
                Where in the book?
              </button>
            ) : null}
          </div>
        ) : null}
        <form className="guide-form" onSubmit={send}>
          <label className="sr-only" htmlFor="guide-question">
            Ask about this page
          </label>
          <input
            id="guide-question"
            type="text"
            value={question}
            maxLength={500}
            placeholder="Ask about this page"
            autoComplete="off"
            onChange={(event) => setQuestion(event.target.value)}
          />
          <button type="submit" disabled={busy || question.trim() === ''} aria-label="Send the question">
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
              <path d="M9 14.5v-11M4.5 8 9 3.5 13.5 8" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </form>
      </div>
    </aside>
  );
}
