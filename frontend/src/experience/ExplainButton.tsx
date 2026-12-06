import { useContext, type RefObject } from 'react';
import { visibleText, type Focus } from './context';
import { SectionContext, useExperience, useSlice } from './Experience';

/** The small star that marks everything the guide can do. */
export function Spark({ size = 16 }: { size?: number }) {
  return (
    <svg className="spark" width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      <path
        d="M8 1.2c.5 3.4 1.9 4.8 5.3 5.3-3.4.5-4.8 1.9-5.3 5.3-.5-3.4-1.9-4.8-5.3-5.3 3.4-.5 4.8-1.9 5.3-5.3Z"
        fill="currentColor"
      />
      <path d="M13 10.6c.2 1.3.7 1.8 2 2-1.3.2-1.8.7-2 2-.2-1.3-.7-1.8-2-2 1.3-.2 1.8-.7 2-2Z" fill="currentColor" />
    </svg>
  );
}

interface ExplainButtonProps {
  kind: Focus['kind'];
  title: string;
  /** The element whose visible words are sent to the guide. */
  target: RefObject<HTMLElement>;
  /** A round button with no words, for use beside a number. */
  dot?: boolean;
}

/**
 * Opens the guide on one section, chart or number.
 * It is shown only where the guide is switched on.
 */
export function ExplainButton({ kind, title, target, dot }: ExplainButtonProps) {
  const store = useExperience();
  const section = useContext(SectionContext);
  const available = useSlice((state) => state.status.available, false);
  if (!store || !available) return null;

  const open = () => {
    const text = visibleText(target.current);
    store.ask(kind === 'number' ? 'why' : 'explain', { kind, title, text, section: section || undefined });
  };

  if (dot) {
    return (
      <button type="button" className="explain explain-dot" onClick={open} aria-label={`Why this number? ${title}`} title="Why this number?">
        <Spark size={13} />
      </button>
    );
  }
  return (
    <button type="button" className="explain" onClick={open} aria-label={`Explain: ${title}`}>
      <Spark />
      <span>Explain</span>
    </button>
  );
}
