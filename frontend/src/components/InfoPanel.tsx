import { useId, useState, type ReactNode } from 'react';

export interface Source {
  citation: string;
  url?: string | null;
  note?: string;
}

function BulletList({ items }: { items: ReactNode[] }) {
  return (
    <ul>
      {items.map((item, index) => (
        <li key={index}>{item}</li>
      ))}
    </ul>
  );
}

export function SourceList({ sources }: { sources: Source[] }) {
  return (
    <ul>
      {sources.map((source) => (
        <li key={source.citation}>
          {source.citation}
          {source.url ? (
            <>
              {' '}
              <a href={source.url} target="_blank" rel="noreferrer">
                {source.url.replace(/^https?:\/\//, '')}
              </a>
            </>
          ) : null}
          {source.note ? <> {source.note}</> : null}
        </li>
      ))}
    </ul>
  );
}

// One small picture per panel, so the three are easy to tell apart.
const ICONS: Record<string, ReactNode> = {
  assumptions: <path d="M4 17h16M7 17V9l5-4 5 4v8M10.5 17v-4h3v4" />,
  limits: <path d="M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18ZM5.8 5.8l12.4 12.4" />,
  sources: <path d="M5 4.5h9.5a3 3 0 0 1 3 3V20H8a3 3 0 0 1-3-3V4.5ZM5 17a3 3 0 0 1 3-3h9.5M9 8.5h5" />,
};

interface HonestyProps {
  assumptions: ReactNode[];
  limits: ReactNode[];
  sources: Source[];
}

/**
 * The three panels every model must show:
 * Assumptions, What this does not show, and Sources.
 * They sit side by side. One opens at a time.
 */
export function HonestyPanels({ assumptions, limits, sources }: HonestyProps) {
  const [open, setOpen] = useState<string | null>(null);
  const base = useId();
  const panels = [
    { id: 'assumptions', title: 'Assumptions', hint: 'What this model takes for granted', body: <BulletList items={assumptions} /> },
    { id: 'limits', title: 'What this does not show', hint: 'Where the model stops', body: <BulletList items={limits} /> },
    { id: 'sources', title: 'Sources', hint: 'Where the data and methods come from', body: <SourceList sources={sources} /> },
  ];

  return (
    <section className="honesty" aria-label="About this model">
      <div className="honesty-tabs">
        {panels.map((panel) => (
          <button
            key={panel.id}
            type="button"
            className="honesty-tab"
            aria-expanded={open === panel.id}
            aria-controls={`${base}-${panel.id}`}
            onClick={() => setOpen(open === panel.id ? null : panel.id)}
          >
            <svg className="honesty-icon" width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
              {ICONS[panel.id]}
            </svg>
            <span className="honesty-words">
              <strong>{panel.title}</strong>
              <small>{panel.hint}</small>
            </span>
            <span className="honesty-chevron" aria-hidden="true" />
          </button>
        ))}
      </div>
      {panels.map((panel) => (
        <div
          key={panel.id}
          id={`${base}-${panel.id}`}
          className="honesty-body info-body"
          role="region"
          aria-label={panel.title}
          hidden={open !== panel.id}
        >
          {panel.body}
        </div>
      ))}
    </section>
  );
}
