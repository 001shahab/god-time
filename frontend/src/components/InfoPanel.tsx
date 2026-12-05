import type { ReactNode } from 'react';

export interface Source {
  citation: string;
  url?: string | null;
  note?: string;
}

/** One collapsible panel. */
export function InfoPanel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="info-panel">
      <summary>{title}</summary>
      <div className="info-body">{children}</div>
    </details>
  );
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

interface HonestyProps {
  assumptions: ReactNode[];
  limits: ReactNode[];
  sources: Source[];
}

/**
 * The three panels every module must show:
 * Assumptions, What this does not show, and Sources.
 */
export function HonestyPanels({ assumptions, limits, sources }: HonestyProps) {
  return (
    <div className="info-panels" aria-label="About this model">
      <InfoPanel title="Assumptions">
        <BulletList items={assumptions} />
      </InfoPanel>
      <InfoPanel title="What this does not show">
        <BulletList items={limits} />
      </InfoPanel>
      <InfoPanel title="Sources">
        <SourceList sources={sources} />
      </InfoPanel>
    </div>
  );
}
