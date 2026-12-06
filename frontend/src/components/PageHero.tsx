import type { ReactNode } from 'react';
import { Starfield } from './Starfield';

interface PageHeroProps {
  /** A row above the title: where you are, and how to move on. */
  top?: ReactNode;
  title: string;
  /** A short line in italics under the title. */
  kicker?: ReactNode;
  /** Badges or other small items under the title. */
  meta?: ReactNode;
  lede?: ReactNode;
  /** A picture beside the text. */
  art?: ReactNode;
  children?: ReactNode;
}

/** The dark band at the top of a page: night sky, title, a few words. */
export function PageHero({ top, title, kicker, meta, lede, art, children }: PageHeroProps) {
  return (
    <header className="page-hero night">
      <Starfield density={0.7} />
      <div className="container page-hero-inner">
        {top ? <div className="page-hero-top">{top}</div> : null}
        <div className={`page-hero-grid${art ? ' with-art' : ''}`}>
          <div className="page-hero-text">
            <h1>{title}</h1>
            {kicker ? <p className="kicker">{kicker}</p> : null}
            {meta}
            {lede ? <p className="lede">{lede}</p> : null}
            {children}
          </div>
          {art ? <div className="page-hero-art">{art}</div> : null}
        </div>
      </div>
    </header>
  );
}
