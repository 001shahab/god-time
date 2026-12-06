import { useEffect, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { MODULES, PARTS, findModule } from '../modules/registry';
import { HonestyPanels, type Source } from './InfoPanel';
import { LabelBadge, type Label } from './LabelBadge';

interface ModulePageProps {
  slug: string;
  /** One or two sentences under the title. */
  lede: ReactNode;
  assumptions: ReactNode[];
  limits: ReactNode[];
  sources: Source[];
  children: ReactNode;
}

/**
 * The frame every module shares: chapter, title, label badge, a short lede,
 * the three honesty panels, the content, and links to the neighbouring models.
 */
export function ModulePage({ slug, lede, assumptions, limits, sources, children }: ModulePageProps) {
  const info = findModule(slug);
  const index = MODULES.findIndex((module) => module.slug === slug);

  useEffect(() => {
    if (info) document.title = `${info.title} | The Mathematics of God`;
    return () => {
      document.title = 'The Mathematics of God: Interactive Models';
    };
  }, [info]);

  if (!info) return null;
  const part = PARTS.find((item) => item.number === info.part);
  const previous = index > 0 ? MODULES[index - 1] : undefined;
  const next = index < MODULES.length - 1 ? MODULES[index + 1] : undefined;

  return (
    <article className="page container">
      <header className="page-head">
        <nav className="breadcrumb" aria-label="Breadcrumb">
          <Link to="/">All models</Link>
          <span className="muted" aria-hidden="true">
            /
          </span>
          <span className="eyebrow">
            Part {part?.roman} · Chapter {info.chapter}
          </span>
        </nav>
        <h1>{info.title}</h1>
        <div className="badge-row">
          <LabelBadge label={info.label} />
          {info.labelNote ? <span className="badge-note">{info.labelNote}</span> : null}
        </div>
        <p className="lede">{lede}</p>
      </header>

      <HonestyPanels assumptions={assumptions} limits={limits} sources={sources} />

      {children}

      <nav className="pager" aria-label="Other models">
        {previous ? (
          <Link to={`/models/${previous.slug}`}>
            <small>Previous · Chapter {previous.chapter}</small>
            {previous.title}
          </Link>
        ) : (
          <span />
        )}
        {next ? (
          <Link className="next" to={`/models/${next.slug}`}>
            <small>Next · Chapter {next.chapter}</small>
            {next.title}
          </Link>
        ) : null}
      </nav>
    </article>
  );
}

interface SectionProps {
  title: string;
  intro?: ReactNode;
  /** Controls for this section. They sit in a left column on wide screens. */
  controls?: ReactNode;
  children: ReactNode;
  id?: string;
  /** A label for this section alone, for modules that mix labels. */
  label?: Label;
}

/** One titled section of a module, with optional controls beside the content. */
export function Section({ title, intro, controls, children, id, label }: SectionProps) {
  return (
    <section className="section" id={id}>
      <div className="section-head">
        {label ? (
          <div>
            <LabelBadge label={label} />
          </div>
        ) : null}
        <h2>{title}</h2>
        {intro ? <p>{intro}</p> : null}
      </div>
      {controls ? (
        <div className="split">
          <div className="controls">{controls}</div>
          <div className="content">{children}</div>
        </div>
      ) : (
        <div className="content">{children}</div>
      )}
    </section>
  );
}
