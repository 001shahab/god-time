import { useEffect, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { useReveal } from '../hooks/useReveal';
import { MODULES, findModule, findPart } from '../modules/registry';
import { Arrow } from './Icons';
import { HonestyPanels, type Source } from './InfoPanel';
import { LabelBadge, type Label } from './LabelBadge';
import { PageHero } from './PageHero';
import { Vignette } from './Vignette';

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
 * The frame every model shares: where it sits in the book, its title and label,
 * a short lede, the three honesty panels, the content, and the way onward.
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
  const part = findPart(info.part);
  const previous = index > 0 ? MODULES[index - 1] : undefined;
  const next = index < MODULES.length - 1 ? MODULES[index + 1] : undefined;

  return (
    <article className="page">
      <PageHero
        top={
          <>
            <nav className="crumbs" aria-label="Where you are">
              <Link to="/">Home</Link>
              <span aria-hidden="true">/</span>
              <Link to={`/#part-${info.part}`}>
                Part {part?.roman}: {part?.title}
              </Link>
            </nav>
            <nav className="stepper" aria-label="Step through the models">
              {previous ? (
                <Link to={`/models/${previous.slug}`} aria-label={`Previous model: ${previous.title}`}>
                  <Arrow back />
                </Link>
              ) : (
                <span className="off" aria-hidden="true">
                  <Arrow back />
                </span>
              )}
              <span className="num">
                {index + 1} of {MODULES.length}
              </span>
              {next ? (
                <Link to={`/models/${next.slug}`} aria-label={`Next model: ${next.title}`}>
                  <Arrow />
                </Link>
              ) : (
                <span className="off" aria-hidden="true">
                  <Arrow />
                </span>
              )}
            </nav>
          </>
        }
        title={info.title}
        kicker={info.question}
        meta={
          <div className="badge-row">
            <LabelBadge label={info.label} />
            {info.labelNote ? <span className="badge-note">{info.labelNote}</span> : null}
          </div>
        }
        lede={lede}
        art={<Vignette slug={slug} />}
      />

      <div className="container page-body">
        <HonestyPanels assumptions={assumptions} limits={limits} sources={sources} />

        {children}

        <nav className="onward" aria-label="Other models">
          {next ? (
            <Link className="onward-next night" to={`/models/${next.slug}`}>
              <span className="onward-text">
                <small>Up next</small>
                <strong>{next.question}</strong>
                <span>{next.title}</span>
              </span>
              <span className="onward-art">
                <Vignette slug={next.slug} />
              </span>
            </Link>
          ) : (
            <Link className="onward-next night" to="/">
              <span className="onward-text">
                <small>You have reached the end</small>
                <strong>Back to the six parts</strong>
                <span>Choose another question to explore</span>
              </span>
              <span className="onward-art">
                <Vignette slug={MODULES[0].slug} />
              </span>
            </Link>
          )}
          <div className="onward-links">
            {previous ? (
              <Link to={`/models/${previous.slug}`}>
                <Arrow back />
                <span>{previous.title}</span>
              </Link>
            ) : (
              <span />
            )}
            <Link to="/#parts">
              <span>All six parts</span>
            </Link>
          </div>
        </nav>
      </div>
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
  /** A label for this section alone, for models that mix labels. */
  label?: Label;
}

/** One titled section of a model, with optional controls beside the content. */
export function Section({ title, intro, controls, children, id, label }: SectionProps) {
  const ref = useReveal<HTMLElement>();
  return (
    <section className="section reveal" id={id} ref={ref}>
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
