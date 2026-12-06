import type { PointerEvent } from 'react';
import { Link } from 'react-router-dom';
import { Arrow } from '../components/Icons';
import { LABEL_MEANING, LabelBadge, type Label } from '../components/LabelBadge';
import { Reveal } from '../components/Reveal';
import { Spotlight } from '../components/Spotlight';
import { Starfield } from '../components/Starfield';
import { Vignette } from '../components/Vignette';
import { MODULES, PARTS } from '../modules/registry';

const LABELS: Label[] = ['Model', 'Structure', 'Analogy'];

/** Lets each card know where the pointer is, for the soft light that follows it. */
function trackPointer(event: PointerEvent<HTMLElement>) {
  for (const card of event.currentTarget.querySelectorAll<HTMLElement>('.module-card')) {
    const box = card.getBoundingClientRect();
    card.style.setProperty('--mx', `${event.clientX - box.left}px`);
    card.style.setProperty('--my', `${event.clientY - box.top}px`);
  }
}

function countLabel(count: number): string {
  if (count === 0) return 'Read in the book';
  return count === 1 ? '1 experience' : `${count} experiences`;
}

export default function Home() {
  return (
    <div className="home night">
      <section className="hero">
        <Starfield lively />
        <div className="hero-glow" aria-hidden="true" />
        <div className="container hero-inner">
          <div className="hero-text">
            <p className="eyebrow">Six parts. Twelve living ideas.</p>
            <h1>
              The Mathematics of God
              <em>Interactive Models</em>
            </h1>
            <p className="lede">
              Touch a question. Watch the answer move. This is the companion to the book by Prof.
              Gholamreza (Shahab) Anbarjafari: clear, honest, and built for anyone who wants to feel
              the ideas, not only read them.
            </p>
            <div className="hero-actions">
              <a className="btn btn-gold" href="#parts">
                Enter the six parts
                <Arrow />
              </a>
              <Link className="btn btn-ghost" to={`/models/${MODULES[0].slug}`}>
                Or begin with the first question
              </Link>
            </div>
            <ol className="hero-steps" aria-label="How to browse">
              <li>
                <span>1</span>
                Pick a part
              </li>
              <li>
                <span>2</span>
                Open a question
              </li>
              <li>
                <span>3</span>
                Move a slider
              </li>
            </ol>
          </div>
          <Spotlight />
        </div>
      </section>

      <section className="container parts-nav" id="parts" aria-labelledby="parts-title">
        <Reveal className="parts-nav-head">
          <h2 id="parts-title">The six parts</h2>
          <p>
            The book has six parts. Each one opens a door. Start wherever you feel curious. You do
            not need mathematics to begin.
          </p>
        </Reveal>
        <ol className="part-tiles">
          {PARTS.map((part, index) => {
            const count = MODULES.filter((module) => module.part === part.number).length;
            const first = MODULES.find((module) => module.part === part.number);
            const body = (
              <>
                <span className="part-tile-roman" aria-hidden="true">
                  {part.roman}
                </span>
                <span className="part-tile-copy">
                  {index === 0 ? <span className="part-pill">Start here</span> : null}
                  <span className="part-tile-title">
                    <span className="sr-only">Part {part.roman}: </span>
                    {part.title}
                  </span>
                  <span className="part-tile-blurb">{part.blurb}</span>
                  <small>
                    {countLabel(count)}
                    {first ? ` · First question: ${first.question}` : ''}
                  </small>
                </span>
              </>
            );
            return (
              <li key={part.number}>
                <Reveal order={index}>
                  {count === 0 ? (
                    <div className="part-tile is-quiet">{body}</div>
                  ) : (
                    <a className={`part-tile${index === 0 ? ' is-start' : ''}`} href={`#part-${part.number}`}>
                      {body}
                    </a>
                  )}
                </Reveal>
              </li>
            );
          })}
        </ol>
      </section>

      {PARTS.map((part) => {
        const modules = MODULES.filter((module) => module.part === part.number);
        return (
          <section
            className="container part"
            key={part.number}
            id={`part-${part.number}`}
            aria-labelledby={`part-title-${part.number}`}
          >
            <Reveal className="part-head">
              <span className="part-roman" aria-hidden="true">
                {part.roman}
              </span>
              <div>
                <p className="eyebrow">Part {part.roman}</p>
                <h2 id={`part-title-${part.number}`}>{part.title}</h2>
                <p className="part-blurb">{part.blurb}</p>
              </div>
            </Reveal>
            {modules.length === 0 ? (
              <Reveal>
                <p className="part-empty">
                  This part lives in the book alone. Some ideas are better read than simulated.
                </p>
              </Reveal>
            ) : (
              <div className={`module-grid count-${modules.length}`} onPointerMove={trackPointer}>
                {modules.map((module, index) => (
                  <Reveal key={module.slug} order={index}>
                    <Link className="module-card" to={`/models/${module.slug}`}>
                      <span className="module-art">
                        <Vignette slug={module.slug} />
                      </span>
                      <span className="module-body">
                        <span className="module-name">{module.title}</span>
                        <h3>{module.question}</h3>
                        <p>{module.description}</p>
                        <span className="module-foot">
                          <LabelBadge label={module.label} />
                          <span className="go">
                            Try it
                            <Arrow />
                          </span>
                        </span>
                      </span>
                    </Link>
                  </Reveal>
                ))}
              </div>
            )}
          </section>
        );
      })}

      <section className="container labels" aria-labelledby="labels-title">
        <Reveal className="labels-head">
          <h2 id="labels-title">Three honest labels</h2>
          <p>
            Every experience carries one label. It tells you how much weight the mathematics can
            bear, before you touch a single control.
          </p>
        </Reveal>
        <div className="label-guide">
          {LABELS.map((label, index) => (
            <Reveal key={label} order={index}>
              <div className="label-card">
                <LabelBadge label={label} />
                <p>{LABEL_MEANING[label]}</p>
              </div>
            </Reveal>
          ))}
        </div>
        <Reveal>
          <p className="labels-more">
            Want to know how these pages are built and checked?{' '}
            <Link to="/about">Read about the models</Link>.
          </p>
        </Reveal>
      </section>
    </div>
  );
}
