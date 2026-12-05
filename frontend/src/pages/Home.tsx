import { Link } from 'react-router-dom';
import { LABEL_MEANING, LabelBadge, type Label } from '../components/LabelBadge';
import { MODULES, PARTS } from '../modules/registry';

const LABELS: Label[] = ['Model', 'Structure', 'Analogy'];

export default function Home() {
  return (
    <div className="container">
      <section className="hero">
        <p className="eyebrow">Companion to the book</p>
        <h1>
          The Mathematics of God
          <span>Interactive Models</span>
        </h1>
        <p className="lede">
          These are the mathematical models behind the book by Prof. Gholamreza (Shahab)
          Anbarjafari. Move a slider, watch the result change, and read in plain words what each
          model shows and what it does not. Nothing here proves or disproves God. Each model is a
          careful way to think, and every one states its assumptions.
        </p>
        <div className="hero-actions">
          <Link className="btn btn-primary" to="/models/six-days">
            Start with Chapter 1
          </Link>
          <a className="btn" href="#models">
            See all twelve models
          </a>
        </div>
      </section>

      <section className="section" aria-labelledby="labels-title">
        <div className="section-head">
          <h2 id="labels-title">Three honest labels</h2>
          <p>
            Every model carries one label at the top. It tells you how much weight the mathematics
            can bear.
          </p>
        </div>
        <div className="label-guide">
          {LABELS.map((label) => (
            <div className="panel" key={label}>
              <LabelBadge label={label} />
              <p>{LABEL_MEANING[label]}</p>
            </div>
          ))}
        </div>
      </section>

      <div id="models">
        {PARTS.map((part) => {
          const modules = MODULES.filter((module) => module.part === part.number);
          return (
            <section className="part" key={part.number} aria-labelledby={`part-${part.number}`}>
              <div className="part-head">
                <p className="eyebrow">Part {part.roman}</p>
                <h2 id={`part-${part.number}`}>{part.title}</h2>
              </div>
              {modules.length === 0 ? (
                <p className="part-empty">
                  This part of the book has no interactive model. Its ideas are best read on the
                  page.
                </p>
              ) : (
                <div className="module-grid">
                  {modules.map((module) => (
                    <Link className="module-card" key={module.slug} to={`/models/${module.slug}`}>
                      <div className="module-card-top">
                        <span className="eyebrow">Chapter {module.chapter}</span>
                        <LabelBadge label={module.label} />
                      </div>
                      <h3>{module.title}</h3>
                      <p>{module.description}</p>
                      <span className="go" aria-hidden="true">
                        Open the model →
                      </span>
                    </Link>
                  ))}
                </div>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}
