import { useEffect } from 'react';
import { Link } from 'react-router-dom';
import { BookOffer } from '../components/BookOffer';
import { LABEL_MEANING, LabelBadge, type Label } from '../components/LabelBadge';
import { PageHero } from '../components/PageHero';

const LABELS: Label[] = ['Model', 'Structure', 'Analogy'];
const YEAR = new Date().getFullYear();

export default function About() {
  useEffect(() => {
    document.title = 'About the models | The Mathematics of God';
    return () => {
      document.title = 'The Mathematics of God: Interactive Models';
    };
  }, []);

  return (
    <article className="page">
      <PageHero
        top={
          <nav className="crumbs" aria-label="Where you are">
            <Link to="/">Home</Link>
            <span aria-hidden="true">/</span>
            <span>About the models</span>
          </nav>
        }
        title="How to read these pages"
        lede={
          <>
            This app is the companion to the book The Mathematics of God by Prof. Gholamreza (Shahab) Anbarjafari. It
            lets you try the mathematics for yourself. It is built to be honest about what mathematics can and cannot
            say.
          </>
        }
      />
      <div className="container page-body">
        <section className="section first">
          <div className="section-head">
            <h2>The three labels</h2>
            <p>Each model is labelled by how strong a claim it makes.</p>
          </div>
          <div className="label-guide">
            {LABELS.map((label) => (
              <div className="label-card" key={label}>
                <LabelBadge label={label} />
                <p>{LABEL_MEANING[label]}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <h2>Three panels on every page</h2>
          </div>
          <div className="prose">
            <p>Under the title of every model you will find three panels. Open them.</p>
            <ul>
              <li>
                <strong>Assumptions.</strong> What the model takes for granted. Change the
                assumptions and the result changes.
              </li>
              <li>
                <strong>What this does not show.</strong> The limits. No model here proves God, the
                Bible or atheism, and none claims to.
              </li>
              <li>
                <strong>Sources.</strong> Where the data and the methods come from, so that you can
                check them.
              </li>
            </ul>
            <p>
              Some numbers are chosen only to show how a calculation works. They are marked
              "illustrative" right beside the number.
            </p>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <h2>Reproducible by design</h2>
          </div>
          <div className="prose">
            <ul>
              <li>
                <strong>Seeds.</strong> Simulations that use random numbers take a seed, shown on the
                page. The same parameters and the same seed give the same result, every time.
              </li>
              <li>
                <strong>Copy link.</strong> Each result has a "Copy link" button. The link holds
                every parameter, so anyone who opens it sees what you saw.
              </li>
              <li>
                <strong>Download CSV.</strong> Each result has a "Download CSV" button, so you can
                check the numbers in your own tools.
              </li>
              <li>
                <strong>Computed, not typed.</strong> Every number on screen is computed by the code,
                except values taken from cited sources. Those live in data files next to their
                citation.
              </li>
              <li>
                <strong>Open code.</strong> The models are short, documented Python functions with
                tests for every expected value in the book.
              </li>
            </ul>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <h2>Tone</h2>
          </div>
          <div className="prose">
            <p>
              Readers of this app include believers, sceptics, students, clergy and mathematicians.
              The pages are written for all of them. Where a claim fails a test, the page says so
              plainly. Where the mathematics cannot decide a question, the page says that too.
            </p>
            <p>Scripture is quoted from the King James Version.</p>
          </div>
        </section>

        <section className="section" aria-labelledby="about-book-title">
          <BookOffer titleId="about-book-title" />
        </section>

        <section className="section" aria-labelledby="author-title">
          <div className="author night">
            <figure className="author-photo">
              <img src="/static/img/shahab.jpg" alt="Prof. Shahab Anbarjafari at his desk" width={812} height={742} loading="lazy" />
            </figure>
            <div className="author-words">
              <p className="author-eyebrow">About the author</p>
              <h2 id="author-title">Prof. Shahab Anbarjafari</h2>
              <p>
                Prof. G. Anbarjafari (Shahab) is a professor of applied machine learning and an active
                scientist, with more than 250 published papers and six books. He is the founder of 3S
                Holding OÜ and a Visiting Professor at Estonian Business School, and he lives in
                Estonia with his family.
              </p>
              <p>
                He is also the author of <em>The Book of Shahab</em>, a spiritual and philosophical
                work that asks one radical question: what if every great faith tradition has been
                pointing at the same light from different windows? Drawing on the sacred texts of
                Zoroastrianism, Judaism, Christianity, Islam, Buddhism, Hinduism and Sikhism, and
                grounding each insight in modern science, it presents Shahabism, a universal spiritual
                path built on good thoughts, good words and good deeds, and on the Four Circles of
                Goodness: be good to yourself, your family, your community and your world.
              </p>
              <p className="author-line">The light is one. The windows are many.</p>
            </div>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <h2>How to cite</h2>
          </div>
          <div className="stack">
            <p className="prose">To cite this app, please use:</p>
            <p className="cite-box">
              Anbarjafari, G. (S.) ({YEAR}). The Mathematics of God: Interactive Models [software].
              3S Holding OÜ. https://github.com/001shahab/god-time
            </p>
            <p className="note">
              When you cite a result, include the link from "Copy link" so that others can reproduce
              it.
            </p>
            <div>
              <Link className="btn btn-primary" to="/#parts">
                Explore the six parts
              </Link>
            </div>
          </div>
        </section>
      </div>
    </article>
  );
}
