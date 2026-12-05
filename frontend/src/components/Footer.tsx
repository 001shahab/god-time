import { Link } from 'react-router-dom';

const LOGO = '/static/img/logo.png';
const PAPER_URL = 'https://philarchive.org/rec/ANBSDA';

/** The site footer: copyright, credit and the link to the paper. */
export function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div className="footer-brand">
          <img src={LOGO} alt="3S Holding logo" width="40" height="40" loading="lazy" />
          <p>
            <strong>© 3S Holding OÜ. Designed and developed by Prof. Shahab Anbarjafari.</strong>
          </p>
        </div>
        <p>
          The paper behind Chapter 1:{' '}
          <a href={PAPER_URL} target="_blank" rel="noreferrer">
            Six Days and Thirteen Billion Years: A Lorentz-Invariant Reconciliation of Biblical and
            Cosmological Time
          </a>
          .
        </p>
        <p>
          Every result here depends on stated assumptions. Read them on each page, and see{' '}
          <Link to="/about">About the models</Link>.
        </p>
      </div>
    </footer>
  );
}
