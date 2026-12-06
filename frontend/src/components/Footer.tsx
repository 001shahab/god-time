import { Link } from 'react-router-dom';

const LOGO = '/static/img/logo.png';

/** The site footer: copyright, credit and a pointer to the About page. */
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
          Every result here depends on stated assumptions. Read them on each page, and see{' '}
          <Link to="/about">About the models</Link>.
        </p>
      </div>
    </footer>
  );
}
