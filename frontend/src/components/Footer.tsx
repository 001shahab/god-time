import { Link } from 'react-router-dom';

const LOGO = '/static/img/logo.png';

/** The site footer: copyright, credit and a pointer to the About page. */
export function Footer() {
  return (
    <footer className="footer night">
      <div className="container footer-inner">
        <div className="footer-brand">
          <img src={LOGO} alt="3S Holding logo" width="40" height="40" loading="lazy" />
          <p>
            <strong>© 3S Holding OÜ.</strong> Designed and developed by Prof. Shahab Anbarjafari.
          </p>
        </div>
        <p className="footer-note">
          Every result here depends on stated assumptions. Read them on each page, and see{' '}
          <Link to="/about">About the models</Link>.
        </p>
      </div>
    </footer>
  );
}
