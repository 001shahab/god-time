import { useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';
import { Footer } from './components/Footer';
import { Header } from './components/Header';
import { AppRoutes } from './router';

/**
 * Start each page at the top, or at the part named in the address (for example /#part-3).
 * Parameter changes on the same page do not scroll.
 */
function ScrollToTop() {
  const { pathname, hash } = useLocation();
  useEffect(() => {
    const target = hash ? document.getElementById(hash.slice(1)) : null;
    if (target) target.scrollIntoView();
    else window.scrollTo({ top: 0, behavior: 'instant' });
  }, [pathname, hash]);
  return null;
}

/** New pages fade in. The first page of a visit appears at once. */
function PageFrame() {
  const { pathname } = useLocation();
  const firstPath = useRef(pathname);
  const hasMoved = useRef(false);
  if (pathname !== firstPath.current) hasMoved.current = true;
  return (
    <div key={pathname} className={hasMoved.current ? 'route route-enter' : 'route'}>
      <AppRoutes />
    </div>
  );
}

export default function App() {
  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <ScrollToTop />
      <Header />
      <main id="main">
        <PageFrame />
      </main>
      <Footer />
    </div>
  );
}
