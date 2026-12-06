import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { MODULES, PARTS } from '../modules/registry';

const LOGO = '/static/img/logo.png';

/** The site header: the name of the app and one menu for the six parts. */
export function Header() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const buttonRef = useRef<HTMLButtonElement>(null);

  // Close the menu after navigation.
  useEffect(() => {
    setOpen(false);
  }, [location.pathname, location.hash]);

  // While the menu is open: Escape closes it and the page behind does not scroll.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        buttonRef.current?.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    document.documentElement.classList.add('menu-open');
    return () => {
      document.removeEventListener('keydown', onKey);
      document.documentElement.classList.remove('menu-open');
    };
  }, [open]);

  return (
    <header className="header night">
      <div className="container header-inner">
        <Link className="brand" to="/" aria-label="The Mathematics of God, home">
          <img src={LOGO} alt="3S Holding logo" width="34" height="34" />
          <span className="brand-text">The Mathematics of God</span>
        </Link>
        <nav className="nav" aria-label="Main">
          <NavLink className="nav-link desktop-only" to="/about">
            About
          </NavLink>
          <button
            ref={buttonRef}
            type="button"
            className="menu-button"
            aria-expanded={open}
            aria-controls="site-menu"
            onClick={() => setOpen((value) => !value)}
          >
            <span className="menu-icon" aria-hidden="true" />
            <span>{open ? 'Close' : 'Six parts'}</span>
          </button>
        </nav>
      </div>
      <div className="menu-panel" id="site-menu" hidden={!open}>
        <div className="container menu-inner">
          {PARTS.map((part) => {
            const modules = MODULES.filter((module) => module.part === part.number);
            return (
              <div className="menu-group" key={part.number}>
                <h2>
                  <span className="menu-roman">{part.roman}</span>
                  {part.title}
                </h2>
                {modules.length > 0 ? (
                  <ul>
                    {modules.map((module) => (
                      <li key={module.slug}>
                        <NavLink to={`/models/${module.slug}`}>
                          <strong>{module.question}</strong>
                          <span>{module.title}</span>
                        </NavLink>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="menu-empty">{part.blurb} It has no interactive model.</p>
                )}
              </div>
            );
          })}
        </div>
        <div className="container menu-foot">
          <NavLink to="/" end>
            Home
          </NavLink>
          <NavLink to="/about">About the models</NavLink>
        </div>
      </div>
    </header>
  );
}
