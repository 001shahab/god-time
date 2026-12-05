import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { MODULES, PARTS } from '../modules/registry';

const LOGO = '/static/img/logo.png';

/** The site header: logo, title and one menu that lists every model. */
export function Header() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const headerRef = useRef<HTMLElement>(null);

  // Close the menu after navigation.
  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  // Close on Escape and on a click outside the header.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    const onClick = (event: MouseEvent) => {
      if (headerRef.current && !headerRef.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('mousedown', onClick);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('mousedown', onClick);
    };
  }, [open]);

  return (
    <header className="header" ref={headerRef}>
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
            type="button"
            className="menu-button"
            aria-expanded={open}
            aria-controls="site-menu"
            onClick={() => setOpen((value) => !value)}
          >
            <span className="menu-icon" aria-hidden="true" />
            <span>Models</span>
          </button>
        </nav>
      </div>
      {open ? (
        <div className="menu-panel" id="site-menu">
          <div className="container menu-inner">
            {PARTS.map((part) => {
              const modules = MODULES.filter((module) => module.part === part.number);
              if (modules.length === 0) return null;
              return (
                <div className="menu-group" key={part.number}>
                  <h2>
                    Part {part.roman}. {part.title}
                  </h2>
                  <ul>
                    {modules.map((module) => (
                      <li key={module.slug}>
                        <NavLink to={`/models/${module.slug}`}>
                          <span className="menu-chapter">{module.chapter}</span>
                          <span>{module.title}</span>
                        </NavLink>
                      </li>
                    ))}
                  </ul>
                </div>
              );
            })}
            <div className="menu-group">
              <h2>The app</h2>
              <ul>
                <li>
                  <NavLink to="/" end>
                    Home
                  </NavLink>
                </li>
                <li>
                  <NavLink to="/about">About the models</NavLink>
                </li>
              </ul>
            </div>
          </div>
        </div>
      ) : null}
    </header>
  );
}
