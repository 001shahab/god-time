import { lazy, Suspense, type ComponentType, type LazyExoticComponent } from 'react';
import { Link, Route, Routes } from 'react-router-dom';
import { Loader } from './components/Loader';
import { PageHero } from './components/PageHero';
import Home from './pages/Home';

// Each module is its own chunk, loaded on first visit.
const PAGES: Record<string, LazyExoticComponent<ComponentType>> = {
  'six-days': lazy(() => import('./modules/six-days')),
  'thousand-years': lazy(() => import('./modules/thousand-years')),
  lifespans: lazy(() => import('./modules/lifespans')),
  ark: lazy(() => import('./modules/ark')),
  'fine-tuning': lazy(() => import('./modules/fine-tuning')),
  numbers: lazy(() => import('./modules/numbers')),
  'bible-code': lazy(() => import('./modules/bible-code')),
  forgiveness: lazy(() => import('./modules/forgiveness')),
  parables: lazy(() => import('./modules/parables')),
  'mustard-seed': lazy(() => import('./modules/mustard-seed')),
  doomsday: lazy(() => import('./modules/doomsday')),
  prophecy: lazy(() => import('./modules/prophecy')),
};

const About = lazy(() => import('./pages/About'));

function NotFound() {
  return (
    <article className="page">
      <PageHero title="Nothing here." lede="The address may be mistyped, or the page may have moved.">
        <div className="hero-actions">
          <Link className="btn btn-gold" to="/">
            See all models
          </Link>
        </div>
      </PageHero>
    </article>
  );
}

export function AppRoutes() {
  return (
    <Suspense fallback={<Loader label="Loading the model" />}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/about" element={<About />} />
        {Object.entries(PAGES).map(([slug, Page]) => (
          <Route key={slug} path={`/models/${slug}`} element={<Page />} />
        ))}
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Suspense>
  );
}
