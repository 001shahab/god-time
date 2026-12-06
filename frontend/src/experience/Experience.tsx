import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react';
import { ExperienceStore, type ExperienceState } from './store';

const StoreContext = createContext<ExperienceStore | null>(null);

/** The title of the section a control or a result sits in. */
export const SectionContext = createContext<string>('');

/** Gives one model page its guide, its tour and its memory of what changed. */
export function ExperienceProvider({ slug, children }: { slug: string; children: ReactNode }) {
  const [store, setStore] = useState<ExperienceStore | null>(null);
  useEffect(() => {
    const created = new ExperienceStore(slug);
    setStore(created);
    return () => created.dispose();
  }, [slug]);
  return <StoreContext.Provider value={store}>{children}</StoreContext.Provider>;
}

/** The store of the page, or null outside a model page. */
export function useExperience(): ExperienceStore | null {
  return useContext(StoreContext);
}

const noSubscription = () => () => undefined;

/** Read one part of the page state. The component redraws only when that part changes. */
export function useSlice<T>(select: (state: ExperienceState) => T, fallback: T): T {
  const store = useContext(StoreContext);
  return useSyncExternalStore(store ? store.subscribe : noSubscription, () =>
    store ? select(store.state) : fallback,
  );
}

/** True when the reader has asked the system for less motion. */
export function prefersStill(): boolean {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * Lets a control say what the reader has just set it to.
 * Call the returned function inside the change handler. The label and the
 * value shown on screen are passed on once the new value has been drawn.
 */
export function useControlReport(label: string, shown: string): () => void {
  const store = useContext(StoreContext);
  const touched = useRef(false);
  useEffect(() => {
    if (!touched.current) return;
    touched.current = false;
    store?.reportControl(label, shown);
  }, [store, label, shown]);
  return () => {
    touched.current = true;
  };
}
