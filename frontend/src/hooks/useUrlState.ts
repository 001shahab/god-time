import { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

type Primitive = number | string | boolean;

function parse<T extends Record<string, Primitive>>(search: URLSearchParams, defaults: T): T {
  const values: Record<string, Primitive> = { ...defaults };
  for (const key of Object.keys(defaults)) {
    const raw = search.get(key);
    if (raw === null) continue;
    const fallback = defaults[key];
    if (typeof fallback === 'number') {
      const number = Number(raw);
      if (raw.trim() !== '' && Number.isFinite(number)) values[key] = number;
    } else if (typeof fallback === 'boolean') {
      values[key] = raw === '1' || raw === 'true';
    } else {
      values[key] = raw;
    }
  }
  return values as T;
}

/**
 * Keep a module's parameters in the URL so that any view can be shared as a link.
 *
 * Values update at once in memory. The address bar follows a moment later, which
 * keeps slider drags smooth and stays inside browser limits on history updates.
 * Pass a constant object of defaults (defined outside the component).
 */
export function useUrlState<T extends Record<string, Primitive>>(
  defaults: T,
): [T, (patch: Partial<T>) => void, () => void] {
  const [search, setSearch] = useSearchParams();
  const [values, setValues] = useState<T>(() => parse(search, defaults));
  const pending = useRef<number | null>(null);

  useEffect(() => {
    if (pending.current !== null) window.clearTimeout(pending.current);
    pending.current = window.setTimeout(() => {
      setSearch(
        (previous) => {
          const next = new URLSearchParams(previous);
          for (const key of Object.keys(defaults)) {
            const value = values[key];
            if (value === defaults[key]) next.delete(key);
            else next.set(key, typeof value === 'boolean' ? (value ? '1' : '0') : String(value));
          }
          return next;
        },
        { replace: true },
      );
    }, 350);
    return () => {
      if (pending.current !== null) window.clearTimeout(pending.current);
    };
  }, [values, defaults, setSearch]);

  const set = useCallback((patch: Partial<T>) => {
    setValues((previous) => ({ ...previous, ...patch }));
  }, []);

  const reset = useCallback(() => setValues(defaults), [defaults]);

  return [values, set, reset];
}

/** Round to a sensible number of digits so that links stay short. */
export function tidy(value: number, digits = 6): number {
  return Number(value.toPrecision(digits));
}
