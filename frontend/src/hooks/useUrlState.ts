import { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

type Primitive = number | string | boolean;

const MOVE_EVENT = 'model:move';
const STEP_MS = 130;

interface MoveDetail {
  patch: Record<string, Primitive>;
  /** How long numbers take to reach their new value, in milliseconds. 0 jumps. */
  glide: number;
}

/** Move the controls of the model on the page, as the guided tour does. */
export function moveControls(patch: Record<string, Primitive>, glide = 0): void {
  window.dispatchEvent(new CustomEvent<MoveDetail>(MOVE_EVENT, { detail: { patch, glide } }));
}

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

  // The guided tour moves the controls from outside, with an event on the window.
  // Numbers glide to their new value so the reader can watch the page respond.
  const latest = useRef(values);
  latest.current = values;
  useEffect(() => {
    let frame = 0;
    const onMove = (event: Event) => {
      const { patch, glide } = (event as CustomEvent<MoveDetail>).detail;
      const known = Object.keys(patch).filter((key) => key in defaults);
      if (known.length === 0) return;
      window.cancelAnimationFrame(frame);
      const start = { ...latest.current } as Record<string, Primitive>;
      const moving = known.filter(
        (key) => glide > 0 && typeof patch[key] === 'number' && typeof start[key] === 'number',
      );
      const fixed: Record<string, Primitive> = {};
      for (const key of known) if (!moving.includes(key)) fixed[key] = patch[key];
      if (moving.length === 0) {
        setValues((previous) => ({ ...previous, ...fixed }));
        return;
      }
      const began = performance.now();
      let drawn = 0;
      const step = (now: number) => {
        const t = Math.min(1, (now - began) / glide);
        // Move in small steps a little apart, so that the model can answer each one.
        if (t < 1 && now - drawn < STEP_MS) {
          frame = window.requestAnimationFrame(step);
          return;
        }
        drawn = now;
        const eased = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
        const next: Record<string, Primitive> = { ...fixed };
        for (const key of moving) {
          const from = start[key] as number;
          const to = patch[key] as number;
          const whole = Number.isInteger(from) && Number.isInteger(to);
          const value = from + (to - from) * eased;
          next[key] = t === 1 ? to : whole ? Math.round(value) : tidy(value, 4);
        }
        setValues((previous) => ({ ...previous, ...next }));
        if (t < 1) frame = window.requestAnimationFrame(step);
      };
      frame = window.requestAnimationFrame(step);
    };
    window.addEventListener(MOVE_EVENT, onMove);
    return () => {
      window.removeEventListener(MOVE_EVENT, onMove);
      window.cancelAnimationFrame(frame);
    };
  }, [defaults]);

  const reset = useCallback(() => setValues(defaults), [defaults]);

  return [values, set, reset];
}

/** Round to a sensible number of digits so that links stay short. */
export function tidy(value: number, digits = 6): number {
  return Number(value.toPrecision(digits));
}
