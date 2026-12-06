import { useEffect, useRef, useState } from 'react';
import { prefersStill } from './Experience';

const NUMBER = /-?\d[\d,]*(?:\.\d+)?/;
const DURATION = 420;

interface Parsed {
  before: string;
  after: string;
  value: number;
  decimals: number;
  grouped: boolean;
}

function parse(text: string): Parsed | null {
  const match = NUMBER.exec(text);
  if (!match) return null;
  const raw = match[0];
  const value = Number(raw.replace(/,/g, ''));
  if (!Number.isFinite(value)) return null;
  const point = raw.indexOf('.');
  return {
    before: text.slice(0, match.index),
    after: text.slice(match.index + raw.length),
    value,
    decimals: point < 0 ? 0 : raw.length - point - 1,
    grouped: raw.includes(','),
  };
}

function write(parsed: Parsed, value: number): string {
  const fixed = value.toFixed(parsed.decimals);
  if (!parsed.grouped) return `${parsed.before}${fixed}${parsed.after}`;
  const [whole, fraction] = fixed.split('.');
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return `${parsed.before}${grouped}${fraction ? `.${fraction}` : ''}${parsed.after}`;
}

/**
 * Lets a number on screen run to its new value instead of jumping.
 *
 * It only moves between two texts of the same form, such as "12.4 years" and
 * "15.0 years". The text it settles on is always the text it was given: the
 * steps on the way are motion, not results.
 */
export function useTween(text: string): string {
  const [shown, setShown] = useState(text);
  const last = useRef(text);
  const frame = useRef(0);

  useEffect(() => {
    const from = parse(last.current);
    const to = parse(text);
    last.current = text;
    window.cancelAnimationFrame(frame.current);
    const sameForm =
      from !== null &&
      to !== null &&
      from.before === to.before &&
      from.after === to.after &&
      from.value !== to.value;
    if (!sameForm || prefersStill()) {
      setShown(text);
      return undefined;
    }
    const began = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - began) / DURATION);
      const eased = 1 - (1 - t) ** 3;
      if (t >= 1) {
        setShown(text);
        return;
      }
      setShown(write(to, from.value + (to.value - from.value) * eased));
      frame.current = window.requestAnimationFrame(step);
    };
    frame.current = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(frame.current);
  }, [text]);

  return shown;
}
