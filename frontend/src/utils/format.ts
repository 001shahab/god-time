// Number formatting for the whole app. Every number shown in the UI goes
// through formatNumber or one of the small helpers built on it.

const SUPERSCRIPTS: Record<string, string> = {
  '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
  '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻',
};

const MINUS = '−';

/** Write an integer as superscript digits, for powers of ten. */
export function superscript(n: number): string {
  return String(Math.trunc(n))
    .split('')
    .map((ch) => SUPERSCRIPTS[ch] ?? ch)
    .join('');
}

function withMinus(text: string): string {
  return text.replace(/^-/, MINUS);
}

function scientific(value: number, digits: number): string {
  let exponent = Math.floor(Math.log10(Math.abs(value)));
  let mantissa = value / 10 ** exponent;
  // Rounding can push the mantissa to 10.0. Fix the exponent when it does.
  if (Math.abs(Number(mantissa.toFixed(digits - 1))) >= 10) {
    mantissa /= 10;
    exponent += 1;
  }
  const head = withMinus(mantissa.toFixed(Math.max(0, digits - 1)));
  return `${head} × 10${superscript(exponent)}`;
}

function plain(value: number, digits: number): string {
  const abs = Math.abs(value);
  // Keep whole numbers whole when they fit in the requested digits.
  const options: Intl.NumberFormatOptions =
    abs >= 10 ** digits
      ? { maximumFractionDigits: 0, maximumSignificantDigits: digits }
      : { maximumSignificantDigits: digits };
  return withMinus(new Intl.NumberFormat('en-GB', options).format(value));
}

export interface FormatOptions {
  /** Significant digits (default 3). */
  digits?: number;
  /** auto: scientific for very large or very small values. */
  style?: 'auto' | 'sci' | 'plain';
  /** Text added after the number, for example "m". */
  unit?: string;
}

/**
 * Format any number sensibly.
 * Large and small values use the form 8.40 × 10¹¹ or 7.1 × 10⁻²⁵.
 * Everyday values use digit grouping: 26,600.
 */
export function formatNumber(
  value: number | null | undefined,
  options: FormatOptions = {},
): string {
  const { digits = 3, style = 'auto', unit } = options;
  let text: string;
  if (value === null || value === undefined || Number.isNaN(value)) {
    text = 'n/a';
  } else if (!Number.isFinite(value)) {
    text = value > 0 ? '∞' : `${MINUS}∞`;
  } else if (value === 0) {
    text = '0';
  } else {
    const abs = Math.abs(value);
    const useSci = style === 'sci' || (style === 'auto' && (abs >= 1e9 || abs < 1e-4));
    text = useSci ? scientific(value, digits) : plain(value, digits);
  }
  return unit ? `${text} ${unit}` : text;
}

/**
 * Large counts in words: 900 million, 7.9 billion. Smaller values use digit
 * grouping, and values beyond the trillions use powers of ten.
 */
export function formatLarge(value: number, digits = 2): string {
  const abs = Math.abs(value);
  if (!Number.isFinite(value) || abs >= 1e15) return formatNumber(value, { digits });
  const scales: [number, string][] = [
    [1e12, 'trillion'],
    [1e9, 'billion'],
    [1e6, 'million'],
  ];
  for (const [size, name] of scales) {
    if (abs >= size) {
      const scaled = Number((value / size).toPrecision(digits));
      // Rounding can carry 999.6 million up to 1,000 million.
      if (Math.abs(scaled) >= 1000) continue;
      return `${plain(scaled, digits)} ${name}`;
    }
  }
  if (abs >= 999_500) return `1 million`;
  return formatInt(Math.round(value));
}

/** Whole numbers with digit grouping and no rounding: 100,000. */
export function formatInt(value: number): string {
  return withMinus(new Intl.NumberFormat('en-GB', { maximumFractionDigits: 0 }).format(value));
}

/** A fixed number of decimals: 2.499. */
export function formatFixed(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return formatNumber(value);
  }
  return withMinus(
    new Intl.NumberFormat('en-GB', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    }).format(value),
  );
}

/** A span of years in words: 13.8 billion years, 538.8 million years, 380,000 years. */
export function formatYears(years: number, digits = 4): string {
  const abs = Math.abs(years);
  if (abs >= 1e12) return `${formatNumber(years, { digits: 3 })} years`;
  if (abs >= 1e9) return `${formatNumber(years / 1e9, { digits, style: 'plain' })} billion years`;
  if (abs >= 1e6) return `${formatNumber(years / 1e6, { digits, style: 'plain' })} million years`;
  if (abs >= 1) return `${formatNumber(years, { digits, style: 'plain' })} years`;
  return `${formatNumber(years, { digits: 3 })} years`;
}

/** A share as a percentage: 50.8%. */
export function formatPercent(fraction: number, digits = 3): string {
  if (fraction !== 0 && Math.abs(fraction) < 1e-4) {
    return `${formatNumber(fraction * 100, { digits: 2 })}%`;
  }
  return `${formatNumber(fraction * 100, { digits, style: 'plain' })}%`;
}

/**
 * A probability. Values very close to 1 keep enough digits to show the gap,
 * for example 0.99998. Pass the complement (1 minus p) when the server
 * computed it stably.
 */
export function formatProbability(p: number, complement?: number): string {
  if (!Number.isFinite(p)) return formatNumber(p);
  if (p === 0) return '0';
  const gap = complement ?? 1 - p;
  if (p < 1e-4) return formatNumber(p, { digits: 2 });
  if (gap <= 0) return '1';
  if (gap < 1e-3) {
    if (gap < 1e-12) return `1 ${MINUS} ${formatNumber(gap, { digits: 2 })}`;
    const places = Math.ceil(-Math.log10(gap));
    // Truncate, do not round, so that 0.999998 never shows as 1.
    const scale = 10 ** places;
    return (Math.floor(p * scale) / scale).toFixed(places);
  }
  return formatNumber(p, { digits: 3, style: 'plain' });
}

/** Hours and minutes in words: 3 h 36 min. */
export function formatHoursMinutes(hours: number, minutes: number): string {
  const whole = Math.floor(minutes);
  if (hours === 0 && minutes > 0 && minutes < 1) {
    return `${formatNumber(minutes * 60, { digits: 2, style: 'plain' })} s`;
  }
  return `${hours} h ${whole} min`;
}

/**
 * A number given by its base-10 logarithm, so that values such as 10⁵⁰⁰ or
 * 10⁻³⁰⁰ never have to exist as ordinary numbers. Pass null for zero.
 */
export function formatPowerOfTen(log10: number | null, digits = 2): string {
  if (log10 === null) return '0';
  if (log10 > -4 && log10 < 6) return formatNumber(10 ** log10, { digits });
  let exponent = Math.floor(log10 + 1e-9);
  let head = (10 ** (log10 - exponent)).toFixed(Math.max(0, digits - 1));
  if (Number(head) >= 10) {
    exponent += 1;
    head = (1).toFixed(Math.max(0, digits - 1));
  }
  return Number(head) === 1 ? `10${superscript(exponent)}` : `${head} × 10${superscript(exponent)}`;
}
