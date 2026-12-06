import { useId, type CSSProperties } from 'react';
import { useControlReport } from '../experience/Experience';
import { formatNumber } from '../utils/format';

interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  /** Step in value units, or in decades when scale is "log". */
  step?: number;
  onChange: (value: number) => void;
  /** Text shown for the current value. Defaults to formatNumber(value). */
  display?: string;
  hint?: string;
  /** "log" makes the slider move through powers of ten evenly. */
  scale?: 'linear' | 'log';
  disabled?: boolean;
}

/** A labelled slider with a large touch target and a live value readout. */
export function SliderField({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
  hint,
  scale = 'linear',
  disabled,
}: SliderFieldProps) {
  const id = useId();
  const isLog = scale === 'log';
  const lo = isLog ? Math.log10(min) : min;
  const hi = isLog ? Math.log10(max) : max;
  const position = isLog ? Math.log10(Math.min(Math.max(value, min), max)) : value;
  const fill = hi > lo ? ((position - lo) / (hi - lo)) * 100 : 0;
  const shown = display ?? formatNumber(value);
  const style = { '--fill': `${Math.min(100, Math.max(0, fill))}%` } as CSSProperties;
  const touch = useControlReport(label, shown);

  return (
    <div className="field">
      <div className="field-top">
        <label className="field-label" htmlFor={id}>
          {label}
        </label>
        <output className="field-value" htmlFor={id}>
          {shown}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={lo}
        max={hi}
        step={step ?? (isLog ? 0.01 : 'any')}
        value={position}
        disabled={disabled}
        style={style}
        aria-valuetext={shown}
        aria-describedby={hint ? `${id}-hint` : undefined}
        onChange={(event) => {
          const raw = Number(event.target.value);
          touch();
          onChange(isLog ? Number((10 ** raw).toPrecision(6)) : raw);
        }}
      />
      {hint ? (
        <p className="field-hint" id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}
