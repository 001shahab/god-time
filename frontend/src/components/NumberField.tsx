import { useEffect, useId, useState } from 'react';
import { useControlReport } from '../experience/Experience';

interface NumberFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  suffix?: string;
  hint?: string;
  /** Only whole numbers are accepted. */
  integer?: boolean;
}

/**
 * A labelled number box. The value is clamped to its range and sent on when the
 * user leaves the field or presses Enter, so half-typed numbers are never sent.
 */
export function NumberField({
  label,
  value,
  min,
  max,
  step,
  onChange,
  suffix,
  hint,
  integer,
}: NumberFieldProps) {
  const id = useId();
  const [text, setText] = useState(String(value));
  const touch = useControlReport(label, `${value}${suffix ? ` ${suffix}` : ''}`);

  useEffect(() => {
    setText(String(value));
  }, [value]);

  const commit = () => {
    let number = Number(text);
    if (text.trim() === '' || !Number.isFinite(number)) {
      setText(String(value));
      return;
    }
    if (integer) number = Math.round(number);
    number = Math.min(max, Math.max(min, number));
    setText(String(number));
    if (number !== value) {
      touch();
      onChange(number);
    }
  };

  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <div className="input-row">
        <input
          id={id}
          className="input"
          type="number"
          inputMode={integer ? 'numeric' : 'decimal'}
          min={min}
          max={max}
          step={step ?? (integer ? 1 : 'any')}
          value={text}
          aria-describedby={hint ? `${id}-hint` : undefined}
          onChange={(event) => setText(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') commit();
          }}
        />
        {suffix ? <span className="input-suffix">{suffix}</span> : null}
      </div>
      {hint ? (
        <p className="field-hint" id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}
