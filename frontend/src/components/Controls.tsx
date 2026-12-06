import { useId, type ReactNode } from 'react';

interface SegmentedProps<T extends string> {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  /** Hide the legend visually (it stays available to screen readers). */
  hideLabel?: boolean;
  /** Use the lighter track for placement on a white card. */
  onWhite?: boolean;
}

/** A small set of exclusive choices, built from radio buttons. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
  hideLabel,
  onWhite,
}: SegmentedProps<T>) {
  const name = useId();
  return (
    <fieldset className="segmented">
      <legend className={hideLabel ? 'sr-only' : undefined}>{label}</legend>
      <div className={`segmented-options${onWhite ? ' on-white' : ''}`}>
        {options.map((option) => (
          <label className="segmented-option" key={option.value}>
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            <span>{option.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface SwitchProps {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

/** An on or off switch, built from a checkbox. */
export function Switch({ label, checked, onChange }: SwitchProps) {
  return (
    <label className="switch">
      <span>{label}</span>
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="switch-track" aria-hidden="true" />
    </label>
  );
}

interface SelectFieldProps<T extends string> {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
}

/** A labelled drop-down list. */
export function SelectField<T extends string>({ label, value, options, onChange }: SelectFieldProps<T>) {
  const id = useId();
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <select
        id={id}
        className="input"
        value={value}
        onChange={(event) => onChange(event.target.value as T)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </div>
  );
}

interface StatProps {
  label: ReactNode;
  value: ReactNode;
  sub?: ReactNode;
  big?: boolean;
}

/** One headline number with its label. */
export function Stat({ label, value, sub, big }: StatProps) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      {/* A changed number is a new element, so it gets a brief highlight. */}
      <span key={typeof value === 'string' || typeof value === 'number' ? value : undefined} className={`stat-value${big ? ' big' : ''}`}>
        {value}
      </span>
      {sub ? <span className="stat-sub">{sub}</span> : null}
    </div>
  );
}

/** Marks a number as illustrative, right next to it. */
export function Illustrative() {
  return <span className="tag">illustrative</span>;
}

/** A scripture quotation, King James Version, with its reference. */
export function Scripture({ text, reference }: { text: string; reference: string }) {
  return (
    <blockquote className="quote">
      {text}
      <cite>{reference}, King James Version</cite>
    </blockquote>
  );
}
