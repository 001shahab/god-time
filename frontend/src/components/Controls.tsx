import { useContext, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { SectionContext, useControlReport, useExperience, useSlice } from '../experience/Experience';
import { ExplainButton } from '../experience/ExplainButton';
import { useTween } from '../experience/useTween';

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
  const touch = useControlReport(label, options.find((option) => option.value === value)?.label ?? '');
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
              onChange={() => {
                touch();
                onChange(option.value);
              }}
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
  const touch = useControlReport(label, checked ? 'on' : 'off');
  return (
    <label className="switch">
      <span>{label}</span>
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(event) => {
          touch();
          onChange(event.target.checked);
        }}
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
  const touch = useControlReport(label, options.find((option) => option.value === value)?.label ?? '');
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <select
        id={id}
        className="input"
        value={value}
        onChange={(event) => {
          touch();
          onChange(event.target.value as T);
        }}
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

/**
 * One headline number with its label.
 *
 * On a model page it also runs to its new value when it changes, tells the page
 * what changed, shows the pinned value beside the new one, and can be explained.
 */
export function Stat({ label, value, sub, big }: StatProps) {
  const store = useExperience();
  const section = useContext(SectionContext);
  const pinned = useSlice((state) => state.pinned, null);
  const box = useRef<HTMLDivElement>(null);
  const labelBox = useRef<HTMLSpanElement>(null);
  const valueBox = useRef<HTMLSpanElement>(null);
  const simple = typeof value === 'string' || typeof value === 'number';
  const target = simple ? String(value) : '';
  const running = useTween(target);
  const [name, setName] = useState('');
  const [text, setText] = useState(target);

  // Read the label and the value as plain text, as the reader sees them.
  useEffect(() => {
    const nextName = (labelBox.current?.textContent ?? '').trim();
    const nextText = simple ? target : (valueBox.current?.textContent ?? '').trim();
    if (nextName !== name) setName(nextName);
    if (nextText !== text) setText(nextText);
    if (nextName) store?.reportStat(`${section}|${nextName}`, nextName, nextText, Boolean(big));
  }, [label, value, simple, target, name, text, store, section, big]);

  const was = name ? pinned?.get(`${section}|${name}`) : undefined;

  return (
    <div className="stat" ref={box}>
      <span className="stat-label">
        <span ref={labelBox}>{label}</span>
        {name ? <ExplainButton kind="number" title={name} target={box} dot /> : null}
      </span>
      {/* A changed word is a new element, so it gets a brief highlight. A changed number runs to its new value. */}
      <span
        key={simple && !/\d/.test(target) ? target : undefined}
        className={`stat-value${big ? ' big' : ''}`}
        data-value={text}
        ref={valueBox}
      >
        {simple ? running : value}
      </span>
      {was !== undefined && was !== text ? (
        <span className="stat-pin">
          <span className="sr-only">Pinned value: </span>
          {was}
        </span>
      ) : null}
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
