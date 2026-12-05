export type Label = 'Model' | 'Structure' | 'Analogy';

export const LABEL_MEANING: Record<Label, string> = {
  Model: 'Makes quantitative claims that can be checked against data.',
  Structure:
    'A precise mathematical structure that matches the shape of a passage or doctrine. It proves nothing about it.',
  Analogy: 'An illuminating picture only.',
};

// Each label has its own shape as well as its own colour and word,
// so colour is never the only signal.
function Glyph({ label }: { label: Label }) {
  if (label === 'Model') {
    return (
      <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
        <circle cx="5" cy="5" r="5" fill="#fff" />
      </svg>
    );
  }
  if (label === 'Structure') {
    return (
      <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
        <rect width="10" height="10" rx="1.5" fill="#fff" />
      </svg>
    );
  }
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
      <path d="M5 0.5 10 9.5H0z" fill="#fff" />
    </svg>
  );
}

/** The transparency label shown at the top of every module. */
export function LabelBadge({ label }: { label: Label }) {
  return (
    <span className={`badge badge-${label.toLowerCase()}`} title={LABEL_MEANING[label]}>
      <Glyph label={label} />
      <span>
        <span className="sr-only">Label: </span>
        {label}
      </span>
    </span>
  );
}
