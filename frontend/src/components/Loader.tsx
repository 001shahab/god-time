import { formatPercent } from '../utils/format';

/** A quiet spinner with a short message. */
export function Loader({ label = 'Loading' }: { label?: string }) {
  return (
    <div className="loader" role="status">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

/** A progress bar for long simulations. Value runs from 0 to 1. */
export function ProgressBar({ value, label }: { value: number; label: string }) {
  const clamped = Math.min(1, Math.max(0, value));
  return (
    <div className="progress">
      <div className="progress-label">
        <span>{label}</span>
        <span className="num">{formatPercent(clamped, 2)}</span>
      </div>
      <div
        className="progress-track"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(clamped * 100)}
      >
        <div className="progress-fill" style={{ width: `${clamped * 100}%` }} />
      </div>
    </div>
  );
}

/** A plain error message. */
export function ErrorNote({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <p className="error" role="alert">
      {message}
    </p>
  );
}
