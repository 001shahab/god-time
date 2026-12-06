/** A small arrow. It points right, or left when "back" is set. */
export function Arrow({ back }: { back?: boolean }) {
  return (
    <svg
      className="icon"
      width="18"
      height="18"
      viewBox="0 0 18 18"
      aria-hidden="true"
      style={back ? { transform: 'scaleX(-1)' } : undefined}
    >
      <path
        d="M3.5 9h11M10 4.5 14.5 9 10 13.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Pause and play marks for the slideshow button. */
export function PauseIcon() {
  return (
    <svg className="icon" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path d="M6.5 4.5v9M11.5 4.5v9" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

export function PlayIcon() {
  return (
    <svg className="icon" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path d="M6.5 4.2v9.6l7.4-4.8z" fill="currentColor" />
    </svg>
  );
}

export function HandIcon() {
  return (
    <svg className="icon" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <path
        d="M6.5 8.5V3.6a1.2 1.2 0 0 1 2.4 0v4m0-.4V2.9a1.2 1.2 0 0 1 2.4 0v4.7m0-3a1.2 1.2 0 0 1 2.4 0v6.2c0 3-1.9 5-4.8 5-2.2 0-3.4-.9-4.5-2.7L2.6 10a1.2 1.2 0 0 1 2-1.3l1.9 2.4"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
