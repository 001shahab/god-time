import type { CSSProperties, ReactNode } from 'react';
import { useReveal } from '../hooks/useReveal';

interface RevealProps {
  children: ReactNode;
  className?: string;
  /** Position in a group, so that neighbours arrive one after another. */
  order?: number;
}

/** A block that rises into place the first time it is scrolled into view. */
export function Reveal({ children, className, order = 0 }: RevealProps) {
  const ref = useReveal<HTMLDivElement>();
  const style = { '--order': order } as CSSProperties;
  return (
    <div ref={ref} className={`reveal${className ? ` ${className}` : ''}`} style={style}>
      {children}
    </div>
  );
}
