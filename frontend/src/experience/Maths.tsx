import katex from 'katex';
import 'katex/dist/katex.min.css';
import { useLayoutEffect, useRef } from 'react';

const FORMULA = /(\$\$[^$]+\$\$|\$[^$]+\$)/;
const SMALLEST = 0.55;

/** Make every formula that stands on its own line small enough to fit the line. */
function fit(box: HTMLElement) {
  for (const line of box.querySelectorAll<HTMLElement>('.katex-display')) {
    const formula = line.firstElementChild as HTMLElement | null;
    if (!formula) continue;
    formula.style.fontSize = '';
    const room = line.clientWidth;
    const need = line.scrollWidth;
    if (room > 0 && need > room + 1) {
      const size = parseFloat(getComputedStyle(formula).fontSize);
      formula.style.fontSize = `${size * Math.max(SMALLEST, (room / need) * 0.98)}px`;
    }
  }
}

/**
 * A paragraph with typeset formulas. Formulas are written in TeX between
 * dollar signs: one pair for a formula in the line, two pairs for a formula on
 * a line of its own. The text is our own, never a reader's.
 */
export default function Maths({ text }: { text: string }) {
  const box = useRef<HTMLParagraphElement>(null);

  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return undefined;
    let width = -1;
    const refit = () => {
      width = element.clientWidth;
      fit(element);
    };
    refit();
    // The letter shapes arrive a moment later and change the widths.
    void document.fonts?.ready.then(refit);
    const watcher = new ResizeObserver(() => {
      if (element.clientWidth !== width) refit();
    });
    watcher.observe(element);
    return () => watcher.disconnect();
  }, [text]);

  return (
    <p ref={box}>
      {text.split(FORMULA).map((part, index) => {
        if (!part.startsWith('$')) return part;
        const display = part.startsWith('$$');
        const tex = part.slice(display ? 2 : 1, display ? -2 : -1);
        const html = katex.renderToString(tex, { displayMode: display, throwOnError: false, output: 'htmlAndMathml' });
        return <span key={index} dangerouslySetInnerHTML={{ __html: html }} />;
      })}
    </p>
  );
}
