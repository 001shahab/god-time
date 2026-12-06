// Reads what is on the page, in plain text, so the guide can explain it.
// Everything comes from what the reader can see: nothing is typed in here.

export interface Focus {
  kind: 'section' | 'chart' | 'number' | 'page';
  title: string;
  /** The visible words of the thing being asked about. */
  text: string;
  /** The title of the section it sits in, to list that section's numbers first. */
  section?: string;
}

const SKIP = 'button, svg, input, select, textarea, script, style, .explain, .stat-pin, [aria-hidden="true"]';

function tidy(text: string): string {
  return text.replace(/[ \t\u00a0]+/g, ' ').replace(/\s*\n\s*/g, '\n').trim();
}

/** The visible words of an element, without buttons, pictures and form fields. */
export function visibleText(element: Element | null, limit = 2400): string {
  if (!element) return '';
  const copy = element.cloneNode(true) as Element;
  copy.querySelectorAll(SKIP).forEach((node) => node.remove());
  // Put a break after blocks, so that sentences from two boxes do not run together.
  copy.querySelectorAll('p, li, h2, h3, h4, tr, figcaption, blockquote, .stat, .callout').forEach((node) => {
    node.append('\n');
  });
  copy.querySelectorAll('td, th, .stat-label, .stat-value').forEach((node) => node.append(' '));
  return tidy(copy.textContent ?? '').slice(0, limit);
}

function statLine(stat: Element): string {
  const label = tidy(stat.querySelector('.stat-label')?.textContent ?? '');
  const value = tidy(stat.querySelector('.stat-value')?.getAttribute('data-value') ?? '');
  const sub = tidy(stat.querySelector('.stat-sub')?.textContent ?? '');
  if (!label || !value) return '';
  return `${label}: ${value}${sub ? ` (${sub})` : ''}`;
}

function controlLines(root: ParentNode): string[] {
  const lines: string[] = [];
  root.querySelectorAll('.field').forEach((field) => {
    const label = tidy(field.querySelector('.field-label')?.textContent ?? '');
    const output = field.querySelector('output')?.textContent;
    const select = field.querySelector('select');
    const input = field.querySelector('input');
    const suffix = field.querySelector('.input-suffix')?.textContent ?? '';
    const value = output ?? select?.selectedOptions[0]?.textContent ?? (input ? `${input.value} ${suffix}` : '');
    if (label && value && tidy(value)) lines.push(`${label}: ${tidy(value)}`);
  });
  root.querySelectorAll('.segmented').forEach((group) => {
    const label = tidy(group.querySelector('legend')?.textContent ?? '');
    const chosen = group.querySelector('input:checked')?.parentElement?.textContent;
    if (label && chosen) lines.push(`${label}: ${tidy(chosen)}`);
  });
  root.querySelectorAll('.switch').forEach((item) => {
    const label = tidy(item.querySelector('span')?.textContent ?? '');
    const input = item.querySelector('input');
    if (label && input) lines.push(`${label}: ${input.checked ? 'on' : 'off'}`);
  });
  return lines;
}

function unique(lines: string[], limit: number): string {
  const seen = new Set<string>();
  let total = 0;
  const kept: string[] = [];
  for (const line of lines) {
    if (!line || seen.has(line)) continue;
    if (total + line.length + 1 > limit) break;
    seen.add(line);
    kept.push(line);
    total += line.length + 1;
  }
  return kept.join('\n');
}

/** The numbers, the settings and the stated limits of the page, as text. */
export function pageContext(focus: Focus): { numbers: string; settings: string; limits: string } {
  const page = document.querySelector('.page');
  if (!page) return { numbers: '', settings: '', limits: '' };
  const sections = [...page.querySelectorAll<HTMLElement>('section.section')];
  const wanted = focus.section ?? (focus.kind === 'section' ? focus.title : undefined);
  const home = sections.find((section) => section.dataset.section === wanted);
  const ordered = home ? [home, ...sections.filter((section) => section !== home)] : sections;

  const numbers: string[] = [];
  const settings: string[] = [];
  for (const section of ordered) {
    const name = section.dataset.section ?? '';
    const stats = [...section.querySelectorAll('.stat')].map(statLine).filter(Boolean);
    if (stats.length > 0) numbers.push(`[${name}]`, ...stats);
    const controls = controlLines(section);
    if (controls.length > 0) settings.push(`[${name}]`, ...controls);
  }
  const limits = [...page.querySelectorAll('.honesty-body')]
    .map((body) => `${body.getAttribute('aria-label') ?? ''}:\n${visibleText(body, 1200)}`)
    .join('\n');
  return {
    numbers: unique(numbers, 2400),
    settings: unique(settings, 800),
    limits: limits.slice(0, 2600),
  };
}
