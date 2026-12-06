import { useRef, type ReactNode } from 'react';
import { ExplainButton } from '../experience/ExplainButton';

interface ChartCardProps {
  title: string;
  description?: string;
  /** A plain text summary of what the chart shows. Required for accessibility. */
  summary: ReactNode;
  /** Buttons shown at the top right, for example Download CSV. */
  actions?: ReactNode;
  /** Height of the chart area in pixels. Omit for content that sizes itself. */
  height?: number;
  children: ReactNode;
}

/** A card that holds one chart, its title, its actions and its text summary. */
export function ChartCard({ title, description, summary, actions, height, children }: ChartCardProps) {
  const card = useRef<HTMLElement>(null);
  return (
    <figure className="chart-card" ref={card}>
      <div className="chart-head">
        <div>
          <h3>{title}</h3>
          {description ? <p>{description}</p> : null}
        </div>
        <div className="actions">
          {actions}
          <ExplainButton kind="chart" title={title} target={card} />
        </div>
      </div>
      <div className="chart-box" style={height ? { height } : undefined}>
        {children}
      </div>
      <figcaption className="chart-summary">{summary}</figcaption>
    </figure>
  );
}

// One look for every chart tooltip.
export const TOOLTIP = {
  contentStyle: {
    borderRadius: 10,
    border: '1px solid #e4e7ec',
    boxShadow: '0 8px 24px rgba(17, 24, 39, 0.08)',
    fontSize: 12,
    padding: '8px 12px',
  },
  labelStyle: { fontWeight: 700, color: '#111827', marginBottom: 2 },
  itemStyle: { color: '#374151', padding: 0 },
} as const;

// Shared chart colours and axis styling, so every chart looks like one family.
export const CHART = {
  navy: '#1f3864',
  navyLight: '#6d8bc2',
  teal: '#0f766e',
  amber: '#b45309',
  red: '#9b1c1c',
  grey: '#8b93a1',
  grid: '#e4e7ec',
  ink: '#374151',
  series: ['#1f3864', '#0f766e', '#b45309', '#6d8bc2', '#7c3aed', '#8b93a1'],
  days: ['#dde5f3', '#bccbe6', '#96acd6', '#6d8bc2', '#3f62a3', '#1f3864'],
  tick: { fontSize: 12, fill: '#5b6472' },
  margin: { top: 8, right: 12, bottom: 4, left: 0 },
} as const;

interface BarLabelProps {
  x?: number | string;
  y?: number | string;
  width?: number | string;
  height?: number | string;
  value?: number | string;
}

/** A value label at the end of a horizontal bar. It never wraps. Use as LabelList content. */
export function barEndLabel({ x, y, width, height, value }: BarLabelProps) {
  return (
    <text
      x={Number(x) + Math.max(0, Number(width)) + 8}
      y={Number(y) + Number(height) / 2}
      dominantBaseline="central"
      fontSize={13}
      fontWeight={700}
      fill="#111827"
    >
      {value}
    </text>
  );
}
