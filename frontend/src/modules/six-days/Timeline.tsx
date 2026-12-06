import { CHART } from '../../components/ChartCard';
import { useElementWidth } from '../../hooks/useElementWidth';
import { formatNumber, formatYears } from '../../utils/format';
import type { DayRow, EventRow } from './types';

interface TimelineProps {
  days: DayRow[];
  events: EventRow[];
  age: number;
  /** The moment chosen in the converter, drawn on both clocks. */
  marker?: { divine: number; cosmic: number };
}

const DAY_TEXT = ['#111827', '#111827', '#111827', '#111827', '#ffffff', '#ffffff'];
const MARKER = CHART.amber;
const PIN_R = 10;
const PIN_GAP = 23;

interface Pin {
  event: EventRow;
  number: number;
  position: number;
  level: number;
}

/** Give each event a stagger level so that numbered pins never overlap. */
function layoutPins(events: EventRow[], toPosition: (gyr: number) => number): Pin[] {
  const lastAtLevel: number[] = [];
  return events.map((event, index) => {
    const position = toPosition(event.cosmic_gyr);
    let level = 0;
    while (lastAtLevel[level] !== undefined && position - lastAtLevel[level] < PIN_GAP) level += 1;
    lastAtLevel[level] = position;
    return { event, number: index + 1, position, level };
  });
}

function pinTitle(event: EventRow): string {
  return `${event.name}: ${formatYears(event.years_after_big_bang)} after the Big Bang, in day ${event.model_day}`;
}

function Horizontal({ days, events, age, marker, width }: TimelineProps & { width: number }) {
  const pad = 16;
  const trackW = width - 2 * pad;
  const top = { y: 30, h: 52 };
  const bottom = { y: 196, h: 52 };
  const height = 292;
  const xTop = (t: number) => pad + (t / 6) * trackW;
  const xBot = (gyr: number) => pad + (gyr / age) * trackW;
  const pins = layoutPins(events, xBot);

  // Axis labels at the day boundaries, skipping any that would collide.
  const ticks: { x: number; label: string }[] = [];
  const boundaries = [0, ...days.map((day) => day.end_gyr)];
  boundaries.forEach((gyr) => {
    const x = xBot(gyr);
    const previous = ticks[ticks.length - 1];
    if (!previous || x - previous.x >= 46) {
      ticks.push({ x, label: formatNumber(gyr, { digits: 3, style: 'plain' }) });
    }
  });

  return (
    <svg width={width} height={height} role="img" aria-labelledby="timeline-title">
      <title id="timeline-title">
        Two clocks. Top: six equal creation days. Bottom: the same six days stretched to cosmic
        time, with dated events marked.
      </title>
      <text x={pad} y={18} fontSize="12" fontWeight="700" fill={CHART.ink} letterSpacing="0.06em">
        THE DIVINE CLOCK: SIX EQUAL DAYS
      </text>

      {days.map((day, i) => {
        const x0 = xTop(day.day - 1);
        const x1 = xTop(day.day);
        const b0 = xBot(day.start_gyr);
        const b1 = xBot(day.end_gyr);
        return (
          <g key={day.day}>
            <path
              d={`M${x0} ${top.y + top.h} L${x1} ${top.y + top.h} L${b1} ${bottom.y} L${b0} ${bottom.y} Z`}
              fill={CHART.days[i]}
              opacity="0.38"
            />
            <rect x={x0 + 1} y={top.y} width={x1 - x0 - 2} height={top.h} rx="6" fill={CHART.days[i]}>
              <title>{`Day ${day.day}: ${day.genesis.headline} (${day.genesis.reference})`}</title>
            </rect>
            <text
              x={(x0 + x1) / 2}
              y={top.y + top.h / 2 + 5}
              textAnchor="middle"
              fontSize="14"
              fontWeight="700"
              fill={DAY_TEXT[i]}
            >
              Day {day.day}
            </text>
            <rect
              x={b0 + 0.5}
              y={bottom.y}
              width={Math.max(1, b1 - b0 - 1)}
              height={bottom.h}
              rx={b1 - b0 > 12 ? 6 : 2}
              fill={CHART.days[i]}
            >
              <title>{`Day ${day.day} in cosmic time: ${formatNumber(day.duration_gyr)} billion years`}</title>
            </rect>
            {b1 - b0 >= 46 ? (
              <text
                x={(b0 + b1) / 2}
                y={bottom.y + (b1 - b0 >= 96 ? 23 : 31)}
                textAnchor="middle"
                fontSize="14"
                fontWeight="700"
                fill={DAY_TEXT[i]}
              >
                Day {day.day}
              </text>
            ) : null}
            {b1 - b0 >= 96 ? (
              <text
                x={(b0 + b1) / 2}
                y={bottom.y + 40}
                textAnchor="middle"
                fontSize="12"
                fill={DAY_TEXT[i]}
              >
                {formatNumber(day.duration_gyr)} billion years
              </text>
            ) : null}
          </g>
        );
      })}

      {pins.map((pin) => {
        const cy = bottom.y - 16 - pin.level * 24;
        return (
          <g key={pin.event.id} className={marker && pin.event.cosmic_gyr <= marker.cosmic ? 'pin is-lit' : 'pin'}>
            <title>{pinTitle(pin.event)}</title>
            <line x1={pin.position} x2={pin.position} y1={cy + PIN_R} y2={bottom.y} stroke={CHART.navy} strokeWidth="1" />
            <line x1={pin.position} x2={pin.position} y1={bottom.y} y2={bottom.y + bottom.h} stroke="#fff" strokeWidth="1.5" opacity="0.9" />
            <circle
              cx={pin.position}
              cy={cy}
              r={PIN_R}
              fill="#fff"
              stroke={CHART.navy}
              strokeWidth="1.5"
              strokeDasharray={pin.event.uncertain ? '3 2' : undefined}
            />
            <text x={pin.position} y={cy + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill={CHART.navy}>
              {pin.number}
            </text>
          </g>
        );
      })}

      {ticks.map((tick) => (
        <g key={tick.x}>
          <line x1={tick.x} x2={tick.x} y1={bottom.y + bottom.h} y2={bottom.y + bottom.h + 6} stroke={CHART.grey} />
          <text x={tick.x} y={bottom.y + bottom.h + 20} textAnchor="middle" fontSize="12" fill={CHART.tick.fill}>
            {tick.label}
          </text>
        </g>
      ))}
      <text x={pad} y={height - 4} fontSize="12" fontWeight="700" fill={CHART.ink} letterSpacing="0.06em">
        THE COSMIC CLOCK: BILLIONS OF YEARS SINCE THE BIG BANG
      </text>

      {marker ? (
        <g aria-hidden="true">
          <path
            d={`M${xTop(marker.divine)} ${top.y - 6} L${xTop(marker.divine)} ${top.y + top.h} L${xBot(marker.cosmic)} ${bottom.y} L${xBot(marker.cosmic)} ${bottom.y + bottom.h + 6}`}
            fill="none"
            stroke={MARKER}
            strokeWidth="2.5"
            strokeLinejoin="round"
          />
          <circle cx={xTop(marker.divine)} cy={top.y - 6} r="4" fill={MARKER} />
          <circle cx={xBot(marker.cosmic)} cy={bottom.y + bottom.h + 6} r="4" fill={MARKER} />
        </g>
      ) : null}
    </svg>
  );
}

function Vertical({ days, events, age, marker, width }: TimelineProps & { width: number }) {
  const top = 34;
  const trackH = 500;
  const height = top + trackH + 30;
  const left = { x: 8, w: 78 };
  const right = { x: width - 168, w: 78 };
  const yDiv = (t: number) => top + (t / 6) * trackH;
  const yCos = (gyr: number) => top + (gyr / age) * trackH;
  const pins = layoutPins(events, yCos);

  return (
    <svg width={width} height={height} role="img" aria-labelledby="timeline-title-v">
      <title id="timeline-title-v">
        Two clocks. Left: six equal creation days. Right: the same six days stretched to cosmic
        time, with dated events marked.
      </title>
      <text x={left.x} y={14} fontSize="11" fontWeight="700" fill={CHART.ink} letterSpacing="0.05em">
        DIVINE CLOCK
      </text>
      <text x={right.x} y={14} fontSize="11" fontWeight="700" fill={CHART.ink} letterSpacing="0.05em">
        COSMIC CLOCK
      </text>
      <text x={right.x} y={27} fontSize="11" fill={CHART.tick.fill}>
        0 at the Big Bang
      </text>

      {days.map((day, i) => {
        const y0 = yDiv(day.day - 1);
        const y1 = yDiv(day.day);
        const c0 = yCos(day.start_gyr);
        const c1 = yCos(day.end_gyr);
        return (
          <g key={day.day}>
            <path
              d={`M${left.x + left.w} ${y0} L${right.x} ${c0} L${right.x} ${c1} L${left.x + left.w} ${y1} Z`}
              fill={CHART.days[i]}
              opacity="0.38"
            />
            <rect x={left.x} y={y0 + 1} width={left.w} height={y1 - y0 - 2} rx="6" fill={CHART.days[i]} />
            <text
              x={left.x + left.w / 2}
              y={(y0 + y1) / 2 + 5}
              textAnchor="middle"
              fontSize="14"
              fontWeight="700"
              fill={DAY_TEXT[i]}
            >
              Day {day.day}
            </text>
            <rect
              x={right.x}
              y={c0 + 0.5}
              width={right.w}
              height={Math.max(1, c1 - c0 - 1)}
              rx={c1 - c0 > 12 ? 6 : 2}
              fill={CHART.days[i]}
            />
            {c1 - c0 >= 20 ? (
              <text
                x={right.x + right.w / 2}
                y={(c0 + c1) / 2 + (c1 - c0 >= 44 ? -2 : 5)}
                textAnchor="middle"
                fontSize="14"
                fontWeight="700"
                fill={DAY_TEXT[i]}
              >
                Day {day.day}
              </text>
            ) : null}
            {c1 - c0 >= 44 ? (
              <text
                x={right.x + right.w / 2}
                y={(c0 + c1) / 2 + 15}
                textAnchor="middle"
                fontSize="11"
                fill={DAY_TEXT[i]}
              >
                {formatNumber(day.duration_gyr)} Gyr
              </text>
            ) : null}
          </g>
        );
      })}

      {pins.map((pin) => {
        const cx = right.x + right.w + 18 + pin.level * 24;
        return (
          <g key={pin.event.id} className={marker && pin.event.cosmic_gyr <= marker.cosmic ? 'pin is-lit' : 'pin'}>
            <title>{pinTitle(pin.event)}</title>
            <line x1={right.x} x2={cx - PIN_R} y1={pin.position} y2={pin.position} stroke={CHART.navy} strokeWidth="1" />
            <circle
              cx={cx}
              cy={pin.position}
              r={PIN_R}
              fill="#fff"
              stroke={CHART.navy}
              strokeWidth="1.5"
              strokeDasharray={pin.event.uncertain ? '3 2' : undefined}
            />
            <text x={cx} y={pin.position + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill={CHART.navy}>
              {pin.number}
            </text>
          </g>
        );
      })}

      <text x={right.x} y={top + trackH + 18} fontSize="11" fill={CHART.tick.fill}>
        {formatNumber(age, { digits: 4, style: 'plain' })} billion years: now
      </text>

      {marker ? (
        <g aria-hidden="true">
          <path
            d={`M${left.x - 4} ${yDiv(marker.divine)} L${left.x + left.w} ${yDiv(marker.divine)} L${right.x} ${yCos(marker.cosmic)} L${right.x + right.w + 4} ${yCos(marker.cosmic)}`}
            fill="none"
            stroke={MARKER}
            strokeWidth="2.5"
            strokeLinejoin="round"
          />
          <circle cx={left.x - 2} cy={yDiv(marker.divine)} r="4" fill={MARKER} />
        </g>
      ) : null}
    </svg>
  );
}

/**
 * The "two clocks" timeline. Six equal day blocks on one track, and the same
 * six days to scale on the cosmic track, joined by bands. Horizontal on wide
 * screens, vertical on narrow ones.
 */
export function Timeline(props: TimelineProps) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const vertical = width > 0 && width < 560;
  return (
    <div>
      <div ref={ref} className="timeline-box">
        {width === 0 ? null : vertical ? (
          <Vertical {...props} width={width} />
        ) : (
          <Horizontal {...props} width={width} />
        )}
      </div>
      <ol className="pin-list">
        {props.events.map((event, index) => (
          <li key={event.id}>
            <span className={`pin-number${event.uncertain ? ' uncertain' : ''}`} aria-hidden="true">
              {index + 1}
            </span>
            <span>
              <strong>{event.short_name}</strong>
              {event.uncertain ? <span className="tag pin-tag">uncertain</span> : null}
              <br />
              <span className="note">
                {formatYears(event.years_after_big_bang)} after the Big Bang. Day {event.model_day}.
              </span>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}
