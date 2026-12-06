import { useEffect, useRef, type CSSProperties, type ReactNode } from 'react';

/** A delay for one animated part, passed to CSS as a custom property. */
const delay = (seconds: number) => ({ '--d': `${seconds}s` }) as CSSProperties;

// Six equal days on top, six doubling days below.
const DAY_TOP = [30, 60, 90, 120, 150, 180, 210];
const DAY_BOTTOM = [0, 1, 3, 7, 15, 31, 63].map((n) => 30 + (n * 180) / 63);

function SixDays() {
  return (
    <>
      {DAY_TOP.map((x, i) => (
        <path key={x} className="s" d={`M${x} 50 L${DAY_BOTTOM[i]} 100`} />
      ))}
      {DAY_TOP.slice(0, 6).map((x, i) => (
        <rect key={x} x={x + 1} y={34} width={28} height={16} rx={3} fill={`rgba(201, 214, 242, ${0.1 + i * 0.07})`} />
      ))}
      {DAY_BOTTOM.slice(0, 6).map((x, i) => (
        <rect
          key={x}
          x={x + 0.4}
          y={100}
          width={Math.max(0.8, DAY_BOTTOM[i + 1] - x - 0.8)}
          height={16}
          rx={i < 2 ? 0.5 : 3}
          fill={`rgba(201, 214, 242, ${0.1 + i * 0.07})`}
        />
      ))}
      <circle className="gf v-days-top" cx={30} cy={42} r={5} />
      <circle className="gf v-days-bottom" cx={30} cy={108} r={5} />
    </>
  );
}

function ThousandYears() {
  return (
    <>
      <circle className="l" cx={74} cy={75} r={38} />
      <circle className="s v-ticks" cx={74} cy={75} r={31} />
      <path className="g v-hand-fast" d="M74 75 V48" />
      <circle className="gf" cx={74} cy={75} r={3} />
      <circle className="l" cx={166} cy={75} r={38} />
      <circle className="s v-ticks" cx={166} cy={75} r={31} />
      <path className="l v-hand-slow" d="M166 75 V48" />
      <circle className="f" cx={166} cy={75} r={3} />
    </>
  );
}

const LIFE_DOTS: [number, number][] = [
  [34, 38], [48, 42], [62, 36], [76, 40], [90, 37],
  [108, 62], [122, 82], [138, 96], [156, 106], [176, 111], [198, 115],
];

function Lifespans() {
  return (
    <>
      <path className="s" d="M24 20 V128 H216" />
      <path className="g v-draw" pathLength={1} d="M30 39 H94" style={delay(0)} />
      <path className="g v-draw" pathLength={1} d="M102 52 C 118 92, 150 110, 210 116" style={delay(0.5)} />
      {LIFE_DOTS.map(([x, y], i) => (
        <circle key={x} className="f v-pop" cx={x} cy={y} r={3.2} style={delay(0.12 * i)} />
      ))}
    </>
  );
}

const WAVE = `M-40 0 ${Array.from({ length: 9 }, () => 'q 10 -7 20 0 t 20 0').join(' ')}`;

function Ark() {
  return (
    <>
      <g className="v-rock">
        <path className="l ff" d="M78 70 H162 L154 100 H86 Z" />
        <path className="l" d="M100 70 V56 H140 V70" />
        <path className="g" d="M120 56 V42" />
      </g>
      <g transform="translate(0 96)">
        <path className="l v-wave" d={WAVE} />
      </g>
      <g transform="translate(0 112)">
        <path className="s v-wave slow" d={WAVE} />
      </g>
    </>
  );
}

function FineTuning() {
  return (
    <>
      <path className="l" d="M50 112 A70 70 0 0 1 190 112" />
      <path className="s v-gauge" d="M60 112 A60 60 0 0 1 180 112" />
      <path className="g band" d="M114.5 42.2 A70 70 0 0 1 125.5 42.2" />
      <path className="l v-needle" d="M120 112 V52" />
      <circle className="f" cx={120} cy={112} r={4} />
    </>
  );
}

function Numbers() {
  const dots: ReactNode[] = [];
  for (let row = 0; row < 6; row += 1) {
    for (let i = 0; i <= row; i += 1) {
      dots.push(
        <circle
          key={`${row}-${i}`}
          className={row === 5 ? 'gf v-pop' : 'f v-pop'}
          cx={120 + (i - row / 2) * 19}
          cy={28 + row * 18.5}
          r={4.2}
          style={delay(row * 0.28)}
        />,
      );
    }
  }
  return <>{dots}</>;
}

function Prophecy() {
  return (
    <>
      <path className="l" d="M120 36 V118 M96 118 H144" />
      <g className="v-scale">
        <path className="l" d="M58 42 H182" />
        <path className="s" d="M58 42 L42 80 M58 42 L74 80 M182 42 L166 80 M182 42 L198 80" />
        <path className="l" d="M38 80 Q58 96 78 80 M162 80 Q182 96 202 80" />
        <circle className="gf" cx={58} cy={79} r={7} />
        <circle className="f" cx={176} cy={81} r={4} />
        <circle className="f" cx={188} cy={81} r={4} />
      </g>
      <circle className="gf" cx={120} cy={40} r={3.5} />
    </>
  );
}

const GENESIS_LETTERS = 'INTHEBEGINNINGGODCREATEDTHEHEAVENANDTHEEARTHANDTHEEARTH';
const CODE_SKIP = 12;

function BibleCode() {
  return (
    <>
      {GENESIS_LETTERS.split('').map((letter, index) => {
        const column = index % 11;
        const row = Math.floor(index / 11);
        const hit = index % CODE_SKIP === 0;
        return (
          <text
            key={index}
            className={hit ? 'v-letter hit' : 'v-letter'}
            x={35 + column * 17}
            y={36 + row * 21}
            style={hit ? delay((index / CODE_SKIP) * 0.5) : undefined}
          >
            {letter}
          </text>
        );
      })}
    </>
  );
}

function Forgiveness() {
  return (
    <>
      <circle className="gf v-glow" cx={120} cy={75} r={16} />
      <circle className="l ff v-meet-left" cx={84} cy={75} r={30} />
      <circle className="l ff v-meet-right" cx={156} cy={75} r={30} />
    </>
  );
}

const NET_HUB: [number, number] = [120, 76];
const NET_NODES: [number, number][] = [
  [120, 36], [158, 62], [144, 108], [96, 108], [82, 62],
  [40, 90], [200, 102], [188, 40], [52, 38],
];
const NET_LEAVES: [number, number, number][] = [
  [0, 142, 14], [1, 196, 70], [2, 170, 132], [3, 70, 130], [4, 46, 62],
];

function Parables() {
  return (
    <>
      {NET_NODES.map(([x, y], i) => (
        <path key={`s${x}`} className="s v-draw" pathLength={1} d={`M${NET_HUB[0]} ${NET_HUB[1]} L${x} ${y}`} style={delay(0.2 * i)} />
      ))}
      {NET_LEAVES.map(([from, x, y], i) => (
        <path
          key={`l${x}`}
          className="s v-draw"
          pathLength={1}
          d={`M${NET_NODES[from][0]} ${NET_NODES[from][1]} L${x} ${y}`}
          style={delay(1.8 + 0.2 * i)}
        />
      ))}
      {NET_NODES.map(([x, y], i) => (
        <circle key={`n${x}`} className="f v-pop" cx={x} cy={y} r={3.6} style={delay(0.2 * i + 0.15)} />
      ))}
      {NET_LEAVES.map(([, x, y], i) => (
        <circle key={`f${x}`} className="f v-pop" cx={x} cy={y} r={2.6} style={delay(1.95 + 0.2 * i)} />
      ))}
      <circle className="gf v-hub" cx={NET_HUB[0]} cy={NET_HUB[1]} r={7} />
    </>
  );
}

const TREE: [string, number][] = [
  ['M120 134 V98', 0],
  ['M120 98 L94 74', 0.5],
  ['M120 98 L146 74', 0.5],
  ['M94 74 L76 52', 1],
  ['M94 74 L104 48', 1],
  ['M146 74 L136 48', 1],
  ['M146 74 L164 52', 1],
  ['M76 52 L64 34', 1.5],
  ['M76 52 L84 30', 1.5],
  ['M104 48 L98 26', 1.5],
  ['M104 48 L114 28', 1.5],
  ['M136 48 L126 28', 1.5],
  ['M136 48 L142 26', 1.5],
  ['M164 52 L156 30', 1.5],
  ['M164 52 L176 34', 1.5],
];
const LEAVES: [number, number][] = [[64, 34], [84, 30], [98, 26], [114, 28], [126, 28], [142, 26], [156, 30], [176, 34]];

function MustardSeed() {
  return (
    <>
      <path className="s" d="M70 134 H170" />
      {TREE.map(([d, wait]) => (
        <path key={d} className="l v-draw" pathLength={1} d={d} style={delay(wait)} />
      ))}
      {LEAVES.map(([x, y], i) => (
        <circle key={x} className="gf v-pop" cx={x} cy={y} r={3.4} style={delay(2 + i * 0.07)} />
      ))}
      <circle className="gf" cx={120} cy={134} r={4.5} />
    </>
  );
}

function Doomsday() {
  return (
    <>
      <path className="l" d="M32 64 V86" />
      <path className="l" d="M32 75 H108" />
      <path className="s dashed" d="M108 75 H214" />
      <circle className="gf v-now" cx={108} cy={75} r={12} />
      <circle className="gf" cx={108} cy={75} r={5.5} />
      <g className="v-end">
        <path className="g" d="M128 62 V88" />
        <text className="v-mark" x={128} y={52}>
          ?
        </text>
      </g>
    </>
  );
}

const ART: Record<string, () => JSX.Element> = {
  'six-days': SixDays,
  'thousand-years': ThousandYears,
  lifespans: Lifespans,
  ark: Ark,
  'fine-tuning': FineTuning,
  numbers: Numbers,
  prophecy: Prophecy,
  'bible-code': BibleCode,
  forgiveness: Forgiveness,
  parables: Parables,
  'mustard-seed': MustardSeed,
  doomsday: Doomsday,
};

/**
 * A small moving picture for one model. It is decoration: the meaning is always
 * given in words beside it. The motion runs only while the picture is on screen.
 */
export function Vignette({ slug, className }: { slug: string; className?: string }) {
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const node = ref.current;
    if (!node) return undefined;
    if (!('IntersectionObserver' in window)) {
      node.dataset.live = 'true';
      return undefined;
    }
    const observer = new IntersectionObserver(([entry]) => {
      node.dataset.live = entry.isIntersecting ? 'true' : 'false';
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const Art = ART[slug];
  if (!Art) return null;
  return (
    <svg
      ref={ref}
      className={`vignette${className ? ` ${className}` : ''}`}
      viewBox="0 0 240 150"
      aria-hidden="true"
      focusable="false"
    >
      <Art />
    </svg>
  );
}
