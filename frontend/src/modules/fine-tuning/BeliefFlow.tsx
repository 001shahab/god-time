interface FlowItem {
  key: string;
  name: string;
  colour: string;
  /** Share of belief before the evidence, between 0 and 1. */
  prior: number;
  /** Share of belief after the evidence, between 0 and 1. */
  posterior: number;
  priorText: string;
  posteriorText: string;
}

const W = 600;
const H = 200;
const BAR = 34;
const GAP = 4;

function stack(shares: number[]): { top: number; height: number }[] {
  const room = H - GAP * (shares.length - 1);
  let y = 0;
  return shares.map((share) => {
    const height = Math.max(0, share) * room;
    const slot = { top: y, height };
    y += height + GAP;
    return slot;
  });
}

/**
 * Belief before and after the evidence, drawn as bands that flow from left to
 * right. The height of a band is its share: priors on the left, posteriors on
 * the right. All values are the ones computed by the model.
 */
export function BeliefFlow({ items }: { items: FlowItem[] }) {
  const before = stack(items.map((item) => item.prior));
  const after = stack(items.map((item) => item.posterior));
  const x0 = BAR;
  const x1 = W - BAR;
  const mid = W / 2;
  const summary = items
    .map((item) => `${item.name}: ${item.priorText} before, ${item.posteriorText} after`)
    .join('. ');

  return (
    <div className="flow">
      <ul className="flow-side" aria-hidden="true">
        <li className="flow-head">Before</li>
        {items.map((item) => (
          <li key={item.key}>
            <i style={{ background: item.colour }} />
            <span>{item.name}</span>
            <strong>{item.priorText}</strong>
          </li>
        ))}
      </ul>
      <svg className="flow-art" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`Belief before and after the evidence. ${summary}.`}>
        {items.map((item, index) => {
          const a = before[index];
          const b = after[index];
          return (
            <g key={item.key} fill={item.colour}>
              <path
                className="flow-band"
                opacity="0.32"
                d={`M${x0} ${a.top} C${mid} ${a.top} ${mid} ${b.top} ${x1} ${b.top} L${x1} ${b.top + b.height} C${mid} ${b.top + b.height} ${mid} ${a.top + a.height} ${x0} ${a.top + a.height} Z`}
              />
              <path className="flow-band" d={`M0 ${a.top} L${x0} ${a.top} L${x0} ${a.top + a.height} L0 ${a.top + a.height} Z`} />
              <path className="flow-band" d={`M${x1} ${b.top} L${W} ${b.top} L${W} ${b.top + b.height} L${x1} ${b.top + b.height} Z`} />
            </g>
          );
        })}
      </svg>
      <ul className="flow-side flow-after" aria-hidden="true">
        <li className="flow-head">After</li>
        {items.map((item) => (
          <li key={item.key}>
            <i style={{ background: item.colour }} />
            <span>{item.name}</span>
            <strong>{item.posteriorText}</strong>
          </li>
        ))}
      </ul>
    </div>
  );
}
