import { useEffect, useMemo, useState } from 'react';
import type { CSSProperties } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CHART, ChartCard, TOOLTIP } from '../../components/ChartCard';
import { Segmented, Stat } from '../../components/Controls';
import type { Source } from '../../components/InfoPanel';
import { ErrorNote, Loader, ProgressBar } from '../../components/Loader';
import { ModulePage, Section } from '../../components/ModulePage';
import { NumberField } from '../../components/NumberField';
import { ResultActions } from '../../components/ResultActions';
import { SliderField } from '../../components/SliderField';
import { TextField } from '../../components/TextField';
import { useApi } from '../../hooks/useApi';
import { useElementWidth } from '../../hooks/useElementWidth';
import { useJob } from '../../hooks/useJob';
import { useUrlState } from '../../hooks/useUrlState';
import { formatInt, formatLarge, formatNumber } from '../../utils/format';
import type { GridResponse, SearchResult, TextId, WordResult } from './types';
import './bible-code.css';

const DEFAULTS = { words: 'TORAH MOSES JESUS EDEN WHALE AHAB', smin: 2, smax: 500, seed: 1, text: 'genesis', word: '', hit: -1 };
const MAX_SKIP = 3000;
const MAX_WORK = 20000;
const SHORT: Record<TextId, string> = { genesis: 'Genesis', moby_dick: 'Moby-Dick', shuffled: 'Shuffled Genesis' };
const COLUMN: Record<TextId, string> = { genesis: 'Genesis', moby_dick: 'Moby-Dick', shuffled: 'Shuffled' };
const TEXT_OPTIONS: { value: TextId; label: string }[] = [
  { value: 'genesis', label: 'Genesis' },
  { value: 'moby_dick', label: 'Moby-Dick' },
  { value: 'shuffled', label: 'Shuffled' },
];

const SOURCES: Source[] = [
  {
    citation: 'Witztum, D., Rips, E. and Rosenberg, Y. (1994). Equidistant letter sequences in the Book of Genesis. Statistical Science 9(3), 429-438.',
    url: 'https://doi.org/10.1214/ss/1177010393',
    note: 'The original claim, made for the Hebrew text of Genesis.',
  },
  {
    citation: 'McKay, B., Bar-Natan, D., Bar-Hillel, M. and Kalai, G. (1999). Solving the Bible Code puzzle. Statistical Science 14(2), 150-173.',
    url: 'https://doi.org/10.1214/ss/1009212243',
    note: 'The test of that claim, in the same journal.',
  },
  {
    citation: 'The Bible, King James Version, Book 1: Genesis. Project Gutenberg eBook 8001.',
    url: 'https://www.gutenberg.org/ebooks/8001',
    note: 'Public domain. Cleaned to letters only: 151,837 letters.',
  },
  {
    citation: 'Melville, H. (1851). Moby-Dick; or, The Whale. Project Gutenberg eBook 2701.',
    url: 'https://www.gutenberg.org/ebooks/2701',
    note: 'Public domain. Cleaned to letters only, from the start of the novel. The first 151,837 letters are used.',
  },
];

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

function parseWords(raw: string): string[] {
  const seen: string[] = [];
  for (const piece of raw.toUpperCase().split(/[\s,;]+/)) {
    if (piece && !seen.includes(piece)) seen.push(piece);
  }
  return seen;
}

function wordProblem(words: string[]): string | null {
  if (words.length === 0) return 'Enter at least one word.';
  if (words.length > 10) return 'Enter at most 10 words.';
  for (const word of words) {
    if (!/^[A-Z]+$/.test(word)) return `"${word}" must contain only the letters A to Z.`;
    if (word.length < 3 || word.length > 12) return `"${word}" must have 3 to 12 letters.`;
  }
  return null;
}

function ordinal(k: number): string {
  const tens = k % 100;
  if (tens >= 11 && tens <= 13) return `${formatInt(k)}th`;
  const suffix = ['th', 'st', 'nd', 'rd'][k % 10] ?? 'th';
  return `${formatInt(k)}${suffix}`;
}

function predicted(value: number): string {
  if (value >= 100) return formatInt(Math.round(value));
  return formatNumber(value, { digits: 2, style: value >= 0.01 ? 'plain' : 'auto' });
}

function asExpected(row: WordResult): boolean {
  return Math.abs(row.observed - row.expected) <= 3 * row.sd + 1;
}

function LetterGrid({ text, hit, length, seed }: { text: TextId; hit: { start: number; skip: number }; length: number; seed: number }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const fit = Math.floor((width - 16) / 26);
  const columns = width > 0 ? clamp(fit % 2 === 0 ? fit - 1 : fit, 7, 25) : 0;
  const grid = useApi<GridResponse>(columns > 0 ? '/bible-code/grid' : null, {
    text,
    start: hit.start,
    skip: hit.skip,
    len: length,
    seed,
    cols: columns,
  });
  const data = grid.data;
  const [sweep, setSweep] = useState(0);
  let hitOrder = 0;
  return (
    <div ref={ref}>
      <ErrorNote message={grid.error} />
      {data ? (
        <div className="grid-wrap">
          <div
            className="letter-grid is-sweeping"
            style={{ gridTemplateColumns: `repeat(${data.columns}, 24px)` }}
            role="img"
            aria-label={`Letter grid. The word ${data.word} reads ${hit.skip > 0 ? 'down' : 'up'} one column.`}
          >
            {data.rows.flatMap((row, r) =>
              row.map((cell, c) => {
                // A sweep runs down the grid. The letters of the word answer it in turn.
                // They light in the order the word is read: down the column, or up it.
                const seen = cell.hit ? (hitOrder += 1) : 0;
                const order = hit.skip > 0 ? seen : length + 1 - seen;
                return (
                  <span
                    key={`${sweep}-${r}-${c}`}
                    className={cell.hit ? 'hit' : undefined}
                    style={{ '--row': r, '--order': order } as CSSProperties}
                  >
                    {cell.letter}
                  </span>
                );
              }),
            )}
          </div>
        </div>
      ) : (
        <Loader />
      )}
      {data ? (
        <div className="grid-again">
          <button type="button" className="btn btn-small btn-play" onClick={() => setSweep(sweep + 1)}>
            Sweep the grid again
          </button>
        </div>
      ) : null}
      {data ? (
        <p className="note" style={{ marginTop: 12 }}>
          Each row of the grid is {formatInt(data.row_length)} letters long, so the word reads straight{' '}
          {hit.skip > 0 ? 'down' : 'up'} one column.
          {data.complete_rows ? '' : ` Only the ${data.columns} letters around the word are shown from each row.`}
        </p>
      ) : null}
    </div>
  );
}

export default function BibleCodePage() {
  const [p, set] = useUrlState(DEFAULTS);
  const words = useMemo(() => parseWords(p.words), [p.words]);
  const skipMin = Math.round(clamp(p.smin, 1, MAX_SKIP));
  const skipMax = Math.round(clamp(p.smax, skipMin, MAX_SKIP));
  const seed = Math.round(clamp(p.seed, 0, 2 ** 31 - 1));
  const tooLarge = words.length * (skipMax - skipMin + 1) > MAX_WORK;
  const problem = wordProblem(words) ?? (tooLarge ? 'That search is too large. Use fewer words or a narrower skip range.' : null);
  const params = { words: words.join(' '), smin: skipMin, smax: skipMax, seed, text: p.text, word: p.word, hit: p.hit };

  const job = useJob<SearchResult>('bible-code');
  const { run } = job;
  const key = `${words.join(',')}|${skipMin}|${skipMax}|${seed}`;
  useEffect(() => {
    if (problem) return;
    run({ words, skip_min: skipMin, skip_max: skipMax, seed });
    // The key holds every input of the search.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, problem, run]);

  const result = job.result;
  const textId: TextId = TEXT_OPTIONS.some((option) => option.value === p.text) ? (p.text as TextId) : 'genesis';
  const chosenText = result?.texts.find((entry) => entry.id === textId);
  const withHits = chosenText?.words.filter((row) => row.hits.length > 0) ?? [];
  const chosenWord = withHits.find((row) => row.word === p.word) ?? withHits[0];
  const hitCount = chosenWord?.hits.length ?? 0;
  const hitIndex = hitCount > 0 ? (p.hit >= 0 && p.hit < hitCount ? Math.round(p.hit) : Math.floor(hitCount / 3)) : 0;
  const hit = chosenWord?.hits[hitIndex];

  const totals = result?.texts.map((entry) => ({
    text: COLUMN[entry.id],
    found: entry.total_observed,
    predicted: Math.round(entry.total_expected * 10) / 10,
  }));
  const genesis = result?.texts[0];
  const tries = genesis?.words.reduce((sum, row) => sum + row.tries, 0) ?? 0;
  const csv = result?.texts.flatMap((entry) =>
    entry.words.map((row) => ({
      text: entry.name,
      word: row.word,
      found: row.observed,
      found_forwards: row.forward,
      found_backwards: row.backward,
      predicted_by_chance: row.expected,
      places_searched: row.tries,
    })),
  );

  return (
    <ModulePage
      slug="bible-code"
      lede="Some claim that Genesis hides words, spelled by taking letters at equal steps through the text. That is a claim a computer can test. Search for any words here, in Genesis, in a novel about a whale, and in Genesis with its letters shuffled."
      assumptions={[
        'The texts are in English: the King James Version of Genesis and Moby-Dick. The original claim was about the Hebrew text.',
        'Only the letters A to Z are kept. Spaces, punctuation and verse numbers are removed.',
        'All three texts have the same number of letters (151,837). Moby-Dick is cut to its first 151,837 letters. The shuffled text is Genesis with its letters in random order, set by the seed.',
        'A hit is a word spelled by letters a fixed number of steps apart, read forwards or backwards. A word that reads the same both ways is counted once.',
        'The prediction treats each letter as independent, with the frequency it has in that text. Real language is not quite like that, so natural texts can differ a little from the prediction.',
      ]}
      limits={[
        'It does not repeat the 1994 experiment, which measured how close pairs of related words lie in the Hebrew text. It tests the simpler idea underneath: that finding a word at equal spacing is surprising.',
        'It does not show that Genesis has no meaning, no structure or no author. It says nothing about the truth of the text.',
        'It cannot prove that no hidden message exists. It shows that the hits found are the hits chance predicts, in a holy book and in a novel alike.',
      ]}
      sources={SOURCES}
    >
      <Section
        title="Search for hidden words"
        intro="Enter up to 10 English words. Each is searched in all three texts, forwards and backwards, at every spacing in the range."
        controls={
          <>
            <h3>The search</h3>
            <TextField
              label="Words"
              value={p.words}
              hint="3 to 12 letters each, separated by spaces."
              onChange={(value) => set({ words: parseWords(value).join(' '), word: '', hit: -1 })}
            />
            <NumberField label="Smallest skip" value={skipMin} min={1} max={MAX_SKIP} integer hint="A skip of 2 takes every 2nd letter." onChange={(value) => set({ smin: value, hit: -1 })} />
            <NumberField label="Largest skip" value={skipMax} min={1} max={MAX_SKIP} integer onChange={(value) => set({ smax: Math.max(value, skipMin), hit: -1 })} />
            <NumberField label="Seed for the shuffle" value={seed} min={0} max={2 ** 31 - 1} integer hint="The same seed gives the same shuffled text." onChange={(value) => set({ seed: value, hit: -1 })} />
            <button type="button" className="btn btn-primary" disabled={Boolean(problem) || job.status === 'running'} onClick={() => run({ words, skip_min: skipMin, skip_max: skipMax, seed })}>
              Search
            </button>
          </>
        }
      >
        <ErrorNote message={problem ?? job.error} />
        {job.status === 'running' ? <ProgressBar value={job.progress} label="Searching three texts" /> : null}
        {result && totals ? (
          <>
            <div className="card">
              <div className="grid-3" aria-live="polite">
                {result.texts.map((entry) => (
                  <Stat
                    key={entry.id}
                    big
                    label={`Found in ${SHORT[entry.id]}`}
                    value={formatInt(entry.total_observed)}
                    sub={`Chance predicts ${predicted(entry.total_expected)}`}
                  />
                ))}
              </div>
            </div>
            <ChartCard
              title="Hits found, and hits that chance predicts"
              description={`All ${result.words.length} words together, skips ${formatInt(result.skip_min)} to ${formatInt(result.skip_max)}.`}
              height={280}
              summary={
                <>
                  Genesis holds {formatInt(result.texts[0].total_observed)} hits. Chance predicts{' '}
                  {predicted(result.texts[0].total_expected)}. The first {formatInt(result.texts[1].letters)} letters of
                  Moby-Dick hold {formatInt(result.texts[1].total_observed)} (chance predicts{' '}
                  {predicted(result.texts[1].total_expected)}), and shuffled Genesis holds{' '}
                  {formatInt(result.texts[2].total_observed)}. The two books differ from each other only because their
                  letter frequencies differ.
                </>
              }
              actions={<ResultActions rows={csv} filename="bible-code-search.csv" params={params} />}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={totals} margin={{ top: 8, right: 8, bottom: 4, left: 4 }} barGap={4}>
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis dataKey="text" tick={CHART.tick} tickLine={false} interval={0} />
                  <YAxis tick={CHART.tick} width={52} tickFormatter={(value: number) => formatInt(value)} />
                  <Tooltip {...TOOLTIP} cursor={{ fill: 'rgba(31, 56, 100, 0.05)' }} formatter={(value: number, name: string) => [formatInt(Math.round(value)), name]} />
                  <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="found" name="Found" fill={CHART.navy} radius={[5, 5, 0, 0]} isAnimationActive={false} maxBarSize={56} />
                  <Bar dataKey="predicted" name="Chance predicts" fill={CHART.navyLight} radius={[5, 5, 0, 0]} isAnimationActive={false} maxBarSize={56} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <div className="card stack">
              <h3 className="card-title">Word by word</h3>
              <div className="table-wrap">
                <table className="table table-cards">
                  <caption className="sr-only">For each word: hits found and hits predicted by chance, in each of the three texts.</caption>
                  <thead>
                    <tr>
                      <th scope="col">Word</th>
                      {result.texts.map((entry) => (
                        <th scope="col" className="right" key={entry.id}>
                          {COLUMN[entry.id]}
                        </th>
                      ))}
                      <th scope="col">Verdict</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.words.map((word, w) => {
                      const rows = result.texts.map((entry) => entry.words[w]);
                      const fine = rows.every(asExpected);
                      return (
                        <tr key={word}>
                          <th scope="row">{word}</th>
                          {rows.map((row, t) => (
                            <td className="right" data-label={COLUMN[result.texts[t].id]} key={result.texts[t].id}>
                              <div>
                                <strong className="num">{formatInt(row.observed)}</strong>
                                <span className="muted num"> / {predicted(row.expected)}</span>
                              </div>
                            </td>
                          ))}
                          <td data-label="Verdict">
                            <span className={`status ${fine ? 'status-good' : 'status-neutral'}`}>{fine ? 'As predicted' : 'Off the estimate'}</span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="note">
                Each cell shows hits found, then hits predicted by chance. "As predicted" means that every count lies
                within three standard deviations of its prediction. Real books can drift a little from the estimate,
                in either direction, because language is not random letters.
              </p>
            </div>
          </>
        ) : problem ? null : (
          <Loader label="Searching" />
        )}
      </Section>

      <Section
        title="See one hit on the letter grid"
        intro="Hidden words look striking when the text is laid out in rows of the right length. Any hit can be shown this way, in any text."
        controls={
          <>
            <h3>The hit</h3>
            <Segmented label="Text" value={textId} options={TEXT_OPTIONS} onChange={(value) => set({ text: value, hit: -1 })} />
            <div className="field">
              <span className="field-label">Word</span>
              <div className="word-chips">
                {withHits.map((row) => (
                  <button
                    key={row.word}
                    type="button"
                    className={`btn btn-small${row.word === chosenWord?.word ? ' btn-primary' : ''}`}
                    aria-pressed={row.word === chosenWord?.word}
                    onClick={() => set({ word: row.word, hit: -1 })}
                  >
                    {row.word}
                  </button>
                ))}
              </div>
            </div>
            {hitCount > 1 ? (
              <SliderField
                label="Example"
                value={hitIndex + 1}
                min={1}
                max={hitCount}
                step={1}
                display={`${hitIndex + 1} of ${hitCount}`}
                hint="Examples run from the smallest skip to the largest."
                onChange={(value) => set({ hit: value - 1 })}
              />
            ) : null}
          </>
        }
      >
        {chosenText && chosenWord && hit ? (
          <div className="card stack-lg">
            <p className="prose" aria-live="polite">
              <strong>{chosenWord.word}</strong> in {SHORT[chosenText.id]}: it starts at letter {formatInt(hit.start + 1)} and
              reads {hit.skip > 0 ? 'forwards' : 'backwards'}, taking every {ordinal(Math.abs(hit.skip))} letter.
            </p>
            <LetterGrid text={chosenText.id} hit={hit} length={chosenWord.word.length} seed={result?.seed ?? seed} />
            <div className="actions">
              <ResultActions
                rows={chosenWord.hits.map((entry) => ({ text: chosenText.name, word: chosenWord.word, first_letter_position: entry.start + 1, skip: entry.skip }))}
                filename={`bible-code-${chosenWord.word.toLowerCase()}-examples.csv`}
                params={params}
              />
            </div>
          </div>
        ) : result ? (
          <p className="callout">None of these words was found in {SHORT[textId]}. Try shorter words or a wider skip range.</p>
        ) : (
          <Loader />
        )}
      </Section>

      <Section title="Why finding a word proves nothing" intro="The search is far larger than it feels, and the searcher makes many free choices.">
        <div className="grid-2">
          <div className="card stack">
            <h3 className="card-title">Many places to look</h3>
            {genesis ? (
              <Stat
                big
                label="Places searched in Genesis"
                value={formatLarge(tries)}
                sub={`Every starting letter, every skip from ${formatInt(skipMin)} to ${formatInt(skipMax)}, both directions, for ${words.length} ${words.length === 1 ? 'word' : 'words'}`}
              />
            ) : null}
            <p className="prose">
              A word of five letters has a tiny chance of appearing at any one place. But with this many places, tiny
              chances add up to a predictable number of hits. The prediction needs only the letter frequencies of the
              text.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">Many ways to choose</h3>
            <p className="prose">
              Which words count? Which spelling of a name? Which range of skips? Which edition of the text? Each choice
              is another chance to find something. When choices are made after looking, a striking pattern is nearly
              certain. Statisticians call this the multiple comparisons problem.
            </p>
            <p className="prose">A fair test fixes every choice in advance, then counts. That is what the table above does.</p>
          </div>
        </div>
        <div className="grid-2">
          <div className="card stack">
            <h3 className="card-title">1994: the claim</h3>
            <p className="prose">
              Witztum, Rips and Rosenberg reported that the names of famous rabbis lay unusually close to their dates
              of birth and death, as equidistant letter sequences in the Hebrew text of Genesis. It was a real,
              testable claim, published in a leading journal.
            </p>
          </div>
          <div className="card stack">
            <h3 className="card-title">1999: the test</h3>
            <p className="prose">
              McKay, Bar-Natan, Bar-Hillel and Kalai tested it in the same journal. They found that the result
              depended on choices made in preparing the list of names, and that similar choices produced a similar
              result in a Hebrew translation of War and Peace.
            </p>
            <p className="prose">
              The claim did not survive testing. That is how a Model is meant to work: it can be checked, and it can
              fail.
            </p>
          </div>
        </div>
      </Section>
    </ModulePage>
  );
}
