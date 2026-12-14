const BOOK_URL = 'https://www.amazon.de/dp/9916443920';

/** The book these pages accompany, with a way to buy it. */
export function BookOffer({ titleId = 'book-title' }: { titleId?: string }) {
  return (
    <div className="book-offer night">
      <div className="book-art" aria-hidden="true">
        <span className="book-pages" />
        <span className="book-spine" />
        <span className="book-cover">
          <span className="book-cover-kicker">The</span>
          <span className="book-cover-title">Mathematics of God</span>
        </span>
      </div>
      <div className="book-words">
        <p className="book-eyebrow">The book</p>
        <h2 id={titleId}>The Mathematics of God</h2>
        <p>For years many of us have felt we had to choose: trust Genesis or trust the telescope.</p>
        <p className="book-ask">
          This new book asks a different question: What if the two are measuring the same events on different clocks?
        </p>
        <p>
          The Mathematics of God walks through the big themes of Scripture (creation, eternity, prophecy, and more)
          alongside the mathematics that can illuminate them, always starting from the Bible and never asking you to
          abandon what you believe.
        </p>
        <a className="btn btn-gold book-buy" href={BOOK_URL} target="_blank" rel="noreferrer">
          Buy the book
          <span className="book-buy-where">on Amazon</span>
        </a>
      </div>
    </div>
  );
}
