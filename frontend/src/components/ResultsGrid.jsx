import { useRef, useState } from 'react';
import { ArrowRight, ArrowUpRight, Check, ImageOff, LoaderCircle, ShoppingBag, ThumbsDown, ThumbsUp } from 'lucide-react';
import { catalogueImage, submitFeedback } from '../api.js';

function ShoppingSearch({ query, onQueryChange, inputRef, title }) {
  const canSearch = Boolean(query.trim());

  return (
    <div className="shopping-search">
      <label htmlFor="shopping-query">Shop for this style</label>
      <input
        id="shopping-query"
        ref={inputRef}
        form="google-shopping-search"
        name="q"
        type="search"
        value={query}
        onChange={(event) => onQueryChange(event.target.value)}
        placeholder={`Describe the ${title.toLowerCase()}`}
        required
        maxLength={120}
      />
      <div className="shopping-search-controls">
        <form id="google-shopping-search" action="https://www.google.com/shopping" method="get" target="_blank" rel="noopener noreferrer">
          <input type="hidden" name="gl" value="in" />
          <input type="hidden" name="hl" value="en" />
          <button className="button button-primary" type="submit" disabled={!canSearch}>
            Compare on Google Shopping <ArrowUpRight size={17} aria-hidden="true" />
            <span className="sr-only"> (opens in a new tab)</span>
          </button>
        </form>
        <form action="https://www.amazon.in/s" method="get" target="_blank" rel="noopener noreferrer">
          <input type="hidden" name="k" value={query} />
          <button className="button button-secondary" type="submit" disabled={!canSearch}>
            Search on Amazon <ArrowUpRight size={17} aria-hidden="true" />
            <span className="sr-only"> (opens in a new tab)</span>
          </button>
        </form>
      </div>
    </div>
  );
}

function ResultCard({ match, title, showScore, styleReasons, onShopMatch }) {
  const [imageUnavailable, setImageUnavailable] = useState(false);
  const [vote, setVote] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const matchTitle = match.title?.trim();
  const name = matchTitle || `${title} ${match.product_id}`;

  async function voteForResult(isGood) {
    setPending(true);
    setError('');
    try {
      await submitFeedback(match.id, isGood);
      setVote(isGood);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return (
    <li className="result-card">
      <div className="result-photo">
        {imageUnavailable ? (
          <span className="image-unavailable"><ImageOff size={22} aria-hidden="true" /> Photo unavailable</span>
        ) : (
          <img
            src={catalogueImage(match.image_url)}
            alt={name}
            loading="lazy"
            onError={() => setImageUnavailable(true)}
          />
        )}
      </div>
      <div className="result-details">
        <div className="result-caption">
          <h3>{name}</h3>
          {showScore && <span className="score" title="Cosine similarity">{match.similarity.toFixed(3)}</span>}
        </div>
        {!!styleReasons?.length && <p className="style-reasons">{styleReasons.join(' · ')}</p>}
        <div className="result-card-actions">
          {matchTitle && (
            <button
              type="button"
              className="button button-secondary shop-match"
              onClick={() => onShopMatch(matchTitle)}
            >
              <ShoppingBag size={16} aria-hidden="true" />
              Shop this match<span className="sr-only"> — {matchTitle}</span>
            </button>
          )}
          <div className="feedback-buttons" role="group" aria-label={`Feedback for ${name}`}>
            <button type="button" aria-pressed={vote === true} disabled={pending || vote !== null} onClick={() => voteForResult(true)}>
              {vote === true ? <Check size={15} aria-hidden="true" /> : <ThumbsUp size={15} aria-hidden="true" />}
              Good match
            </button>
            <button type="button" aria-pressed={vote === false} disabled={pending || vote !== null} onClick={() => voteForResult(false)}>
              {vote === false ? <Check size={15} aria-hidden="true" /> : <ThumbsDown size={15} aria-hidden="true" />}
              Bad match
            </button>
          </div>
        </div>
        {error && <p className="error-text" role="alert">{error}</p>}
        <span className="sr-only" role="status">{pending ? 'Saving feedback' : vote !== null ? 'Feedback saved' : ''}</span>
      </div>
    </li>
  );
}

export default function ResultsGrid({ matches, shoppingQuery, styleRanked, category, otherCategory, onSearchOther, searching, searchingOther, error, headingRef }) {
  const [query, setQuery] = useState(shoppingQuery ?? '');
  const shoppingInput = useRef(null);
  const rankingLabel = styleRanked ? 'Ranked by shared style and visual similarity' : 'Ranked by visual similarity';
  const hasDetailedMatch = matches.slice(0, 3).some(match => match.style_reasons?.length >= 2);

  function shopMatch(title) {
    setQuery(title);
    shoppingInput.current?.focus({ preventScroll: true });
    shoppingInput.current?.scrollIntoView({ block: 'center' });
  }

  return (
    <section className="results" aria-labelledby="results-title">
      <div className="results-heading">
        <div>
          <h2 id="results-title" ref={headingRef} tabIndex={-1}>Similar {category.label.toLowerCase()}</h2>
          <p>{matches.length ? rankingLabel : `No ${category.label.toLowerCase()} in this catalogue.`}</p>
        </div>
        <div className="results-actions">
          {!!matches.length && <span className="result-count">{matches.length} {matches.length === 1 ? 'result' : 'results'}</span>}
          <button className="button button-secondary" type="button" onClick={onSearchOther} disabled={searching}>
            {searchingOther ? `Finding ${otherCategory}…` : `Find ${otherCategory} in this style`}
            {searchingOther ? <LoaderCircle className="spinner" size={17} aria-hidden="true" /> : <ArrowRight size={17} aria-hidden="true" />}
          </button>
        </div>
      </div>
      {error && <p className="error-text results-error" role="alert">{error}</p>}
      {styleRanked && matches.length > 0 && !hasDetailedMatch && (
        <p className="catalogue-note">These are the closest examples in the demo catalog. Try a shopping search for more options.</p>
      )}
      <ShoppingSearch query={query} onQueryChange={setQuery} inputRef={shoppingInput} title={category.title} />
      {!!matches.length && (
        <ul className="results-grid">
          {matches.map((match, index) => (
            <ResultCard
              key={match.id}
              match={match}
              title={category.title}
              showScore={!styleRanked}
              styleReasons={styleRanked && index < 3 ? match.style_reasons : null}
              onShopMatch={shopMatch}
            />
          ))}
        </ul>
      )}
    </section>
  );
}
