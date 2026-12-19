import { useEffect, useRef, useState } from 'react';
import { CodeXml, ImageIcon, LoaderCircle, RotateCcw, ScanSearch, Search, Upload as UploadIcon } from 'lucide-react';
import { searchProducts } from './api.js';
import Cropper, { cropPhoto, FULL_CROP } from './components/Cropper.jsx';
import ResultsGrid from './components/ResultsGrid.jsx';
import Upload from './components/Upload.jsx';

const CATEGORIES = {
  chair: { label: 'Chairs', title: 'Chair', sampleAlt: 'Cognac leather lounge chair with a walnut frame' },
  sofa: { label: 'Sofas', title: 'Sofa', sampleAlt: 'Brown leather two-seat sofa with tapered wooden legs' },
};
const FORMATS = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_UPLOAD_BYTES = 10 * 1024 ** 2;

export default function App() {
  const input = useRef(null);
  const photo = useRef(null);
  const cropHeading = useRef(null);
  const resultsHeading = useRef(null);
  const [category, setCategory] = useState('chair');
  const [source, setSource] = useState(null);
  const [crop, setCrop] = useState(FULL_CROP);
  const [ready, setReady] = useState(false);
  const [searchTarget, setSearchTarget] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const categoryDetails = CATEGORIES[category];
  const otherCategory = category === 'chair' ? 'sofa' : 'chair';
  const sampleUrl = `${import.meta.env.BASE_URL}sample-${category}.jpg`;
  const searching = searchTarget !== null;
  const editorError = error?.inResults ? null : error?.message;

  useEffect(() => {
    if (!source) return;
    cropHeading.current?.focus();
    return () => {
      if (source.url.startsWith('blob:')) URL.revokeObjectURL(source.url);
    };
  }, [source]);

  useEffect(() => {
    if (result !== null) {
      resultsHeading.current?.focus({ preventScroll: true });
      resultsHeading.current?.scrollIntoView({ block: 'start' });
    }
  }, [result]);

  function openPhoto(next) {
    setSource(next);
    setCrop(FULL_CROP);
    setReady(false);
    setResult(null);
    setError(null);
  }

  function openSample(sampleCategory) {
    openPhoto({
      name: `Sample ${sampleCategory}.jpg`,
      url: `${import.meta.env.BASE_URL}sample-${sampleCategory}.jpg`,
      isSample: true,
    });
  }

  function changeCategory(event) {
    const next = event.target.value;
    setCategory(next);
    if (source?.isSample) {
      openSample(next);
    } else {
      setResult(null);
      setError(null);
    }
  }

  function chooseFile(files) {
    if (files.length === 0) return;
    if (files.length > 1) {
      setError({ message: 'Choose one photo at a time.' });
      return;
    }

    const file = files[0];
    if (!FORMATS.includes(file.type) && (file.type || !/\.(jpe?g|png|webp)$/i.test(file.name))) {
      setError({ message: 'Choose a JPG, PNG or WebP photo.' });
    } else if (file.size > MAX_UPLOAD_BYTES) {
      setError({ message: 'Choose a photo up to 10 MiB.' });
    } else {
      openPhoto({ name: file.name, url: URL.createObjectURL(file) });
    }
  }

  function changeCrop(next) {
    setCrop(next);
    setResult(null);
    setError(null);
  }

  async function findMatches(target, previousPhoto = null) {
    setSearchTarget(target);
    setError(null);
    if (previousPhoto === null) setResult(null);
    try {
      const searchPhoto = previousPhoto ?? await cropPhoto(photo.current, crop);
      const response = await searchProducts(searchPhoto, target, { styleReference: previousPhoto !== null });
      setCategory(target);
      setResult({ ...response, photo: searchPhoto });
    } catch (failure) {
      setError({ message: failure.message, inResults: previousPhoto !== null });
    } finally {
      setSearchTarget(null);
    }
  }

  const pickPhoto = () => input.current.click();
  const categoryPicker = (
    <label className="category-picker">
      Category
      <select value={category} onChange={changeCategory} disabled={searching}>
        {Object.entries(CATEGORIES).map(([value, details]) => (
          <option key={value} value={value}>{details.label}</option>
        ))}
      </select>
    </label>
  );

  return (
    <>
      <header className="site-header">
        <div className="shell header-inner">
          <a className="wordmark" href="/" aria-label="SeatSeek home">
            <span className="brand-icon"><ScanSearch size={20} strokeWidth={2.1} aria-hidden="true" /></span>
            SeatSeek<span>.</span>
          </a>
          <a className="repo-link" href="https://github.com/kartikeya-93/SeatSeek">
            <CodeXml size={17} strokeWidth={1.8} aria-hidden="true" /> GitHub
          </a>
        </div>
      </header>

      <main className="shell main-content">
        <input
          ref={input}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          aria-label="Choose a product photo"
          hidden
          onChange={(event) => {
            chooseFile(event.currentTarget.files);
            event.currentTarget.value = '';
          }}
        />

        {source ? (
          <section className="workspace" aria-labelledby="crop-title">
            <div className="workspace-heading">
              <div>
                <h1 id="crop-title" ref={cropHeading} tabIndex={-1}>Crop your photo</h1>
                <p>Drag the crop handles to frame the furniture in your photo.</p>
              </div>
              <button type="button" className="button button-secondary" onClick={pickPhoto} disabled={searching}>
                <UploadIcon size={17} aria-hidden="true" /> Change photo
              </button>
            </div>
            <div className="editor-grid">
              <Cropper
                key={source.url}
                source={source.url}
                crop={crop}
                onChange={changeCrop}
                imageRef={photo}
                onLoad={() => setReady(true)}
                onError={() => {
                  openPhoto(null);
                  setError({ message: 'This photo could not be opened. Choose another image.' });
                }}
                disabled={searching}
              />
              <div className="search-panel">
                <div className="file-row">
                  <span className="file-icon"><ImageIcon size={19} aria-hidden="true" /></span>
                  <span className="file-name" title={source.name}>{source.name}</span>
                </div>
                {categoryPicker}
                <button className="button button-primary" type="button" disabled={!ready || searching || !crop.width || !crop.height} onClick={() => findMatches(category)}>
                  {searching ? <LoaderCircle className="spinner" size={18} aria-hidden="true" /> : <Search size={18} aria-hidden="true" />}
                  {searching ? 'Finding matches…' : 'Find matches'}
                </button>
                <button className="button button-text" type="button" onClick={() => changeCrop(FULL_CROP)} disabled={searching || (crop.width === 100 && crop.height === 100)}>
                  <RotateCcw size={16} aria-hidden="true" /> Use full photo
                </button>
                <span className="sr-only" role="status">{searching ? `Searching for ${CATEGORIES[searchTarget].label.toLowerCase()}` : ''}</span>
                {editorError && <p className="error-text" role="alert">{editorError}</p>}
              </div>
            </div>
          </section>
        ) : (
          <section className="hero" aria-labelledby="hero-title">
            <div className="hero-content">
              <h1 id="hero-title">Find that <em>{category}.</em></h1>
              <p className="hero-description">Use a photo to find similar {categoryDetails.label.toLowerCase()} and compare shopping options.</p>
              {categoryPicker}
              <Upload onChoose={pickPhoto} onDrop={chooseFile} />
              {editorError && <p className="error-text" role="alert">{editorError}</p>}
            </div>
            <figure className="sample-photo">
              <img src={sampleUrl} alt={categoryDetails.sampleAlt} width="1100" height="1100" />
              <figcaption>
                <button className="button button-sample" type="button" onClick={() => openSample(category)}>
                  <ScanSearch size={18} aria-hidden="true" /> Try sample photo
                </button>
              </figcaption>
            </figure>
          </section>
        )}

        {result !== null && (
          <ResultsGrid
            key={category}
            matches={result.matches}
            shoppingQuery={result.shopping_query}
            styleRanked={result.style_ranked === true}
            category={categoryDetails}
            otherCategory={CATEGORIES[otherCategory].label.toLowerCase()}
            onSearchOther={() => findMatches(otherCategory, result.photo)}
            searching={searching}
            error={error?.inResults ? error.message : null}
            headingRef={resultsHeading}
          />
        )}
        <footer className="photo-credits">
          <a href="https://github.com/kartikeya-93/SeatSeek/blob/main/demo/photo-credits.md">Demo photo credits</a>
        </footer>
      </main>
    </>
  );
}
