import { useEffect, useRef, useState } from 'react';
import { CodeXml, ImageIcon, LoaderCircle, RotateCcw, ScanSearch, Search, Upload as UploadIcon } from 'lucide-react';
import { searchChairs } from './api.js';
import Cropper, { cropPhoto, FULL_CROP } from './components/Cropper.jsx';
import ResultsGrid from './components/ResultsGrid.jsx';
import Upload from './components/Upload.jsx';

const SAMPLE_SRC = `${import.meta.env.BASE_URL}sample-chair.jpg`;
const FORMATS = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_UPLOAD_BYTES = 10 * 1024 ** 2;

export default function App() {
  const input = useRef(null);
  const photo = useRef(null);
  const cropHeading = useRef(null);
  const resultsHeading = useRef(null);
  const [source, setSource] = useState(null);
  const [crop, setCrop] = useState(FULL_CROP);
  const [ready, setReady] = useState(false);
  const [searching, setSearching] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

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
    setError('');
  }

  function chooseFile(files) {
    if (files.length === 0) return;
    if (files.length > 1) {
      setError('Choose one photo at a time.');
      return;
    }

    const file = files[0];
    if (!FORMATS.includes(file.type) && (file.type || !/\.(jpe?g|png|webp)$/i.test(file.name))) {
      setError('Choose a JPG, PNG or WebP photo.');
    } else if (file.size > MAX_UPLOAD_BYTES) {
      setError('Choose a photo up to 10 MiB.');
    } else {
      openPhoto({ name: file.name, url: URL.createObjectURL(file) });
    }
  }

  async function findMatches() {
    setSearching(true);
    setError('');
    setResult(null);
    try {
      setResult(await searchChairs(await cropPhoto(photo.current, crop)));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setSearching(false);
    }
  }

  const pickPhoto = () => input.current.click();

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
          aria-label="Choose a chair photo"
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
                <p>Drag the crop handles to frame the chair.</p>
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
                onChange={setCrop}
                imageRef={photo}
                onLoad={() => setReady(true)}
                onError={() => {
                  openPhoto(null);
                  setError('This photo could not be opened. Choose another image.');
                }}
                disabled={searching}
              />
              <div className="search-panel">
                <div className="file-row">
                  <span className="file-icon"><ImageIcon size={19} aria-hidden="true" /></span>
                  <span className="file-name" title={source.name}>{source.name}</span>
                </div>
                <button className="button button-primary" type="button" disabled={!ready || searching || !crop.width || !crop.height} onClick={findMatches}>
                  {searching ? <LoaderCircle className="spinner" size={18} aria-hidden="true" /> : <Search size={18} aria-hidden="true" />}
                  {searching ? 'Finding matches…' : 'Find matches'}
                </button>
                <button className="button button-text" type="button" onClick={() => setCrop(FULL_CROP)} disabled={searching || (crop.width === 100 && crop.height === 100)}>
                  <RotateCcw size={16} aria-hidden="true" /> Use full photo
                </button>
                <span className="sr-only" role="status">{searching ? 'Searching the chair catalogue' : ''}</span>
                {error && <p className="error-text" role="alert">{error}</p>}
              </div>
            </div>
          </section>
        ) : (
          <section className="hero" aria-labelledby="hero-title">
            <div className="hero-content">
              <h1 id="hero-title">Find that <em>chair.</em></h1>
              <p className="hero-description">Search a catalogue of chairs using a photo. Crop around the chair to get closer matches.</p>
              <Upload onChoose={pickPhoto} onDrop={chooseFile} />
              {error && <p className="error-text" role="alert">{error}</p>}
            </div>
            <figure className="sample-photo">
              <img src={SAMPLE_SRC} alt="Cognac leather lounge chair with a walnut frame" width="1100" height="1100" />
              <figcaption>
                <button className="button button-sample" type="button" onClick={() => openPhoto({ name: 'Sample chair.jpg', url: SAMPLE_SRC })}>
                  <ScanSearch size={18} aria-hidden="true" /> Try sample photo
                </button>
              </figcaption>
            </figure>
          </section>
        )}

        {result !== null && (
          <ResultsGrid matches={result.matches} shoppingQuery={result.shopping_query} headingRef={resultsHeading} />
        )}
      </main>
    </>
  );
}
