import { useState } from 'react';
import { ImagePlus, Upload as UploadIcon } from 'lucide-react';

export default function Upload({ onChoose, onDrop }) {
  const [dragging, setDragging] = useState(false);

  return (
    <div
      className={`upload-panel${dragging ? ' is-dragging' : ''}`}
      onDragOver={(event) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'copy';
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        onDrop(event.dataTransfer.files);
      }}
    >
      <div className="upload-icon"><ImagePlus size={22} aria-hidden="true" /></div>
      <p className="upload-title">Drop a photo here</p>
      <p className="upload-hint">JPG, PNG or WebP up to 10 MiB</p>
      <button className="button button-primary" type="button" onClick={onChoose}>
        <UploadIcon size={17} aria-hidden="true" /> Choose photo
      </button>
    </div>
  );
}
