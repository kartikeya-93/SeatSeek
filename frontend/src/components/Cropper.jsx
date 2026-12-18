import ReactCrop from 'react-image-crop';

export const FULL_CROP = { unit: '%', x: 0, y: 0, width: 100, height: 100 };

export function cropPhoto(image, crop) {
  const { naturalWidth, naturalHeight } = image;
  const left = Math.round(naturalWidth * crop.x / 100);
  const top = Math.round(naturalHeight * crop.y / 100);
  const width = Math.min(naturalWidth - left, Math.round(naturalWidth * crop.width / 100));
  const height = Math.min(naturalHeight - top, Math.round(naturalHeight * crop.height / 100));
  if (width < 1 || height < 1) throw new Error('Select an area of the photo to search.');

  const scale = Math.min(1, 1280 / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext('2d', { alpha: false });
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, left, top, width, height, 0, 0, canvas.width, canvas.height);

  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('The browser could not prepare this photo.'));
    }, 'image/jpeg', 0.92);
  });
}

export default function Cropper({ source, crop, onChange, imageRef, onLoad, onError, disabled }) {
  return (
    <div className="crop-stage">
      <ReactCrop
        crop={crop}
        onChange={(_, percentCrop) => onChange(percentCrop)}
        minWidth={24}
        minHeight={24}
        keepSelection
        ruleOfThirds
        disabled={disabled}
      >
        <img ref={imageRef} src={source} alt="Photo to crop for furniture search" onLoad={onLoad} onError={onError} />
      </ReactCrop>
    </div>
  );
}
