const API_PREFIX = '/api';

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, options);
  } catch {
    throw new Error('Could not reach SeatSeek. Try again in a moment.');
  }

  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    const message = typeof body?.detail === 'string' ? body.detail : 'SeatSeek is unavailable. Try again in a moment.';
    throw new Error(message);
  }
  return body;
}

export function searchProducts(photo, category, { styleReference = false } = {}) {
  const body = new FormData();
  body.append('file', photo, 'product.jpg');
  const params = new URLSearchParams({ category });
  if (styleReference) params.set('style_reference', 'true');
  return request(`/search/with-shopping?${params}`, { method: 'POST', body });
}

export function submitFeedback(itemId, isGood) {
  return request('/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ item_id: itemId, is_good: isGood }),
  });
}

export function catalogueImage(path) {
  return path.startsWith(`${API_PREFIX}/`) ? path : `${API_PREFIX}${path}`;
}
