import { useState } from 'react';
import { buildQuery, type Params } from '../api/client';

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to the older method
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  area.remove();
  return ok;
}

/** Build a link to the current page that encodes every parameter. */
export function shareUrl(params: Params): string {
  const query = buildQuery(params);
  return `${window.location.origin}${window.location.pathname}${query ? `?${query}` : ''}`;
}

/** Copies a link that reproduces the current view, with all parameters in the URL. */
export function CopyLinkButton({ params }: { params: Params }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle');
  return (
    <button
      type="button"
      className="btn btn-small"
      onClick={async () => {
        const ok = await copyText(shareUrl(params));
        setState(ok ? 'copied' : 'failed');
        window.setTimeout(() => setState('idle'), 1800);
      }}
    >
      <span aria-live="polite">
        {state === 'copied' ? 'Link copied' : state === 'failed' ? 'Copy failed' : 'Copy link'}
      </span>
    </button>
  );
}
