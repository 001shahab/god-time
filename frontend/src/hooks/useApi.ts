import { useEffect, useState } from 'react';
import { apiGet, apiPost, buildQuery, type Params } from '../api/client';

interface ApiState<T> {
  data: T | undefined;
  error: string | null;
  loading: boolean;
}

// Answers are deterministic, so a small in-memory cache makes sliders feel instant
// when a value is visited again.
const cache = new Map<string, unknown>();
const CACHE_LIMIT = 300;

function remember(key: string, value: unknown): void {
  if (cache.size >= CACHE_LIMIT) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  cache.set(key, value);
}

interface Options {
  /** Send the parameters as a JSON body with POST instead of a query string. */
  post?: boolean;
  /** Wait this long after the last change before asking the server. */
  debounceMs?: number;
}

/**
 * Fetch JSON from the API whenever the path or parameters change.
 * The previous answer stays visible while the next one loads, so charts do not flicker.
 * Pass null as the path to skip the request.
 */
export function useApi<T>(
  path: string | null,
  params?: Params | Record<string, unknown>,
  options: Options = {},
): ApiState<T> {
  const { post = false, debounceMs = 90 } = options;
  // A POST body may hold nested values. A query string holds plain values only.
  const query = post ? '' : buildQuery(params as Params | undefined);
  const body = post ? JSON.stringify(params ?? {}) : '';
  const key = path === null ? null : `${post ? 'POST' : 'GET'} ${path}?${post ? body : query}`;

  const [state, setState] = useState<ApiState<T>>(() => ({
    data: key !== null ? (cache.get(key) as T | undefined) : undefined,
    error: null,
    loading: key !== null && !cache.has(key),
  }));

  useEffect(() => {
    if (key === null || path === null) return undefined;
    if (cache.has(key)) {
      setState({ data: cache.get(key) as T, error: null, loading: false });
      return undefined;
    }
    const controller = new AbortController();
    setState((previous) => ({ ...previous, loading: true }));
    const timer = window.setTimeout(() => {
      const request = post
        ? apiPost<T>(path, JSON.parse(body), controller.signal)
        : apiGet<T>(`${path}${query ? `?${query}` : ''}`, undefined, controller.signal);
      request
        .then((data) => {
          remember(key, data);
          setState({ data, error: null, loading: false });
        })
        .catch((error: unknown) => {
          if (error instanceof DOMException && error.name === 'AbortError') return;
          const message = error instanceof Error ? error.message : 'The request failed.';
          setState((previous) => ({ data: previous.data, error: message, loading: false }));
        });
    }, debounceMs);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [key, path, post, body, query, debounceMs]);

  return state;
}
