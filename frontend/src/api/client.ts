// A small typed wrapper around fetch for the Flask API.

export type ParamValue = string | number | boolean | null | undefined;
export type Params = Record<string, ParamValue>;

export class ApiRequestError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
  }
}

/** Encode parameters as a query string, skipping empty values. Keys are sorted. */
export function buildQuery(params?: Params): string {
  if (!params) return '';
  const search = new URLSearchParams();
  for (const key of Object.keys(params).sort()) {
    const value = params[key];
    if (value === null || value === undefined || value === '') continue;
    search.set(key, typeof value === 'boolean' ? (value ? '1' : '0') : String(value));
  }
  return search.toString();
}

async function parse<T>(response: Response): Promise<T> {
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const message =
      payload && typeof payload === 'object' && 'error' in payload
        ? String((payload as { error: unknown }).error)
        : `The server answered with status ${response.status}.`;
    throw new ApiRequestError(message, response.status);
  }
  return payload as T;
}

/** GET /api/<path> with query parameters. */
export async function apiGet<T>(path: string, params?: Params, signal?: AbortSignal): Promise<T> {
  const query = buildQuery(params);
  const response = await fetch(`/api${path}${query ? `?${query}` : ''}`, { signal });
  return parse<T>(response);
}

/** POST /api/<path> with a JSON body. */
export async function apiPost<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  return parse<T>(response);
}

export interface JobState<T> {
  status: 'queued' | 'running' | 'done' | 'error';
  progress: number;
  result: T | null;
  error: string | null;
}

/** Start a long simulation. Returns the job identifier. */
export async function startJob(module: string, params: unknown): Promise<string> {
  const { job_id } = await apiPost<{ job_id: string }>(`/jobs/${module}`, params);
  return job_id;
}

/** Ask for the state of a job. */
export function getJob<T>(jobId: string): Promise<JobState<T>> {
  return apiGet<JobState<T>>(`/jobs/${jobId}`);
}
