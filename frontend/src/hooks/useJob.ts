import { useCallback, useEffect, useRef, useState } from 'react';
import { getJob, startJob } from '../api/client';

export interface JobHook<T> {
  status: 'idle' | 'running' | 'done' | 'error';
  progress: number;
  result: T | undefined;
  error: string | null;
  run: (params: unknown) => void;
}

const POLL_MS = 250;

/**
 * Run a long simulation as a server job and follow its progress.
 * The last result stays visible while a new run is in progress.
 */
export function useJob<T>(module: string): JobHook<T> {
  const [status, setStatus] = useState<JobHook<T>['status']>('idle');
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<T | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  // Each run gets a ticket. Answers from an older run are ignored.
  const ticket = useRef(0);

  useEffect(() => {
    return () => {
      ticket.current += 1;
    };
  }, []);

  const run = useCallback(
    (params: unknown) => {
      const mine = ++ticket.current;
      setStatus('running');
      setProgress(0);
      setError(null);

      const fail = (reason: unknown) => {
        if (mine !== ticket.current) return;
        setError(reason instanceof Error ? reason.message : 'The simulation failed.');
        setStatus('error');
      };

      const poll = (jobId: string) => {
        getJob<T>(jobId)
          .then((job) => {
            if (mine !== ticket.current) return;
            setProgress(job.progress);
            if (job.status === 'done' && job.result !== null) {
              setResult(job.result);
              setStatus('done');
            } else if (job.status === 'error') {
              fail(new Error(job.error ?? 'The simulation failed.'));
            } else {
              window.setTimeout(() => poll(jobId), POLL_MS);
            }
          })
          .catch(fail);
      };

      startJob(module, params).then(poll).catch(fail);
    },
    [module],
  );

  return { status, progress, result, error, run };
}
