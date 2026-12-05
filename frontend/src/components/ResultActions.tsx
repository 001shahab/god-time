import type { Params } from '../api/client';
import type { CsvRow } from '../utils/csv';
import { CopyLinkButton } from './CopyLinkButton';
import { DownloadCsvButton } from './DownloadCsvButton';

interface ResultActionsProps {
  rows: CsvRow[] | undefined;
  filename: string;
  /** Every parameter of the current view, for the shareable link. */
  params: Params;
}

/** The two buttons every result carries: Download CSV and Copy link. */
export function ResultActions({ rows, filename, params }: ResultActionsProps) {
  return (
    <>
      <DownloadCsvButton rows={rows} filename={filename} />
      <CopyLinkButton params={params} />
    </>
  );
}
