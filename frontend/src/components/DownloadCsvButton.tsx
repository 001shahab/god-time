import { downloadText, toCsv, type CsvRow } from '../utils/csv';

interface DownloadCsvButtonProps {
  /** The rows to save. Each row is a plain object. */
  rows: CsvRow[] | undefined;
  filename: string;
  columns?: string[];
  label?: string;
}

/** Saves the data behind a result as a CSV file. */
export function DownloadCsvButton({ rows, filename, columns, label = 'Download CSV' }: DownloadCsvButtonProps) {
  const empty = !rows || rows.length === 0;
  return (
    <button
      type="button"
      className="btn btn-small"
      disabled={empty}
      onClick={() => {
        if (!empty) downloadText(filename, toCsv(rows, columns));
      }}
    >
      {label}
    </button>
  );
}
