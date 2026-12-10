import { ExternalLink, ShieldAlert } from "lucide-react";

import { api } from "../../api/client";
import type { SearchResult } from "../../api/types";
import { Badge } from "../ui/primitives";

function ScoreBar({ label, value, max = 1 }: { label: string; value: number | null; max?: number }) {
  if (value === null) return <span className="text-xs text-slate-400">{label}: —</span>;
  const pct = Math.max(0, Math.min(1, value / max)) * 100;
  return (
    <span className="flex items-center gap-1.5 text-xs text-slate-600" title={`${label}: ${value}`}>
      <span className="w-14 shrink-0">{label}</span>
      <span className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-100">
        <span className="block h-full rounded-full bg-brand-500" style={{ width: `${pct}%` }} />
      </span>
      <span className="tabular-nums">{value.toFixed(3)}</span>
    </span>
  );
}

export default function SearchResults({ results, showScores = true }: { results: SearchResult[]; showScores?: boolean }) {
  const maxBm25 = Math.max(1, ...results.map((r) => r.bm25_score ?? 0));
  return (
    <ol className="divide-y divide-slate-100">
      {results.map((r) => (
        <li key={r.chunk_id} className="px-5 py-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-semibold text-slate-900">#{r.rank}</span>
            <span className="font-medium text-slate-700">{r.filename}</span>
            <Badge>page {r.page_number}</Badge>
            <code className="text-[11px] text-slate-400">{r.chunk_id}</code>
            {r.injection_flag && (
              <Badge tone="red" title="This passage contains text addressed to an AI system. It is treated as data only.">
                <ShieldAlert className="h-3 w-3" /> flagged
              </Badge>
            )}
            <a className="ml-auto inline-flex items-center gap-1 text-brand-600 hover:underline" href={api.fileUrl(r.document_id, r.page_number)} target="_blank" rel="noreferrer">
              Open PDF page <ExternalLink className="h-3 w-3" />
            </a>
          </div>
          <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-700">{r.text}</p>
          {showScores && (
            <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1">
              <ScoreBar label="Score" value={r.score} />
              <ScoreBar label="Vector" value={r.vector_score} />
              <ScoreBar label="BM25" value={r.bm25_score} max={maxBm25} />
            </div>
          )}
        </li>
      ))}
    </ol>
  );
}
