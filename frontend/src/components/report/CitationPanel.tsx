import { ExternalLink, X } from "lucide-react";
import { useEffect, useState } from "react";

import { api } from "../../api/client";
import type { Citation, Evidence } from "../../api/types";
import { Badge } from "../ui/primitives";

function highlight(text: string, quote: string) {
  const needle = quote.replace(/…$/, "").slice(0, 120);
  const index = needle ? text.indexOf(needle) : -1;
  if (index < 0) return text;
  return (
    <>
      {text.slice(0, index)}
      <mark className="rounded bg-amber-100 px-0.5 text-slate-900">{text.slice(index, index + quote.replace(/…$/, "").length)}</mark>
      {text.slice(index + quote.replace(/…$/, "").length)}
    </>
  );
}

export default function CitationPanel({ citation, evidence, onClose }: { citation: Citation; evidence?: Evidence; onClose: () => void }) {
  const [pageText, setPageText] = useState<string | null>(null);
  const [showPage, setShowPage] = useState(false);

  useEffect(() => {
    setShowPage(false);
    setPageText(null);
  }, [citation.chunk_id]);

  const loadPage = async () => {
    setShowPage(true);
    if (pageText === null) {
      try {
        setPageText((await api.page(citation.document_id, citation.page_number)).text);
      } catch {
        setPageText("The page could not be loaded (the document may have been removed).");
      }
    }
  };
  const passage = evidence?.text ?? citation.quote;

  return (
    <aside className="fixed inset-y-0 right-0 z-50 flex w-full max-w-lg flex-col border-l border-slate-200 bg-white shadow-xl" aria-label="Citation source">
      <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-5 py-4">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Source for [{citation.evidence_id}]</p>
          <p className="mt-0.5 text-sm font-semibold text-slate-900">{citation.filename}</p>
          <div className="mt-1 flex flex-wrap gap-1.5">
            <Badge>page {citation.page_number}</Badge>
            <Badge>chunk {citation.chunk_id}</Badge>
            {evidence?.injection_flag && <Badge tone="red">contains flagged text</Badge>}
          </div>
        </div>
        <button onClick={onClose} className="rounded p-1 text-slate-500 hover:bg-slate-100" aria-label="Close source panel">
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-5 scrollbar-thin">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Retrieved passage</h3>
        <p className="mt-2 whitespace-pre-line rounded-md bg-slate-50 p-3 text-sm leading-relaxed text-slate-700">{highlight(passage, citation.quote)}</p>
        <p className="mt-2 text-xs text-slate-500">The highlighted sentence is the closest match to the claim. This exact passage was retrieved during the run; citations can only point to retrieved passages.</p>
        <div className="mt-4 flex flex-wrap gap-2">
          <button onClick={loadPage} className="text-sm font-medium text-brand-600 hover:underline">Show full page text</button>
          <a href={api.fileUrl(citation.document_id, citation.page_number)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-sm font-medium text-brand-600 hover:underline">
            Open the PDF at page {citation.page_number} <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
        {showPage && (
          <pre className="mt-3 whitespace-pre-wrap rounded-md border border-slate-200 p-3 font-sans text-xs leading-relaxed text-slate-700">{pageText ?? "Loading…"}</pre>
        )}
      </div>
    </aside>
  );
}
