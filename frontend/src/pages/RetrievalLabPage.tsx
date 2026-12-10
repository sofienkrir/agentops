import { Search } from "lucide-react";
import { useState, type FormEvent } from "react";

import { api } from "../api/client";
import type { RetrievalMode, SearchResponse } from "../api/types";
import SearchResults from "../components/documents/SearchResults";
import { Button, Card, CardHeader, EmptyState, ErrorAlert, PageHeader } from "../components/ui/primitives";
import { useDocuments, useSystem } from "../hooks/queries";

const MODES: { id: RetrievalMode; label: string; help: string }[] = [
  { id: "hybrid", label: "Hybrid", help: "Vector + BM25 fused with Reciprocal Rank Fusion (used by the agent)" },
  { id: "vector", label: "Vector", help: "Embedding similarity only (cosine)" },
  { id: "bm25", label: "BM25", help: "Keyword ranking only (baseline)" },
];

export default function RetrievalLabPage() {
  const docs = useDocuments();
  const system = useSystem();
  const [query, setQuery] = useState("refinancing risk of the term loan");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [topK, setTopK] = useState(6);
  const [filter, setFilter] = useState<string[]>([]);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const ready = (docs.data ?? []).filter((d) => d.status === "ready");

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setLoading(true);
    setError(null);
    try {
      setResult(await api.search(query.trim(), mode, topK, filter));
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <PageHeader
        title="Retrieval Lab"
        description="Test the retrieval layer on its own: the same search the agent uses, with every score and the exact passage and page it returns."
      />
      <Card>
        <form onSubmit={submit} className="grid gap-4 p-5 lg:grid-cols-[1fr_auto_auto_auto] lg:items-end">
          <div>
            <label htmlFor="q" className="text-sm font-medium text-slate-700">Query</label>
            <input id="q" value={query} onChange={(e) => setQuery(e.target.value)} className="mt-1.5 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none" />
          </div>
          <div>
            <label htmlFor="mode" className="text-sm font-medium text-slate-700">Mode</label>
            <select id="mode" value={mode} onChange={(e) => setMode(e.target.value as RetrievalMode)} className="mt-1.5 block rounded-md border border-slate-300 bg-white px-3 py-2 text-sm">
              {MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="k" className="text-sm font-medium text-slate-700">Top-k</label>
            <input id="k" type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Math.max(1, Math.min(20, Number(e.target.value))))} className="mt-1.5 block w-20 rounded-md border border-slate-300 px-3 py-2 text-sm" />
          </div>
          <Button type="submit" icon={<Search className="h-4 w-4" />} loading={loading} disabled={query.trim().length < 2 || ready.length === 0}>Search</Button>
        </form>
        <div className="border-t border-slate-100 px-5 py-3">
          <p className="text-xs text-slate-500">{MODES.find((m) => m.id === mode)?.help}. Embeddings: {system.data?.embedding.id ?? "…"}.</p>
          {ready.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label="Filter by document">
              {ready.map((d) => {
                const on = filter.includes(d.id);
                return (
                  <button key={d.id} type="button" onClick={() => setFilter(on ? filter.filter((x) => x !== d.id) : [...filter, d.id])}
                    aria-pressed={on}
                    className={on ? "rounded-full border border-brand-500 bg-brand-50 px-3 py-1 text-xs text-brand-700" : "rounded-full border border-slate-200 px-3 py-1 text-xs text-slate-600 hover:border-slate-400"}>
                    {d.filename}
                  </button>
                );
              })}
              <span className="self-center text-xs text-slate-400">{filter.length ? `${filter.length} selected` : "All documents"}</span>
            </div>
          )}
        </div>
      </Card>
      {Boolean(error) && <div className="mt-4"><ErrorAlert error={error} title="Search failed" /></div>}
      {ready.length === 0 && !docs.isLoading && <Card className="mt-6"><EmptyState title="No indexed documents" description="Add documents in the document workspace to test retrieval." /></Card>}
      {result && (
        <Card className="mt-6">
          <CardHeader title={`${result.results.length} passage(s)`} subtitle={`${result.mode} retrieval · ${result.duration_ms.toFixed(1)} ms`} />
          {result.results.length ? <SearchResults results={result.results} /> : <p className="p-5 text-sm text-slate-500">No passage matched this query.</p>}
        </Card>
      )}
    </>
  );
}
