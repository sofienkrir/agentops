import { ExternalLink, FileText, Search, ShieldAlert, Sparkles, Trash2, UploadCloud, X } from "lucide-react";
import { useRef, useState, type DragEvent, type FormEvent } from "react";

import { api, ApiError } from "../api/client";
import type { DocumentInfo, SearchResponse } from "../api/types";
import SearchResults from "../components/documents/SearchResults";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  cx,
  EmptyState,
  ErrorAlert,
  PageHeader,
  Spinner,
  StatusBadge,
} from "../components/ui/primitives";
import { useDocument, useDocumentMutations, useDocuments, useSystem } from "../hooks/queries";
import { formatBytes, formatDate } from "../lib/format";

function UploadZone() {
  const { upload } = useDocumentMutations();
  const system = useSystem();
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [messages, setMessages] = useState<string[]>([]);
  const limits = system.data?.limits;

  const send = (files: File[]) => {
    if (!files.length) return;
    setMessages([]);
    upload.mutate(files, {
      onSuccess: (res) => {
        const notes = res.errors.map((e) => `${e.filename}: ${e.message}`);
        res.documents.filter((d) => d.duplicate).forEach((d) => notes.push(`${d.filename}: already in the workspace.`));
        setMessages(notes);
      },
    });
  };
  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    send(Array.from(event.dataTransfer.files));
  };

  return (
    <Card>
      <CardHeader title="Upload PDFs" subtitle={limits ? `Up to ${limits.max_files_per_upload} files, ${limits.max_upload_mb} MB and ${limits.max_pages_per_document} pages each. Text-based PDFs only (no OCR).` : undefined} />
      <div className="p-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={cx(
            "flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors",
            dragging ? "border-brand-500 bg-brand-50" : "border-slate-200 bg-slate-50",
          )}
        >
          <UploadCloud className="h-7 w-7 text-slate-400" aria-hidden />
          <p className="mt-2 text-sm text-slate-700">Drag PDF files here, or</p>
          <Button className="mt-3" variant="secondary" loading={upload.isPending} onClick={() => input.current?.click()}>
            Choose files
          </Button>
          <input
            ref={input}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            className="sr-only"
            aria-label="Choose PDF files"
            onChange={(e) => {
              send(Array.from(e.target.files ?? []));
              e.target.value = "";
            }}
          />
        </div>
        {upload.isError && <div className="mt-3"><ErrorAlert error={upload.error} title="Upload failed" /></div>}
        {messages.length > 0 && (
          <ul className="mt-3 space-y-1 rounded-md bg-amber-50 px-4 py-2 text-xs text-amber-900">
            {messages.map((m) => <li key={m}>{m}</li>)}
          </ul>
        )}
      </div>
    </Card>
  );
}

function DocumentDrawer({ id, onClose }: { id: string; onClose: () => void }) {
  const { data, isError, error } = useDocument(id);
  const { remove } = useDocumentMutations();
  const [page, setPage] = useState<number | null>(null);
  const [pageText, setPageText] = useState<string | null>(null);

  const openPage = async (n: number) => {
    setPage(n);
    setPageText(null);
    try {
      setPageText((await api.page(id, n)).text);
    } catch (e) {
      setPageText(e instanceof ApiError ? e.message : "Could not load the page.");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/30" role="dialog" aria-modal="true" aria-label="Document details" onClick={onClose}>
      <div className="flex h-full w-full max-w-xl flex-col bg-white shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <h2 className="truncate text-sm font-semibold text-slate-900">{data?.filename ?? "Document"}</h2>
          <button onClick={onClose} className="rounded p-1 text-slate-500 hover:bg-slate-100" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-5 scrollbar-thin">
          {isError && <ErrorAlert error={error} />}
          {!data && !isError && <Spinner />}
          {data && (
            <>
              <dl className="grid grid-cols-2 gap-3 text-sm">
                {[
                  ["Status", <StatusBadge key="s" status={data.status} />],
                  ["Organisation", data.entity ?? "—"],
                  ["Pages", data.page_count ?? "—"],
                  ["Chunks", data.chunk_count ?? "—"],
                  ["Words", data.word_count?.toLocaleString() ?? "—"],
                  ["Size", formatBytes(data.size_bytes)],
                  ["Title (metadata)", data.title ?? "—"],
                  ["Uploaded", formatDate(data.created_at)],
                ].map(([label, value]) => (
                  <div key={String(label)}>
                    <dt className="text-xs text-slate-500">{label}</dt>
                    <dd className="mt-0.5 text-slate-900">{value}</dd>
                  </div>
                ))}
              </dl>
              {data.error && <p className="mt-4 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900">{data.error}</p>}
              {data.injection_flags > 0 && (
                <p className="mt-4 flex gap-2 rounded-md bg-red-50 px-3 py-2 text-xs text-red-800">
                  <ShieldAlert className="h-4 w-4 shrink-0" />
                  {data.injection_flags} passage(s) contain text that addresses AI systems or gives instructions. They are kept as data and never used as findings.
                </p>
              )}
              <div className="mt-5 flex gap-2">
                <a href={api.fileUrl(data.id)} target="_blank" rel="noreferrer">
                  <Button variant="secondary" icon={<ExternalLink className="h-4 w-4" />}>Open PDF</Button>
                </a>
                <Button
                  variant="danger"
                  icon={<Trash2 className="h-4 w-4" />}
                  loading={remove.isPending}
                  onClick={() => {
                    if (window.confirm(`Remove "${data.filename}" from the workspace? Its index entries are deleted too.`)) {
                      remove.mutate(data.id, { onSuccess: onClose });
                    }
                  }}
                >
                  Remove
                </Button>
              </div>
              <h3 className="mt-6 text-xs font-semibold uppercase tracking-wide text-slate-500">Extracted pages</h3>
              <ul className="mt-2 space-y-2">
                {data.pages.map((p) => (
                  <li key={p.page_number} className="rounded-md border border-slate-200">
                    <button className="flex w-full items-start gap-3 px-3 py-2 text-left hover:bg-slate-50" onClick={() => openPage(p.page_number)}>
                      <Badge>p. {p.page_number}</Badge>
                      <span className="text-xs text-slate-600">{p.preview}…</span>
                    </button>
                    {page === p.page_number && (
                      <pre className="max-h-80 overflow-y-auto whitespace-pre-wrap border-t border-slate-100 bg-slate-50 px-3 py-2 font-sans text-xs leading-relaxed text-slate-700">
                        {pageText ?? "Loading…"}
                      </pre>
                    )}
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function DocumentSearch({ documents }: { documents: DocumentInfo[] }) {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const ready = documents.some((d) => d.status === "ready");

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (query.trim().length < 2) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await api.search(query.trim(), "hybrid", 5));
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <CardHeader title="Search indexed documents" subtitle="Hybrid search (vector + BM25). Use the Retrieval Lab for modes, filters and scores." />
      <form onSubmit={submit} className="flex gap-2 p-5 pb-3">
        <label className="sr-only" htmlFor="doc-search">Search query</label>
        <input
          id="doc-search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={ready ? "e.g. refinancing of the term loan" : "Add documents to search them"}
          disabled={!ready}
          className="flex-1 rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none disabled:bg-slate-50"
        />
        <Button type="submit" icon={<Search className="h-4 w-4" />} loading={loading} disabled={!ready || query.trim().length < 2}>
          Search
        </Button>
      </form>
      {Boolean(error) && <div className="px-5 pb-4"><ErrorAlert error={error} title="Search failed" /></div>}
      {result && (result.results.length ? <SearchResults results={result.results} showScores={false} /> : <p className="px-5 pb-5 text-sm text-slate-500">No matching passages.</p>)}
    </Card>
  );
}

export default function DocumentsPage() {
  const docs = useDocuments();
  const { loadSamples } = useDocumentMutations();
  const [selected, setSelected] = useState<string | null>(null);

  return (
    <>
      <PageHeader
        title="Document workspace"
        description="Uploaded PDFs are validated, split into page-aware chunks, embedded and indexed in a local ChromaDB collection. Page numbers are kept for every chunk so citations can point back to the source."
        actions={
          <Button variant="secondary" icon={<Sparkles className="h-4 w-4" />} loading={loadSamples.isPending} onClick={() => loadSamples.mutate()}>
            Load sample documents
          </Button>
        }
      />
      {loadSamples.isError && <div className="mb-4"><ErrorAlert error={loadSamples.error} /></div>}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="lg:col-span-1"><UploadZone /></div>
        <Card className="lg:col-span-2">
          <CardHeader title="Documents" subtitle="Click a document to inspect metadata and extracted pages" />
          {docs.isError && <div className="p-5"><ErrorAlert error={docs.error} /></div>}
          {docs.isLoading && <Spinner />}
          {docs.data && docs.data.length === 0 && (
            <EmptyState icon={<FileText className="h-5 w-5" />} title="No documents yet" description="Upload PDFs or load the fictional sample set to try the workflow." />
          )}
          {docs.data && docs.data.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-5 py-2.5 font-medium">File</th>
                    <th className="px-3 py-2.5 font-medium">Status</th>
                    <th className="px-3 py-2.5 text-right font-medium">Pages</th>
                    <th className="px-3 py-2.5 text-right font-medium">Chunks</th>
                    <th className="px-3 py-2.5 text-right font-medium">Size</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {docs.data.map((d) => (
                    <tr key={d.id} className="cursor-pointer hover:bg-slate-50" onClick={() => setSelected(d.id)}>
                      <td className="px-5 py-3">
                        <button className="text-left font-medium text-slate-900 hover:text-brand-700" onClick={() => setSelected(d.id)}>
                          {d.filename}
                        </button>
                        <div className="mt-0.5 flex flex-wrap gap-1.5 text-xs text-slate-500">
                          {d.entity && <span>{d.entity}</span>}
                          {d.is_sample && <Badge tone="violet">sample</Badge>}
                          {d.injection_flags > 0 && <Badge tone="red"><ShieldAlert className="h-3 w-3" />{d.injection_flags} flagged</Badge>}
                        </div>
                        {d.status === "failed" && d.error && <p className="mt-1 text-xs text-red-700">{d.error}</p>}
                      </td>
                      <td className="px-3 py-3"><StatusBadge status={d.status} /></td>
                      <td className="px-3 py-3 text-right tabular-nums">{d.page_count ?? "—"}</td>
                      <td className="px-3 py-3 text-right tabular-nums">{d.chunk_count ?? "—"}</td>
                      <td className="px-3 py-3 text-right tabular-nums text-slate-500">{formatBytes(d.size_bytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
      <div className="mt-6">{docs.data && <DocumentSearch documents={docs.data} />}</div>
      {selected && <DocumentDrawer id={selected} onClose={() => setSelected(null)} />}
    </>
  );
}
