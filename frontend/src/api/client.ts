// Thin typed wrapper around fetch for the AgentOps REST API.
//
// In development the Vite dev server proxies /api to http://127.0.0.1:8000, so the
// base URL is empty. For a separately hosted backend set VITE_API_BASE_URL.

import type {
  DocumentDetail,
  DocumentInfo,
  PageText,
  Report,
  ResearchTask,
  RetrievalMode,
  SearchResponse,
  Stats,
  SystemInfo,
  UploadResponse,
  WorkflowEvent,
} from "./types";

export const API_BASE = `${import.meta.env.VITE_API_BASE_URL ?? ""}/api/v1`;

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code: string,
    public details: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(
      "Cannot reach the AgentOps backend. Is it running on http://127.0.0.1:8000?",
      0,
      "network_error",
    );
  }
  if (response.status === 204) return undefined as T;
  const isJson = response.headers.get("content-type")?.includes("application/json");
  const body = isJson ? await response.json().catch(() => null) : await response.text();
  if (!response.ok) {
    const error = isJson && body && typeof body === "object" ? (body as { error?: Record<string, unknown> }).error : null;
    throw new ApiError(
      (error?.message as string) ?? `Request failed with HTTP ${response.status}.`,
      response.status,
      (error?.code as string) ?? "http_error",
      (error?.details as Record<string, unknown>) ?? {},
    );
  }
  return body as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<{ status: string; demo_mode: boolean }>("/health"),
  system: () => request<SystemInfo>("/system"),
  stats: () => request<Stats>("/stats"),

  documents: () => request<DocumentInfo[]>("/documents"),
  document: (id: string) => request<DocumentDetail>(`/documents/${id}`),
  page: (id: string, page: number) => request<PageText>(`/documents/${id}/pages/${page}`),
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: "DELETE" }),
  loadSamples: () => request<UploadResponse>("/documents/samples", { method: "POST" }),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    return request<UploadResponse>("/documents", { method: "POST", body: form });
  },
  fileUrl: (id: string, page?: number) => `${API_BASE}/documents/${id}/file${page ? `#page=${page}` : ""}`,

  search: (query: string, mode: RetrievalMode, topK: number, documentIds?: string[]) =>
    request<SearchResponse>("/search", json({ query, mode, top_k: topK, document_ids: documentIds?.length ? documentIds : null })),

  startResearch: (task: string, documentIds: string[]) =>
    request<ResearchTask>("/research", json({ task, document_ids: documentIds })),
  tasks: () => request<ResearchTask[]>("/research"),
  task: (id: string) => request<ResearchTask>(`/research/${id}`),
  report: (id: string) => request<Report>(`/research/${id}/report`),
  reportMarkdownUrl: (id: string) => `${API_BASE}/research/${id}/report.md`,
  events: (id: string, after = 0) => request<WorkflowEvent[]>(`/research/${id}/events?after=${after}`),
};
