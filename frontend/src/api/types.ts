// Types mirroring the FastAPI responses (see backend/app/schemas and /docs).

export type DocumentStatus = "queued" | "processing" | "ready" | "failed";

export interface DocumentInfo {
  id: string;
  filename: string;
  status: DocumentStatus;
  error: string | null;
  size_bytes: number;
  page_count: number | null;
  chunk_count: number | null;
  word_count: number | null;
  title: string | null;
  author: string | null;
  entity: string | null;
  injection_flags: number;
  is_sample: boolean;
  embedding_id: string | null;
  created_at: number;
  processed_at: number | null;
  duplicate?: boolean | null;
}

export interface DocumentDetail extends DocumentInfo {
  pages: { page_number: number; char_count: number; preview: string }[];
}

export interface UploadResponse {
  documents: DocumentInfo[];
  errors: { filename: string; code: string; message: string }[];
}

export interface PageText {
  document_id: string;
  page_number: number;
  page_count: number | null;
  text: string;
  chunks: { id: string; chunk_index: number; text: string; injection_flag: number }[];
}

export type RetrievalMode = "hybrid" | "vector" | "bm25";

export interface SearchResult {
  rank: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  text: string;
  score: number;
  vector_score: number | null;
  bm25_score: number | null;
  injection_flag: boolean;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  embedding: string;
  duration_ms: number;
  results: SearchResult[];
}

export interface WorkflowStep {
  id: string;
  label: string;
  description: string;
  status?: "pending" | "running" | "completed" | "failed";
  runs?: number;
}

export interface ProviderInfo {
  name: string;
  model: string | null;
  is_demo: boolean;
  base_url: string | null;
  status: "ready" | "demo" | "demo_fallback";
  message: string;
}

export interface SystemInfo {
  app: { name: string; version: string; environment: string };
  provider: ProviderInfo;
  embedding: { id: string; provider: string; is_semantic: boolean; description: string; dimensions: number };
  vector_store: { engine: string; collection: string; vectors: number };
  retrieval: { mode: RetrievalMode; top_k: number; chunk_size_chars: number; chunk_overlap_chars: number };
  limits: { max_upload_mb: number; max_files_per_upload: number; max_pages_per_document: number };
  workflow: { steps: WorkflowStep[]; max_retrieval_rounds: number; max_sub_questions: number };
  tools: { name: string; description: string }[];
  warnings: string[];
}

export interface TaskSummary {
  id: string;
  task: string;
  status: "queued" | "running" | "completed" | "failed";
  created_at: number;
  duration_ms: number | null;
  is_demo: boolean;
  document_count: number;
}

export interface Stats {
  documents: Partial<Record<DocumentStatus, number>>;
  tasks: Partial<Record<TaskSummary["status"], number>>;
  pages_indexed: number;
  chunks_indexed: number;
  avg_task_duration_ms: number | null;
  max_task_duration_ms: number | null;
  tool_calls: number;
  tool_failures: number;
  recent_tasks: TaskSummary[];
}

export interface ResearchTask {
  id: string;
  task: string;
  document_ids: string[];
  status: TaskSummary["status"];
  current_step: string | null;
  provider: string;
  is_demo: boolean;
  error: string | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  duration_ms: number | null;
  steps: WorkflowStep[];
  progress: number;
  last_message: string | null;
  has_report: boolean;
  summary?: { findings: number; contradictions: number; verified: number; title: string } | null;
}

export interface WorkflowEvent {
  task_id: string;
  seq: number;
  ts: number;
  node: string | null;
  type: string;
  message: string;
  data: Record<string, unknown>;
  duration_ms: number | null;
}

export interface Citation {
  evidence_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_id: string;
  quote: string;
}

export type FindingStatus = "verified" | "partially_supported" | "unsupported";

export interface Finding {
  id: string;
  question_id: string | null;
  category: string;
  kind: "fact" | "analysis" | "interpretation";
  statement: string;
  evidence_ids: string[];
  tool_result_ids: string[];
  status: FindingStatus;
  support_score: number;
  issues: string[];
  citations: Citation[];
}

export interface Evidence {
  id: string;
  question_ids: string[];
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  text: string;
  score: number;
  injection_flag: boolean;
}

export interface ContradictionValue {
  document_id: string;
  filename: string;
  value: number;
  page_number: number;
  evidence_id: string;
  sentence: string;
}

export interface Contradiction {
  metric: string;
  metric_label: string;
  entity: string;
  period: string;
  unit: string;
  relative_difference_pct: number;
  values: ContradictionValue[];
  tool_result_id: string;
}

export interface Comparison {
  metric: string;
  metric_label: string;
  tool_result_id: string;
  by_document: {
    document_id: string;
    filename: string;
    entity: string | null;
    values: { value: number; unit: string; period: string | null; evidence_id: string; page_number: number }[];
    hidden_values?: number;
  }[];
  documents_without_value: string[];
}

export interface Report {
  task_id: string;
  task: string;
  title: string;
  created_at: number;
  duration_ms?: number;
  provider: ProviderInfo;
  embedding: { id: string; is_semantic: boolean; description: string };
  documents: { id: string; filename: string; pages: number | null; entity: string | null }[];
  analysis: { objective: string; focus_areas: string[]; metrics_of_interest: string[] };
  questions: { id: string; question: string; category: string }[];
  executive_summary: string;
  main_findings: Finding[];
  risks: Finding[];
  comparisons: Comparison[];
  contradictions: Contradiction[];
  missing_information: string[];
  limitations: string[];
  conclusion: string;
  evidence: Evidence[];
  rejected_claims: Finding[];
  verification: {
    total_findings: number;
    verified: number;
    partially_supported: number;
    unsupported: number;
    citation_coverage: number | null;
    evidence_support_rate: number | null;
    invalid_citations_removed: number;
    flagged_sources_cited: number;
  };
  quality: {
    sections_present: number;
    sections_required: number;
    completeness: number;
    findings_reported: number;
    findings_with_citation: number;
    citation_coverage: number | null;
  };
  retrieval: { rounds: number; evidence_collected: number; flagged_passages: number };
}
