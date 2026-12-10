import { ArrowRight, Database, FileStack, FlaskConical, Info, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";

import { useDocumentMutations, useStats, useSystem } from "../hooks/queries";
import { formatDate, formatDuration, truncate } from "../lib/format";
import { Badge, Button, Card, CardHeader, EmptyState, ErrorAlert, PageHeader, Spinner, Stat, StatusBadge } from "../components/ui/primitives";

export default function DashboardPage() {
  const stats = useStats();
  const system = useSystem();
  const { loadSamples } = useDocumentMutations();

  if (stats.isError) return <ErrorAlert error={stats.error} title="Cannot load workspace statistics" />;
  if (!stats.data || !system.data) return <Spinner />;

  const s = stats.data;
  const sys = system.data;
  const ready = s.documents.ready ?? 0;
  const processing = (s.documents.processing ?? 0) + (s.documents.queued ?? 0);
  const completed = s.tasks.completed ?? 0;
  const failed = s.tasks.failed ?? 0;

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Run multi-step research over your PDFs: AgentOps plans the work, retrieves evidence, runs deterministic tools, verifies every claim against its source and writes a cited report."
        actions={
          <Link to="/research">
            <Button icon={<FlaskConical className="h-4 w-4" />}>New research task</Button>
          </Link>
        }
      />

      {sys.provider.is_demo && (
        <div className="mb-6 flex gap-3 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <div>
            <p className="font-medium">Demo mode: no language model is connected.</p>
            <p className="mt-0.5">
              Retrieval, tools, contradiction checks and verification run for real. Task analysis, planning and wording use a
              deterministic engine, and reports say so. Set <code className="font-mono">LLM_PROVIDER</code> and{" "}
              <code className="font-mono">LLM_API_KEY</code> in <code className="font-mono">.env</code> to use an LLM.
            </p>
            {sys.provider.status === "demo_fallback" && <p className="mt-1 font-medium">{sys.provider.message}</p>}
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Documents ready" value={ready} hint={processing ? `${processing} processing` : `${s.documents.failed ?? 0} failed`} />
        <Stat label="Pages indexed" value={s.pages_indexed} hint={`${s.chunks_indexed} searchable chunks`} />
        <Stat label="Research completed" value={completed} hint={failed ? `${failed} failed` : "No failed runs"} />
        <Stat
          label="Average run time"
          value={formatDuration(s.avg_task_duration_ms)}
          hint={s.tool_calls ? `${s.tool_calls} tool calls · ${s.tool_failures} failed` : "No tool calls yet"}
        />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader title="Recent research" subtitle="The five latest tasks in this workspace" action={<Link className="text-xs font-medium text-brand-600 hover:underline" to="/reports">All reports</Link>} />
          {s.recent_tasks.length === 0 ? (
            ready === 0 ? (
              <EmptyState
                icon={<FileStack className="h-5 w-5" />}
                title="Start by adding documents"
                description="Upload your own PDFs, or load four fictional sample reports with planted contradictions and a prompt-injection test."
                action={
                  <Button icon={<Sparkles className="h-4 w-4" />} loading={loadSamples.isPending} onClick={() => loadSamples.mutate()}>
                    Load sample documents
                  </Button>
                }
              />
            ) : (
              <EmptyState
                title="No research yet"
                description={`${ready} document(s) are ready. Describe a research task to run the workflow.`}
                action={<Link to="/research"><Button>Open research workspace</Button></Link>}
              />
            )
          ) : (
            <ul className="divide-y divide-slate-100">
              {s.recent_tasks.map((t) => (
                <li key={t.id}>
                  <Link to={t.status === "completed" ? `/reports/${t.id}` : `/research?task=${t.id}`} className="flex items-center gap-4 px-5 py-3 hover:bg-slate-50">
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-slate-900">{truncate(t.task, 110)}</p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        {formatDate(t.created_at)} · {t.document_count} document(s) · {formatDuration(t.duration_ms)}
                        {t.is_demo && " · demo mode"}
                      </p>
                    </div>
                    <StatusBadge status={t.status} />
                    <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card>
          <CardHeader title="System status" subtitle="Live configuration of this backend" />
          <dl className="space-y-3 px-5 py-4 text-sm">
            <div>
              <dt className="text-xs text-slate-500">Reasoning engine</dt>
              <dd className="mt-0.5 font-medium text-slate-900">
                {sys.provider.is_demo ? "Deterministic demo engine" : `${sys.provider.name} · ${sys.provider.model}`}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Embeddings</dt>
              <dd className="mt-0.5 font-medium text-slate-900">{sys.embedding.id}</dd>
              <dd className="text-xs text-slate-500">{sys.embedding.description}</dd>
            </div>
            <div>
              <dt className="flex items-center gap-1 text-xs text-slate-500"><Database className="h-3 w-3" /> Vector store</dt>
              <dd className="mt-0.5 font-medium text-slate-900">{sys.vector_store.engine}</dd>
              <dd className="text-xs text-slate-500">{sys.vector_store.vectors} vectors · retrieval mode {sys.retrieval.mode}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Tools available to the agent</dt>
              <dd className="mt-1 flex flex-wrap gap-1">
                {sys.tools.map((t) => <Badge key={t.name} title={t.description}>{t.name}</Badge>)}
              </dd>
            </div>
            {sys.warnings.map((w) => (
              <p key={w} className="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900">{w}</p>
            ))}
          </dl>
        </Card>
      </div>
    </>
  );
}
