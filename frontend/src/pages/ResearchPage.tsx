import { Activity, FileText, Play, ScrollText } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api } from "../api/client";
import EventFeed from "../components/research/EventFeed";
import WorkflowStepper from "../components/research/WorkflowStepper";
import { Button, Card, CardHeader, EmptyState, ErrorAlert, PageHeader, Spinner, StatusBadge } from "../components/ui/primitives";
import { useDocuments, useEvents, useSystem, useTask } from "../hooks/queries";
import { formatDuration } from "../lib/format";
import { useQueryClient } from "@tanstack/react-query";

const EXAMPLES = [
  "Analyze these reports, identify the main financial risks, compare their findings, identify contradictions, and generate a professional report with citations.",
  "Compare the revenue, net debt and leverage reported for Kestrel Freight Group across the documents and flag any inconsistencies.",
  "What operational and cyber risks are described, and what did the company do in response?",
];

export default function ResearchPage() {
  const [params, setParams] = useSearchParams();
  const taskId = params.get("task");
  const docs = useDocuments();
  const system = useSystem();
  const client = useQueryClient();
  const [task, setTask] = useState(EXAMPLES[0]);
  const [selected, setSelected] = useState<string[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);

  const ready = useMemo(() => (docs.data ?? []).filter((d) => d.status === "ready"), [docs.data]);
  useEffect(() => {
    // Select all ready documents by default the first time they load.
    if (selected.length === 0 && ready.length) setSelected(ready.map((d) => d.id));
  }, [ready, selected.length]);

  const run = useTask(taskId);
  const live = run.data ? ["queued", "running"].includes(run.data.status) : false;
  const events = useEvents(taskId, live || !run.data);

  const start = async () => {
    setError(null);
    setStarting(true);
    try {
      const created = await api.startResearch(task.trim(), selected);
      client.invalidateQueries({ queryKey: ["tasks"] });
      setParams({ task: created.id });
    } catch (e) {
      setError(e);
    } finally {
      setStarting(false);
    }
  };

  const toggle = (id: string) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));
  const steps = run.data?.steps ?? system.data?.workflow.steps ?? [];

  return (
    <>
      <PageHeader
        title="Research workspace"
        description="Describe what you want to know. The agent plans research questions, retrieves evidence, runs tools, verifies claims and writes a cited report."
      />
      <div className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader title="Research task" />
          <div className="space-y-5 p-5">
            <div>
              <label htmlFor="task" className="text-sm font-medium text-slate-700">What should the agent research?</label>
              <textarea
                id="task"
                rows={4}
                value={task}
                maxLength={2000}
                onChange={(e) => setTask(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-slate-300 px-3 py-2 text-sm leading-relaxed focus:border-brand-500 focus:outline-none"
              />
              <div className="mt-2 flex flex-wrap gap-2">
                {EXAMPLES.map((example, i) => (
                  <button key={example} onClick={() => setTask(example)} className="rounded-full border border-slate-200 px-3 py-1 text-xs text-slate-600 hover:border-brand-500 hover:text-brand-700">
                    Example {i + 1}
                  </button>
                ))}
              </div>
            </div>
            <fieldset>
              <legend className="flex w-full items-center justify-between text-sm font-medium text-slate-700">
                <span>Documents ({selected.length} of {ready.length} selected)</span>
                {ready.length > 0 && (
                  <button type="button" className="text-xs font-normal text-brand-600 hover:underline" onClick={() => setSelected(selected.length === ready.length ? [] : ready.map((d) => d.id))}>
                    {selected.length === ready.length ? "Clear" : "Select all"}
                  </button>
                )}
              </legend>
              {docs.isLoading && <Spinner />}
              {!docs.isLoading && ready.length === 0 && (
                <EmptyState icon={<FileText className="h-5 w-5" />} title="No ready documents" description="Add PDFs in the document workspace first." action={<Link to="/documents"><Button variant="secondary">Go to documents</Button></Link>} />
              )}
              <ul className="mt-2 grid gap-2 sm:grid-cols-2">
                {ready.map((d) => (
                  <li key={d.id}>
                    <label className="flex cursor-pointer items-start gap-2.5 rounded-md border border-slate-200 px-3 py-2 hover:bg-slate-50">
                      <input type="checkbox" className="mt-0.5 accent-brand-600" checked={selected.includes(d.id)} onChange={() => toggle(d.id)} />
                      <span className="min-w-0">
                        <span className="block truncate text-sm text-slate-900">{d.filename}</span>
                        <span className="text-xs text-slate-500">{d.page_count} pages{d.entity ? ` · ${d.entity}` : ""}</span>
                      </span>
                    </label>
                  </li>
                ))}
              </ul>
            </fieldset>
            {Boolean(error) && <ErrorAlert error={error} title="Could not start the research task" />}
            <div className="flex items-center gap-3">
              <Button icon={<Play className="h-4 w-4" />} loading={starting || live} disabled={task.trim().length < 10 || !selected.length} onClick={start}>
                {live ? "Running…" : "Run research"}
              </Button>
              {system.data?.provider.is_demo && <span className="text-xs text-amber-700">Demo mode: deterministic engine, no LLM.</span>}
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader
            title="Workflow"
            subtitle={run.data ? `Run ${run.data.id}` : "LangGraph steps, in order"}
            action={run.data && <StatusBadge status={run.data.status} />}
          />
          <div className="p-5">
            {run.data && (
              <div className="mb-4">
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-100" role="progressbar" aria-valuenow={Math.round(run.data.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                  <div className="h-full rounded-full bg-brand-600 transition-all" style={{ width: `${run.data.progress * 100}%` }} />
                </div>
                <p className="mt-1.5 text-xs text-slate-500">{run.data.last_message}</p>
              </div>
            )}
            <WorkflowStepper steps={steps} />
            {run.data?.status === "failed" && <ErrorAlert error={run.data.error ?? "Unknown error"} title="The research run failed" />}
            {run.data?.status === "completed" && (
              <div className="mt-2 flex flex-wrap gap-2">
                <Link to={`/reports/${run.data.id}`}><Button icon={<ScrollText className="h-4 w-4" />}>Open report</Button></Link>
                <Link to={`/observability?task=${run.data.id}`}><Button variant="secondary" icon={<Activity className="h-4 w-4" />}>Inspect execution</Button></Link>
                <span className="self-center text-xs text-slate-500">Finished in {formatDuration(run.data.duration_ms)}</span>
              </div>
            )}
          </div>
        </Card>
      </div>

      {taskId && (
        <Card className="mt-6">
          <CardHeader title="Live activity" subtitle="Decisions, retrieval, tool calls and verification, as they happen" />
          <div className="p-5">{events.data ? <EventFeed events={events.data} /> : <Spinner />}</div>
        </Card>
      )}
    </>
  );
}
