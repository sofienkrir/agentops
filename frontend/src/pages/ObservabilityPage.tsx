import { ChevronDown, ChevronRight } from "lucide-react";
import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

import type { WorkflowEvent } from "../api/types";
import { EVENT_LABEL } from "../components/research/EventFeed";
import { Badge, Card, CardHeader, cx, EmptyState, ErrorAlert, PageHeader, Spinner, Stat, StatusBadge } from "../components/ui/primitives";
import { useEvents, useSystem, useTask, useTasks } from "../hooks/queries";
import { formatDuration, truncate } from "../lib/format";

const TABS = [
  ["timeline", "Timeline"],
  ["tools", "Tool calls"],
  ["retrieval", "Retrieval"],
  ["verification", "Verification"],
  ["issues", "Errors & retries"],
] as const;
type Tab = (typeof TABS)[number][0];

function JsonBlock({ data }: { data: unknown }) {
  return <pre className="mt-2 max-h-72 overflow-auto rounded bg-slate-900 p-3 font-mono text-[11px] leading-relaxed text-slate-100">{JSON.stringify(data, null, 2)}</pre>;
}

function EventRow({ event, start }: { event: WorkflowEvent; start: number }) {
  const [open, setOpen] = useState(false);
  const hasData = event.data && Object.keys(event.data).length > 0;
  const failed = event.type === "error" || event.type === "node_failed" || (event.type === "tool_call" && event.data.ok === false);
  return (
    <li className="px-5 py-2.5">
      <button className="flex w-full items-start gap-3 text-left" onClick={() => setOpen(!open)} disabled={!hasData} aria-expanded={open}>
        <span className="mt-0.5 w-4 text-slate-400">{hasData ? open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" /> : null}</span>
        <span className="w-14 shrink-0 font-mono text-[11px] tabular-nums text-slate-400">+{(event.ts - start).toFixed(2)}s</span>
        <span className="w-28 shrink-0 text-xs text-slate-500">{event.node ?? "—"}</span>
        <Badge tone={failed ? "red" : event.type === "fallback" || event.type === "warning" ? "amber" : event.type === "tool_call" ? "violet" : event.type === "retrieval" ? "blue" : "slate"}>
          {EVENT_LABEL[event.type] ?? event.type}
        </Badge>
        <span className="min-w-0 flex-1 text-sm text-slate-700">{event.message}</span>
        {event.duration_ms !== null && <span className="shrink-0 font-mono text-[11px] tabular-nums text-slate-400">{formatDuration(event.duration_ms)}</span>}
      </button>
      {open && hasData && <div className="pl-[4.75rem]"><JsonBlock data={event.data} /></div>}
    </li>
  );
}

function NodeDurations({ events }: { events: WorkflowEvent[] }) {
  const rows = events.filter((e) => e.type === "node_completed" && e.duration_ms !== null);
  const total = rows.reduce((sum, e) => sum + (e.duration_ms ?? 0), 0) || 1;
  if (!rows.length) return <p className="text-sm text-slate-500">No completed steps yet.</p>;
  return (
    <ul className="space-y-2">
      {rows.map((e) => (
        <li key={e.seq} className="grid grid-cols-[150px_1fr_70px] items-center gap-3 text-xs">
          <span className="truncate text-slate-600">{e.node}</span>
          <span className="h-2 overflow-hidden rounded-full bg-slate-100">
            <span className="block h-full rounded-full bg-brand-500" style={{ width: `${Math.max(2, ((e.duration_ms ?? 0) / total) * 100)}%` }} />
          </span>
          <span className="text-right font-mono tabular-nums text-slate-500">{formatDuration(e.duration_ms)}</span>
        </li>
      ))}
    </ul>
  );
}

export default function ObservabilityPage() {
  const [params, setParams] = useSearchParams();
  const tasks = useTasks();
  const system = useSystem();
  const taskId = params.get("task") ?? tasks.data?.[0]?.id ?? null;
  const task = useTask(taskId);
  const live = task.data ? ["queued", "running"].includes(task.data.status) : false;
  const events = useEvents(taskId, live);
  const [tab, setTab] = useState<Tab>("timeline");

  const all = useMemo(() => events.data ?? [], [events.data]);
  const counts = useMemo(() => {
    const tools = all.filter((e) => e.type === "tool_call");
    return {
      tools: tools.length,
      toolFailures: tools.filter((e) => e.data.ok === false).length,
      retrievals: all.filter((e) => e.type === "retrieval").length,
      llm: all.filter((e) => e.type === "llm_call").length,
      issues: all.filter((e) => ["error", "node_failed", "fallback", "warning"].includes(e.type) || (e.type === "tool_call" && e.data.ok === false)).length,
    };
  }, [all]);

  const filtered = all.filter((e) => {
    if (tab === "tools") return e.type === "tool_call";
    if (tab === "retrieval") return e.type === "retrieval";
    if (tab === "verification") return e.type === "verification";
    if (tab === "issues") return ["error", "node_failed", "fallback", "warning"].includes(e.type) || (e.type === "tool_call" && e.data.ok === false);
    return true;
  });
  const start = all[0]?.ts ?? 0;

  return (
    <>
      <PageHeader
        title="Workflow observability"
        description="Concise execution events for each run: step transitions, decisions, retrieval results, tool calls, verification outcomes, retries and errors. Prompts and model reasoning are not recorded."
        actions={
          tasks.data && tasks.data.length > 0 && (
            <select
              aria-label="Select a research run"
              className="max-w-md rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
              value={taskId ?? ""}
              onChange={(e) => setParams({ task: e.target.value })}
            >
              {tasks.data.map((t) => (
                <option key={t.id} value={t.id}>{t.status} · {truncate(t.task, 70)}</option>
              ))}
            </select>
          )
        }
      />
      {tasks.data && tasks.data.length === 0 && <Card><EmptyState title="No runs to inspect" description="Run a research task first." /></Card>}
      {events.isError && <ErrorAlert error={events.error} />}
      {taskId && task.data && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <Stat label="Status" value={<StatusBadge status={task.data.status} />} hint={task.data.is_demo ? "Demo mode" : task.data.provider} />
            <Stat label="Duration" value={formatDuration(task.data.duration_ms)} />
            <Stat label="Tool calls" value={counts.tools} hint={`${counts.toolFailures} failed`} />
            <Stat label="Retrieval queries" value={counts.retrievals} />
            <Stat label="LLM calls" value={counts.llm} hint={counts.llm === 0 ? "None (demo mode)" : `${counts.issues} issues`} />
          </div>
          <div className="mt-6 grid gap-6 lg:grid-cols-3">
            <Card className="lg:col-span-1">
              <CardHeader title="Time per workflow step" subtitle="From recorded step durations" />
              <div className="p-5"><NodeDurations events={all} /></div>
              {system.data && (
                <p className="border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
                  Retrieval may loop up to {system.data.workflow.max_retrieval_rounds} rounds when questions lack evidence.
                </p>
              )}
            </Card>
            <Card className="lg:col-span-2">
              <div className="flex gap-1 overflow-x-auto border-b border-slate-100 px-3 pt-2" role="tablist">
                {TABS.map(([id, label]) => (
                  <button
                    key={id}
                    role="tab"
                    aria-selected={tab === id}
                    onClick={() => setTab(id)}
                    className={cx("whitespace-nowrap border-b-2 px-3 py-2 text-sm", tab === id ? "border-brand-600 font-medium text-brand-700" : "border-transparent text-slate-500 hover:text-slate-800")}
                  >
                    {label}
                    {id === "issues" && counts.issues > 0 && <span className="ml-1.5 rounded-full bg-amber-100 px-1.5 text-xs text-amber-800">{counts.issues}</span>}
                  </button>
                ))}
              </div>
              {!events.data ? <Spinner /> : filtered.length === 0 ? (
                <p className="px-5 py-6 text-sm text-slate-500">No events of this type for this run.</p>
              ) : (
                <ol className="max-h-[640px] divide-y divide-slate-100 overflow-y-auto scrollbar-thin">
                  {filtered.map((e) => <EventRow key={e.seq} event={e} start={start} />)}
                </ol>
              )}
            </Card>
          </div>
        </>
      )}
    </>
  );
}
