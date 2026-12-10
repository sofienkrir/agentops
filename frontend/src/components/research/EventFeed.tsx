import type { WorkflowEvent } from "../../api/types";
import { Badge } from "../ui/primitives";

const TYPE_TONE: Record<string, "slate" | "green" | "amber" | "red" | "blue" | "violet"> = {
  tool_call: "violet",
  retrieval: "blue",
  verification: "green",
  decision: "slate",
  llm_call: "blue",
  fallback: "amber",
  warning: "amber",
  error: "red",
  node_failed: "red",
  task_completed: "green",
};

export const EVENT_LABEL: Record<string, string> = {
  task_started: "start",
  node_started: "step",
  node_completed: "step done",
  node_failed: "step failed",
  decision: "decision",
  retrieval: "retrieval",
  tool_call: "tool",
  llm_call: "LLM",
  fallback: "fallback",
  verification: "verification",
  warning: "warning",
  error: "error",
  task_completed: "done",
};

/** Concise, user-facing activity feed: hides low-level step start/stop events. */
export default function EventFeed({ events, limit = 14 }: { events: WorkflowEvent[]; limit?: number }) {
  const visible = events.filter((e) => e.type !== "node_started" && e.type !== "node_completed").slice(-limit);
  if (!visible.length) return <p className="text-sm text-slate-500">Waiting for the first workflow events…</p>;
  const start = events[0]?.ts ?? 0;
  return (
    <ol className="space-y-2" aria-live="polite">
      {visible.map((e) => (
        <li key={e.seq} className="flex items-start gap-3 text-sm">
          <span className="w-12 shrink-0 pt-0.5 text-right font-mono text-[11px] tabular-nums text-slate-400">+{(e.ts - start).toFixed(1)}s</span>
          <Badge tone={TYPE_TONE[e.type] ?? "slate"}>{EVENT_LABEL[e.type] ?? e.type}</Badge>
          <span className="min-w-0 flex-1 text-slate-700">{e.message}</span>
        </li>
      ))}
    </ol>
  );
}
