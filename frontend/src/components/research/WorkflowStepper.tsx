import { CheckCircle2, Circle, Loader2, RotateCcw, XCircle } from "lucide-react";

import type { WorkflowStep } from "../../api/types";
import { cx } from "../ui/primitives";

const ICONS = {
  completed: <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden />,
  running: <Loader2 className="h-5 w-5 animate-spin text-brand-600" aria-hidden />,
  failed: <XCircle className="h-5 w-5 text-red-600" aria-hidden />,
  pending: <Circle className="h-5 w-5 text-slate-300" aria-hidden />,
};

export default function WorkflowStepper({ steps }: { steps: WorkflowStep[] }) {
  return (
    <ol className="space-y-1" aria-label="Workflow progress">
      {steps.map((step, index) => {
        const status = step.status ?? "pending";
        return (
          <li key={step.id} className="flex gap-3">
            <div className="flex flex-col items-center">
              {ICONS[status]}
              {index < steps.length - 1 && <span className={cx("mt-1 w-px flex-1", status === "completed" ? "bg-emerald-200" : "bg-slate-200")} />}
            </div>
            <div className="pb-4">
              <p className={cx("text-sm font-medium", status === "pending" ? "text-slate-400" : "text-slate-900")}>
                {step.label}
                {(step.runs ?? 0) > 1 && (
                  <span className="ml-2 inline-flex items-center gap-1 text-xs font-normal text-brand-600" title="This step ran more than once (targeted second retrieval round)">
                    <RotateCcw className="h-3 w-3" /> ×{step.runs}
                  </span>
                )}
              </p>
              <p className="text-xs text-slate-500">{step.description}</p>
              <span className="sr-only">Status: {status}</span>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
