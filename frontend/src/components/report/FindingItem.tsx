import { Calculator, ShieldAlert } from "lucide-react";

import type { Citation, Finding } from "../../api/types";
import { Badge, StatusBadge } from "../ui/primitives";

const KIND: Record<Finding["kind"], { label: string; tone: "slate" | "violet" | "blue" }> = {
  fact: { label: "Evidence", tone: "slate" },
  analysis: { label: "Analysis", tone: "violet" },
  interpretation: { label: "Interpretation", tone: "blue" },
};

export default function FindingItem({ finding, onCite }: { finding: Finding; onCite: (c: Citation) => void }) {
  const kind = KIND[finding.kind];
  return (
    <li className="rounded-md border border-slate-200 bg-white px-4 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={kind.tone}>{kind.label}</Badge>
        <StatusBadge status={finding.status} />
        <span className="text-xs text-slate-400" title="Share of the claim's key terms found in its cited passages">
          support {Math.round(finding.support_score * 100)}%
        </span>
      </div>
      <p className="mt-2 text-sm leading-relaxed text-slate-800">{finding.statement}</p>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {finding.citations.map((c) => (
          <button
            key={c.evidence_id}
            onClick={() => onCite(c)}
            className="inline-flex items-center gap-1 rounded border border-brand-100 bg-brand-50 px-2 py-0.5 text-xs text-brand-700 hover:border-brand-500"
            title={c.quote}
          >
            [{c.evidence_id}] {c.filename}, p. {c.page_number}
          </button>
        ))}
        {finding.tool_result_ids.map((t) => (
          <span key={t} className="inline-flex items-center gap-1 rounded border border-violet-200 bg-violet-50 px-2 py-0.5 text-xs text-violet-700" title="Computed by a deterministic tool">
            <Calculator className="h-3 w-3" /> {t}
          </span>
        ))}
      </div>
      {finding.issues.length > 0 && (
        <ul className="mt-2 space-y-0.5 text-xs text-amber-800">
          {finding.issues.map((issue) => (
            <li key={issue} className="flex gap-1.5">
              <ShieldAlert className="mt-0.5 h-3 w-3 shrink-0" /> {issue}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}
