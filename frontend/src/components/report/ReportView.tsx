import { AlertTriangle, Download } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";

import { api } from "../../api/client";
import type { Citation, Finding, Report } from "../../api/types";
import { formatDate, formatDuration, formatPercent, formatValue } from "../../lib/format";
import { Badge, Button, Card, Stat } from "../ui/primitives";
import CitationPanel from "./CitationPanel";
import FindingItem from "./FindingItem";

const SECTIONS = [
  ["summary", "Executive summary"],
  ["findings", "Main findings"],
  ["risks", "Risks"],
  ["comparisons", "Comparisons"],
  ["contradictions", "Contradictions"],
  ["missing", "Missing information"],
  ["limitations", "Limitations"],
  ["conclusion", "Conclusion"],
  ["evidence", "Evidence & citations"],
] as const;

function Section({ id, title, count, children }: { id: string; title: string; count?: number; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-24">
      <h2 className="mb-3 flex items-center gap-2 text-base font-semibold text-slate-900">
        {title}
        {count !== undefined && <Badge>{count}</Badge>}
      </h2>
      {children}
    </section>
  );
}

const FINDING_GROUPS: [string, (f: Finding) => boolean][] = [
  ["Reported figures and facts", (f) => f.kind === "fact"],
  ["Computed analysis", (f) => f.kind === "analysis"],
  ["Interpretation", (f) => f.kind === "interpretation"],
];

export default function ReportView({ report }: { report: Report }) {
  const [citation, setCitation] = useState<Citation | null>(null);
  const evidence = useMemo(() => new Map(report.evidence.map((e) => [e.chunk_id, e])), [report.evidence]);
  const v = report.verification;
  const nonContradictionFindings = report.main_findings.filter((f) => f.category !== "comparison");
  const comparisonFindings = report.main_findings.filter((f) => f.category === "comparison");

  return (
    <div className="lg:grid lg:grid-cols-[1fr_200px] lg:gap-8">
      <div className="min-w-0 space-y-8">
        <Card className="p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Research report</p>
              <h1 className="mt-1 text-lg font-semibold text-slate-900">{report.title}</h1>
              <p className="mt-1 text-sm text-slate-600">{report.task}</p>
            </div>
            <a href={api.reportMarkdownUrl(report.task_id)} download>
              <Button variant="secondary" icon={<Download className="h-4 w-4" />}>Export Markdown</Button>
            </a>
          </div>
          <div className="mt-3 flex flex-wrap gap-2 text-xs">
            {report.provider.is_demo ? <Badge tone="amber">Demo mode · deterministic engine, no LLM</Badge> : <Badge tone="green">{report.provider.name} / {report.provider.model}</Badge>}
            <Badge>{report.embedding.id}</Badge>
            <Badge>{formatDate(report.created_at)}</Badge>
            <Badge>{formatDuration(report.duration_ms)}</Badge>
            <Badge>{report.retrieval.evidence_collected} passages retrieved in {report.retrieval.rounds} round(s)</Badge>
          </div>
          <p className="mt-3 text-xs text-slate-500">Documents: {report.documents.map((d) => d.filename).join(" · ")}</p>
        </Card>

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Stat label="Findings verified" value={`${v.verified}/${v.total_findings}`} hint={`${v.partially_supported} partially supported · ${v.unsupported} rejected`} />
          <Stat label="Citation coverage" value={formatPercent(report.quality.citation_coverage)} hint="Reported findings with a source or tool" />
          <Stat label="Contradictions" value={report.contradictions.length} hint="Same metric, same period, different values" />
          <Stat label="Report completeness" value={`${report.quality.sections_present}/${report.quality.sections_required}`} hint="Required sections present" />
        </div>

        <Section id="summary" title="1. Executive summary">
          <p className="text-sm leading-relaxed text-slate-700">{report.executive_summary}</p>
        </Section>

        <Section id="findings" title="2. Main findings" count={nonContradictionFindings.length}>
          {nonContradictionFindings.length === 0 && <p className="text-sm text-slate-500">No finding passed verification.</p>}
          {FINDING_GROUPS.map(([label, test]) => {
            const items = nonContradictionFindings.filter(test);
            if (!items.length) return null;
            return (
              <div key={label} className="mb-5">
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</h3>
                <ul className="space-y-2">{items.map((f) => <FindingItem key={f.id} finding={f} onCite={setCitation} />)}</ul>
              </div>
            );
          })}
        </Section>

        <Section id="risks" title="3. Risks" count={report.risks.length}>
          {report.risks.length === 0 ? <p className="text-sm text-slate-500">No risk findings for this task.</p> : (
            <ul className="space-y-2">{report.risks.map((f) => <FindingItem key={f.id} finding={f} onCite={setCitation} />)}</ul>
          )}
        </Section>

        <Section id="comparisons" title={report.documents.length > 1 ? "4. Comparisons between documents" : "4. Extracted figures"} count={report.comparisons.length}>
          {report.comparisons.length === 0 ? <p className="text-sm text-slate-500">No comparable figures were extracted.</p> : (
            <div className="grid gap-4 md:grid-cols-2">
              {report.comparisons.map((c) => (
                <Card key={c.metric} className="overflow-hidden">
                  <p className="border-b border-slate-100 px-4 py-2 text-sm font-medium text-slate-900">{c.metric_label} <span className="text-xs font-normal text-slate-400">· {c.tool_result_id}</span></p>
                  <table className="w-full text-xs">
                    <tbody className="divide-y divide-slate-100">
                      {c.by_document.flatMap((d) => d.values.map((val) => (
                        <tr key={`${d.document_id}-${val.evidence_id}-${val.period}-${val.value}`}>
                          <td className="px-4 py-1.5 text-slate-600">{d.filename}</td>
                          <td className="px-2 py-1.5 text-slate-500">{val.period ?? "—"}</td>
                          <td className="px-4 py-1.5 text-right font-medium tabular-nums text-slate-900">{formatValue(val.value, val.unit)}</td>
                        </tr>
                      )))}
                    </tbody>
                  </table>
                  {c.by_document.some((d) => d.hidden_values) && (
                    <p className="px-4 pt-2 text-xs text-slate-400">
                      {c.by_document.filter((d) => d.hidden_values).map((d) => `${d.hidden_values} more figure(s) without a stated period in ${d.filename}`).join(" · ")} — not shown.
                    </p>
                  )}
                  {c.documents_without_value.length > 0 && <p className="px-4 py-2 text-xs text-slate-400">Not found in: {c.documents_without_value.join(", ")}</p>}
                </Card>
              ))}
            </div>
          )}
          {comparisonFindings.length > 0 && (
            <ul className="mt-4 space-y-2">{comparisonFindings.map((f) => <FindingItem key={f.id} finding={f} onCite={setCitation} />)}</ul>
          )}
        </Section>

        <Section id="contradictions" title="5. Contradictions and inconsistencies" count={report.contradictions.length}>
          {report.contradictions.length === 0 ? <p className="text-sm text-slate-500">No contradictions between extracted figures.</p> : (
            <div className="space-y-3">
              {report.contradictions.map((c) => (
                <Card key={`${c.metric}-${c.period}`} className="border-red-200 p-4">
                  <p className="flex items-center gap-2 text-sm font-medium text-slate-900">
                    <AlertTriangle className="h-4 w-4 text-red-600" aria-hidden />
                    {c.entity} · {c.metric_label} · {c.period}
                    <Badge tone="red">{c.relative_difference_pct}% apart</Badge>
                  </p>
                  <ul className="mt-2 space-y-2">
                    {c.values.map((val) => (
                      <li key={val.evidence_id} className="text-sm">
                        <span className="font-semibold tabular-nums">{formatValue(val.value, c.unit)}</span>{" "}
                        <button className="text-xs text-brand-600 hover:underline" onClick={() => setCitation({ evidence_id: val.evidence_id, document_id: val.document_id, filename: val.filename, page_number: val.page_number, chunk_id: report.evidence.find((e) => e.id === val.evidence_id)?.chunk_id ?? "", quote: val.sentence })}>
                          [{val.evidence_id}] {val.filename}, p. {val.page_number}
                        </button>
                        <p className="text-xs text-slate-500">“{val.sentence}”</p>
                      </li>
                    ))}
                  </ul>
                </Card>
              ))}
            </div>
          )}
        </Section>

        <Section id="missing" title="6. Missing information" count={report.missing_information.length}>
          {report.missing_information.length === 0 ? <p className="text-sm text-slate-500">Nothing identified as missing.</p> : (
            <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{report.missing_information.map((m) => <li key={m}>{m}</li>)}</ul>
          )}
        </Section>

        <Section id="limitations" title="7. Limitations">
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{report.limitations.map((m) => <li key={m}>{m}</li>)}</ul>
        </Section>

        <Section id="conclusion" title="8. Conclusion">
          <p className="text-sm leading-relaxed text-slate-700">{report.conclusion}</p>
        </Section>

        <Section id="evidence" title="9. Evidence and citations" count={report.evidence.length}>
          <ul className="space-y-2">
            {report.evidence.map((e) => (
              <li key={e.id} className="rounded-md border border-slate-200 bg-white px-4 py-3 text-sm">
                <button className="font-medium text-brand-700 hover:underline" onClick={() => setCitation({ evidence_id: e.id, document_id: e.document_id, filename: e.filename, page_number: e.page_number, chunk_id: e.chunk_id, quote: "" })}>
                  [{e.id}] {e.filename}, page {e.page_number}
                </button>
                {e.injection_flag && <Badge tone="red">contains flagged text</Badge>}
                <p className="mt-1 line-clamp-3 whitespace-pre-line text-xs text-slate-600">{e.text}</p>
              </li>
            ))}
          </ul>
        </Section>

        {report.rejected_claims.length > 0 && (
          <details className="rounded-lg border border-slate-200 bg-white p-4">
            <summary className="cursor-pointer text-sm font-medium text-slate-900">Rejected claims ({report.rejected_claims.length}) — failed evidence verification, not part of the report</summary>
            <ul className="mt-3 space-y-2">{report.rejected_claims.map((f) => <FindingItem key={f.id} finding={f} onCite={setCitation} />)}</ul>
          </details>
        )}
      </div>

      <nav className="sticky top-24 hidden self-start lg:block" aria-label="Report sections">
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Sections</p>
        <ul className="space-y-1 text-sm">
          {SECTIONS.map(([id, label]) => (
            <li key={id}><a href={`#${id}`} className="text-slate-600 hover:text-brand-700">{label}</a></li>
          ))}
        </ul>
      </nav>

      {citation && <CitationPanel citation={citation} evidence={evidence.get(citation.chunk_id)} onClose={() => setCitation(null)} />}
    </div>
  );
}
