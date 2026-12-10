import { ArrowLeft, ArrowRight, ScrollText } from "lucide-react";
import { Link, useParams } from "react-router-dom";

import ReportView from "../components/report/ReportView";
import { Badge, Button, Card, EmptyState, ErrorAlert, PageHeader, Spinner, StatusBadge } from "../components/ui/primitives";
import { useReport, useTasks } from "../hooks/queries";
import { formatDate, formatDuration, truncate } from "../lib/format";

export function ReportDetailPage() {
  const { taskId } = useParams();
  const report = useReport(taskId ?? null);
  return (
    <>
      <Link to="/reports" className="mb-4 inline-flex items-center gap-1 text-sm text-slate-500 hover:text-slate-800">
        <ArrowLeft className="h-4 w-4" /> All reports
      </Link>
      {report.isLoading && <Spinner label="Loading report…" />}
      {report.isError && <ErrorAlert error={report.error} title="Report not available" />}
      {report.data && <ReportView report={report.data} />}
    </>
  );
}

export default function ReportsPage() {
  const tasks = useTasks();
  return (
    <>
      <PageHeader title="Reports" description="Every research run with its outcome. Completed runs have a structured, cited report." />
      <Card>
        {tasks.isLoading && <Spinner />}
        {tasks.isError && <div className="p-5"><ErrorAlert error={tasks.error} /></div>}
        {tasks.data && tasks.data.length === 0 && (
          <EmptyState icon={<ScrollText className="h-5 w-5" />} title="No reports yet" description="Run a research task to produce your first report." action={<Link to="/research"><Button>Start research</Button></Link>} />
        )}
        {tasks.data && tasks.data.length > 0 && (
          <ul className="divide-y divide-slate-100">
            {tasks.data.map((t) => (
              <li key={t.id}>
                <Link to={t.status === "completed" ? `/reports/${t.id}` : `/research?task=${t.id}`} className="flex flex-col gap-2 px-5 py-4 hover:bg-slate-50 sm:flex-row sm:items-center">
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium text-slate-900">{truncate(t.summary?.title ?? t.task, 120)}</p>
                    <p className="mt-0.5 text-xs text-slate-500">
                      {formatDate(t.created_at)} · {t.document_ids.length} document(s) · {formatDuration(t.duration_ms)}
                    </p>
                    {t.status === "failed" && t.error && <p className="mt-1 text-xs text-red-700">{t.error}</p>}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {t.summary && (
                      <>
                        <Badge tone="green">{t.summary.verified} verified</Badge>
                        <Badge tone={t.summary.contradictions ? "red" : "slate"}>{t.summary.contradictions} contradictions</Badge>
                      </>
                    )}
                    {t.is_demo && <Badge tone="amber">demo</Badge>}
                    <StatusBadge status={t.status} />
                    <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden />
                  </div>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
}
