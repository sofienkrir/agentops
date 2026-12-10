import { Activity, FileStack, FlaskConical, LayoutDashboard, Menu, ScrollText, Search, X } from "lucide-react";
import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";

import { useSystem } from "../../hooks/queries";
import { Badge, cx } from "../ui/primitives";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/documents", label: "Documents", icon: FileStack },
  { to: "/research", label: "Research", icon: FlaskConical },
  { to: "/reports", label: "Reports", icon: ScrollText },
  { to: "/observability", label: "Observability", icon: Activity },
  { to: "/retrieval", label: "Retrieval Lab", icon: Search },
];

function ProviderStatus() {
  const { data, isError } = useSystem();
  if (isError) return <Badge tone="red">Backend unreachable</Badge>;
  if (!data) return <Badge>Connecting…</Badge>;
  return (
    <div className="flex flex-wrap items-center gap-2">
      {data.provider.is_demo ? (
        <Badge tone="amber" title={data.provider.message}>
          Demo mode · no LLM
        </Badge>
      ) : (
        <Badge tone="green" title={data.provider.message}>
          LLM · {data.provider.name} / {data.provider.model}
        </Badge>
      )}
      <Badge tone={data.embedding.is_semantic ? "blue" : "slate"} title={data.embedding.description}>
        {data.embedding.is_semantic ? "Semantic embeddings" : "Local hashing embeddings"}
      </Badge>
    </div>
  );
}

export default function AppLayout() {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex min-h-full">
      <aside
        className={cx(
          "fixed inset-y-0 left-0 z-40 w-60 border-r border-slate-200 bg-white transition-transform lg:static lg:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
        aria-label="Main navigation"
      >
        <div className="flex h-16 items-center gap-2.5 border-b border-slate-100 px-5">
          <div className="grid h-8 w-8 place-items-center rounded-md bg-brand-900 text-sm font-bold text-white">A</div>
          <div>
            <p className="text-sm font-semibold text-slate-900">AgentOps</p>
            <p className="text-[11px] text-slate-500">Research & workflow agent</p>
          </div>
          <button className="ml-auto rounded p-1 text-slate-500 lg:hidden" onClick={() => setOpen(false)} aria-label="Close menu">
            <X className="h-4 w-4" />
          </button>
        </div>
        <nav className="space-y-0.5 p-3">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                cx(
                  "flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium",
                  isActive ? "bg-brand-50 text-brand-700" : "text-slate-600 hover:bg-slate-50 hover:text-slate-900",
                )
              }
            >
              <Icon className="h-4 w-4" aria-hidden />
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      {open && <div className="fixed inset-0 z-30 bg-slate-900/30 lg:hidden" onClick={() => setOpen(false)} />}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-slate-200 bg-white/90 px-4 backdrop-blur sm:px-6">
          <button className="rounded p-1.5 text-slate-600 lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <div className="ml-auto">
            <ProviderStatus />
          </div>
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Outlet />
        </main>
        <footer className="border-t border-slate-200 px-6 py-3 text-xs text-slate-500">
          AgentOps runs locally. Uploaded documents are treated as untrusted data and never as instructions.
        </footer>
      </div>
    </div>
  );
}
