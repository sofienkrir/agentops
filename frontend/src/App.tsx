import { Route, Routes } from "react-router-dom";

import AppLayout from "./components/layout/AppLayout";
import { EmptyState } from "./components/ui/primitives";
import DashboardPage from "./pages/DashboardPage";
import DocumentsPage from "./pages/DocumentsPage";
import ObservabilityPage from "./pages/ObservabilityPage";
import ReportsPage, { ReportDetailPage } from "./pages/ReportsPage";
import ResearchPage from "./pages/ResearchPage";
import RetrievalLabPage from "./pages/RetrievalLabPage";

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<DashboardPage />} />
        <Route path="documents" element={<DocumentsPage />} />
        <Route path="research" element={<ResearchPage />} />
        <Route path="reports" element={<ReportsPage />} />
        <Route path="reports/:taskId" element={<ReportDetailPage />} />
        <Route path="observability" element={<ObservabilityPage />} />
        <Route path="retrieval" element={<RetrievalLabPage />} />
        <Route path="*" element={<EmptyState title="Page not found" description="Use the navigation to continue." />} />
      </Route>
    </Routes>
  );
}
