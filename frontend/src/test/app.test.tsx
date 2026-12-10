import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "../api/client";
import FindingItem from "../components/report/FindingItem";
import ReportView from "../components/report/ReportView";
import WorkflowStepper from "../components/research/WorkflowStepper";
import { formatDuration, formatValue } from "../lib/format";
import { finding, report } from "./fixtures";

afterEach(() => vi.restoreAllMocks());

describe("api client", () => {
  it("turns the backend error shape into an ApiError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ error: { code: "not_found", message: "Document 'x' was not found.", details: {} } }), {
        status: 404,
        headers: { "content-type": "application/json" },
      }),
    );
    await expect(api.document("x")).rejects.toMatchObject({ status: 404, code: "not_found", message: "Document 'x' was not found." });
  });

  it("reports an unreachable backend clearly", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    const error = await api.health().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.code).toBe("network_error");
    expect(error.message).toMatch(/Cannot reach the AgentOps backend/);
  });

  it("sends research requests as JSON", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ id: "t1" }), { status: 202, headers: { "content-type": "application/json" } }),
    );
    await api.startResearch("A long research task", ["d1"]);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/research");
    expect(JSON.parse(String((init as RequestInit).body))).toEqual({ task: "A long research task", document_ids: ["d1"] });
  });
});

describe("formatting", () => {
  it("formats durations and values", () => {
    expect(formatDuration(420)).toBe("420 ms");
    expect(formatDuration(2500)).toBe("2.5 s");
    expect(formatValue(412.6, "EUR million")).toBe("EUR 412.6m");
    expect(formatValue(38, "%")).toBe("38%");
  });
});

describe("FindingItem", () => {
  it("shows the verification status and opens the cited source", async () => {
    const onCite = vi.fn();
    render(<ul><FindingItem finding={finding} onCite={onCite} /></ul>);
    expect(screen.getByText("Verified")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /\[E1\] kestrel_annual_report_2025.pdf, p. 1/ }));
    expect(onCite).toHaveBeenCalledWith(finding.citations[0]);
  });
});

describe("WorkflowStepper", () => {
  it("renders each step with its status", () => {
    render(
      <WorkflowStepper
        steps={[
          { id: "a", label: "Task analysis", description: "d", status: "completed", runs: 1 },
          { id: "b", label: "Evidence retrieval", description: "d", status: "running", runs: 2 },
          { id: "c", label: "Report generation", description: "d", status: "pending", runs: 0 },
        ]}
      />,
    );
    expect(screen.getByText("Status: completed")).toBeInTheDocument();
    expect(screen.getByText("Status: running")).toBeInTheDocument();
    expect(screen.getByTitle(/ran more than once/)).toHaveTextContent("×2");
  });
});

describe("ReportView", () => {
  it("renders every report section, the demo label and contradictions", async () => {
    render(<ReportView report={report} />);
    for (const heading of ["1. Executive summary", "2. Main findings", "3. Risks", "5. Contradictions and inconsistencies", "9. Evidence and citations"]) {
      expect(screen.getByRole("heading", { name: new RegExp(heading.replace(/[.]/g, "\\.")) })).toBeInTheDocument();
    }
    expect(screen.getByText(/Demo mode · deterministic engine, no LLM/)).toBeInTheDocument();
    expect(screen.getByText(/0.68% apart/)).toBeInTheDocument();

    await userEvent.click(screen.getAllByRole("button", { name: /\[E1\] kestrel_annual_report_2025.pdf, p. 1/ })[0]);
    const panel = screen.getByRole("complementary", { name: "Citation source" });
    expect(within(panel).getByText(/Revenue reached EUR 412.6 million in 2025./)).toBeInTheDocument();
    expect(within(panel).getByRole("link", { name: /Open the PDF at page 1/ })).toHaveAttribute("href", "/api/v1/documents/doc1/file#page=1");
  });
});
