import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "../api/client";
import type { ResearchTask } from "../api/types";

const isActive = (status?: string) => status === "queued" || status === "processing" || status === "running";

export const useSystem = () => useQuery({ queryKey: ["system"], queryFn: api.system, staleTime: 30_000 });

export const useStats = () => useQuery({ queryKey: ["stats"], queryFn: api.stats, refetchInterval: 5_000 });

export const useDocuments = () =>
  useQuery({
    queryKey: ["documents"],
    queryFn: api.documents,
    // Keep polling while any document is still being processed.
    refetchInterval: (query) => (query.state.data?.some((d) => isActive(d.status)) ? 1_000 : false),
  });

export const useDocument = (id: string | null) =>
  useQuery({ queryKey: ["document", id], queryFn: () => api.document(id!), enabled: !!id });

export const useTasks = () =>
  useQuery({
    queryKey: ["tasks"],
    queryFn: api.tasks,
    refetchInterval: (query) => (query.state.data?.some((t) => isActive(t.status)) ? 1_500 : false),
  });

export const useTask = (id: string | null) =>
  useQuery<ResearchTask>({
    queryKey: ["task", id],
    queryFn: () => api.task(id!),
    enabled: !!id,
    refetchInterval: (query) => (isActive(query.state.data?.status) ? 800 : false),
  });

export const useEvents = (id: string | null, live: boolean) =>
  useQuery({
    queryKey: ["events", id],
    queryFn: () => api.events(id!),
    enabled: !!id,
    refetchInterval: live ? 800 : false,
  });

export const useReport = (id: string | null, enabled = true) =>
  useQuery({ queryKey: ["report", id], queryFn: () => api.report(id!), enabled: !!id && enabled, retry: false });

export function useDocumentMutations() {
  const client = useQueryClient();
  const refresh = () => {
    client.invalidateQueries({ queryKey: ["documents"] });
    client.invalidateQueries({ queryKey: ["stats"] });
    client.invalidateQueries({ queryKey: ["system"] });
  };
  return {
    upload: useMutation({ mutationFn: api.upload, onSuccess: refresh }),
    loadSamples: useMutation({ mutationFn: api.loadSamples, onSuccess: refresh }),
    remove: useMutation({ mutationFn: api.deleteDocument, onSuccess: refresh }),
  };
}
