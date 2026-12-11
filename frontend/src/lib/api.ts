export type RequestStatus = "CACHE_HIT" | "FAST_ROUTE" | "HEAVY_ROUTE" | "FALLBACK";

export interface QueryResponse {
  trace_id: string;
  prompt: string;
  response: string;
  status: RequestStatus;
  route: string;
  model_used: string;
  provider: string;
  similarity_score: number;
  matched_prompt: string | null;
  complexity_score: number;
  complexity_signals: string[];
  latency_ms: number;
  latency_saved_ms: number;
  tokens_prompt: number;
  tokens_completion: number;
  tokens_saved: number;
  estimated_cost_usd: number;
  estimated_cost_saved_usd: number;
  cache_enabled: boolean;
  threshold_used: number;
  embedding_backend: string;
  fallback_reason: string | null;
}

export interface MetricsData {
  total_requests: number;
  cache_hits: number;
  cache_hit_rate: number;
  fast_routes: number;
  heavy_routes: number;
  fallbacks: number;
  total_latency_saved_ms: number;
  total_tokens_saved: number;
  total_cost_saved_usd: number;
  avg_hit_latency_ms: number;
  avg_miss_latency_ms: number;
  p50_hit_ms: number;
  p95_hit_ms: number;
  p50_miss_ms: number;
  p95_miss_ms: number;
  cache_entries: number;
}

export interface TraceItem {
  id: string;
  timestamp: number;
  prompt: string;
  status: RequestStatus;
  route: string;
  model_used: string;
  provider: string;
  similarity_score: number;
  complexity_score: number;
  complexity_signals: string[];
  latency_ms: number;
  baseline_latency_ms: number;
  latency_saved_ms: number;
  tokens_prompt: number;
  tokens_completion: number;
  tokens_saved: number;
  estimated_cost_usd: number;
  estimated_cost_saved_usd: number;
  cache_enabled: boolean;
  threshold_used: number;
  embedding_backend: string;
  response_preview: string;
  fallback_reason: string | null;
}

export interface CacheEntryItem {
  id: string;
  prompt: string;
  response_preview: string;
  model: string;
  provider: string;
  route: string;
  tokens_used: number;
  hit_count: number;
  ttl_remaining_s: number;
}

export interface HealthData {
  status: string;
  service: string;
  version: string;
  embedding_backend: string;
  providers: string[];
  cache_entries: number;
}

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthData> {
  return apiFetch<HealthData>("/health");
}

export async function getMetrics(): Promise<MetricsData> {
  return apiFetch<MetricsData>("/api/v1/metrics");
}

export async function getTraces(limit = 40): Promise<TraceItem[]> {
  const data = await apiFetch<{ traces: TraceItem[] }>(`/api/v1/traces?limit=${limit}`);
  return data.traces;
}

export async function getCacheEntries(limit = 40): Promise<CacheEntryItem[]> {
  const data = await apiFetch<{ entries: CacheEntryItem[] }>(`/api/v1/cache?limit=${limit}`);
  return data.entries;
}

export async function sendQuery(payload: {
  prompt: string;
  similarity_threshold: number;
  cache_enabled: boolean;
  simulate_provider_error: boolean;
}): Promise<QueryResponse> {
  return apiFetch<QueryResponse>("/api/v1/query", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function runBenchmark(similarity_threshold: number): Promise<{
  queries_executed: number;
  results: QueryResponse[];
  metrics: MetricsData;
}> {
  return apiFetch("/api/v1/benchmark", {
    method: "POST",
    body: JSON.stringify({ similarity_threshold, include_fallback_demo: true }),
  });
}

export async function clearCache(resetMetrics = true): Promise<void> {
  await apiFetch(`/api/v1/cache?reset_metrics=${resetMetrics}`, {
    method: "DELETE",
  });
}
