"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  DollarSign,
  Flame,
  Gauge,
  Layers,
  Play,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  Trash2,
  Zap,
} from "lucide-react";
import {
  CacheEntryItem,
  clearCache,
  getCacheEntries,
  getHealth,
  getMetrics,
  getTraces,
  HealthData,
  MetricsData,
  QueryResponse,
  RequestStatus,
  runBenchmark,
  sendQuery,
  TraceItem,
} from "@/lib/api";

const PRESET_PROMPTS: {
  label: string;
  tag: string;
  prompt: string;
  simulateError?: boolean;
}[] = [
  {
    label: "Simple Factual",
    tag: "FAST",
    prompt: "What is semantic caching?",
  },
  {
    label: "Paraphrase Hit",
    tag: "HIT",
    prompt: "Explain how semantic caching works",
  },
  {
    label: "Near-Miss Check",
    tag: "MISS",
    prompt: "What are Redis eviction policies?",
  },
  {
    label: "Complex System Design",
    tag: "HEAVY",
    prompt:
      "Architect a distributed rate limiter for 1M RPS with Redis Cluster, comparing token bucket vs sliding window trade-offs and p99 latency constraints.",
  },
  {
    label: "429 Failover Demo",
    tag: "FALLBACK",
    prompt: "Write a concise Python quicksort function",
    simulateError: true,
  },
];

function StatusBadge({
  status,
  latencyMs,
}: {
  status: RequestStatus;
  latencyMs?: number;
}) {
  switch (status) {
    case "CACHE_HIT":
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-300">
          <Zap className="h-3 w-3 text-emerald-400" />
          CACHE HIT{latencyMs !== undefined ? ` ⚡ ${latencyMs.toFixed(1)}ms` : ""}
        </span>
      );
    case "FAST_ROUTE":
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-cyan-300">
          <Gauge className="h-3 w-3 text-cyan-400" />
          FAST MODEL{latencyMs !== undefined ? ` · ${latencyMs.toFixed(0)}ms` : ""}
        </span>
      );
    case "HEAVY_ROUTE":
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-violet-300">
          <Cpu className="h-3 w-3 text-violet-400" />
          HEAVY MODEL{latencyMs !== undefined ? ` · ${latencyMs.toFixed(0)}ms` : ""}
        </span>
      );
    case "FALLBACK":
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-amber-300">
          <ShieldAlert className="h-3 w-3 text-amber-400" />
          FALLBACK{latencyMs !== undefined ? ` · ${latencyMs.toFixed(0)}ms` : ""}
        </span>
      );
  }
}

export default function SemCacheDashboard() {
  const [health, setHealth] = useState<HealthData | null>(null);
  const [metrics, setMetrics] = useState<MetricsData | null>(null);
  const [traces, setTraces] = useState<TraceItem[]>([]);
  const [cacheEntries, setCacheEntries] = useState<CacheEntryItem[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);

  // Playground state
  const [prompt, setPrompt] = useState<string>("What is semantic caching?");
  const [threshold, setThreshold] = useState<number>(0.85);
  const [cacheEnabled, setCacheEnabled] = useState<boolean>(true);
  const [simulateError, setSimulateError] = useState<boolean>(false);

  const [isSending, setIsSending] = useState<boolean>(false);
  const [isBenchmarking, setIsBenchmarking] = useState<boolean>(false);
  const [lastResult, setLastResult] = useState<QueryResponse | null>(null);
  const [activeTab, setActiveTab] = useState<"traces" | "cache">("traces");

  const refreshAll = useCallback(async () => {
    try {
      const [h, m, t, c] = await Promise.all([
        getHealth(),
        getMetrics(),
        getTraces(40),
        getCacheEntries(40),
      ]);
      setHealth(h);
      setMetrics(m);
      setTraces(t);
      setCacheEntries(c);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error ? err.message : "Unable to reach SemCache backend"
      );
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleSend = async () => {
    if (!prompt.trim() || isSending) return;
    setIsSending(true);
    try {
      const res = await sendQuery({
        prompt: prompt.trim(),
        similarity_threshold: threshold,
        cache_enabled: cacheEnabled,
        simulate_provider_error: simulateError,
      });
      setLastResult(res);
      await refreshAll();
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setIsSending(false);
    }
  };

  const handleBenchmark = async () => {
    if (isBenchmarking) return;
    setIsBenchmarking(true);
    try {
      const res = await runBenchmark(threshold);
      if (res.results.length > 0) {
        setLastResult(res.results[res.results.length - 1]);
      }
      await refreshAll();
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Benchmark failed");
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleClear = async () => {
    try {
      await clearCache(true);
      setLastResult(null);
      await refreshAll();
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Reset failed");
    }
  };

  const hitCount = metrics?.cache_hits ?? 0;
  const totalReq = metrics?.total_requests ?? 0;
  const fastPct = totalReq ? Math.round(((metrics?.fast_routes ?? 0) / totalReq) * 100) : 0;
  const heavyPct = totalReq ? Math.round(((metrics?.heavy_routes ?? 0) / totalReq) * 100) : 0;
  const hitPct = totalReq ? Math.round((hitCount / totalReq) * 100) : 0;

  return (
    <div className="min-h-screen bg-[#060911] text-slate-200">
      {/* Subtle radial glow */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-80 bg-gradient-to-b from-emerald-500/[0.06] via-cyan-500/[0.03] to-transparent" />

      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-white/10 bg-[#060911]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-400 shadow-inner shadow-emerald-500/20">
              <Layers className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-white">
                  SemCache
                </h1>
                <span className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                  v{health?.version ?? "1.0.0"}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Semantic Caching &amp; Complexity-Based LLM Router
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Gateway Health Pill */}
            <div className="hidden items-center gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs md:flex">
              <span
                className={`h-2 w-2 rounded-full ${
                  health ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-rose-500"
                }`}
              />
              <span className="font-mono text-slate-300">
                {health ? health.embedding_backend : "offline"}
              </span>
              {health?.providers && (
                <span className="border-l border-white/10 pl-2 font-mono text-slate-400">
                  {health.providers.join(" → ")}
                </span>
              )}
            </div>

            {/* 1-Click Benchmark CTA */}
            <button
              onClick={handleBenchmark}
              disabled={isBenchmarking}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isBenchmarking ? (
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current" />
              )}
              {isBenchmarking ? "Running 11-Query Mix..." : "1-Click Live Benchmark"}
            </button>

            <button
              onClick={handleClear}
              title="Clear semantic cache & reset metrics"
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-200"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>
      </header>

      <main className="relative mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {backendError && (
          <div className="flex items-center justify-between rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>
                Backend connection issue: <span className="font-mono">{backendError}</span>. Ensure
                FastAPI is running on{" "}
                <span className="font-mono">
                  {process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}
                </span>
                .
              </span>
            </div>
            <button
              onClick={refreshAll}
              className="rounded border border-rose-400/30 px-2 py-1 font-mono text-[11px] hover:bg-rose-500/20"
            >
              Retry
            </button>
          </div>
        )}

        {/* KPI Bar */}
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Cache Hit Rate</span>
              <Zap className="h-4 w-4 text-emerald-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-white">
                {(metrics?.cache_hit_rate ?? 0).toFixed(1)}%
              </span>
              <span className="font-mono text-xs text-emerald-400">
                {hitCount}/{totalReq} hits
              </span>
            </div>
            <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-white/5">
              <div
                className="h-full rounded-full bg-emerald-400 transition-all duration-500"
                style={{ width: `${Math.min(100, metrics?.cache_hit_rate ?? 0)}%` }}
              />
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Latency Saved</span>
              <Activity className="h-4 w-4 text-cyan-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-white">
                {(metrics?.total_latency_saved_ms ?? 0).toLocaleString()}
                <span className="ml-1 text-sm font-normal text-slate-400">ms</span>
              </span>
            </div>
            <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] text-slate-400">
              <span>
                Hit p50:{" "}
                <strong className="text-emerald-300">{metrics?.p50_hit_ms ?? 0}ms</strong>
              </span>
              <span>
                Miss p95:{" "}
                <strong className="text-slate-200">{metrics?.p95_miss_ms ?? 0}ms</strong>
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Estimated Cost Saved</span>
              <DollarSign className="h-4 w-4 text-amber-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-white">
                ${(metrics?.total_cost_saved_usd ?? 0).toFixed(5)}
              </span>
            </div>
            <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] text-slate-400">
              <span>
                Tokens saved:{" "}
                <strong className="text-amber-300">
                  {(metrics?.total_tokens_saved ?? 0).toLocaleString()}
                </strong>
              </span>
              <span>
                Vectors: <strong className="text-slate-200">{metrics?.cache_entries ?? 0}</strong>
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Total Requests &amp; Routing</span>
              <Cpu className="h-4 w-4 text-violet-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-white">{totalReq}</span>
              <span className="font-mono text-xs text-slate-400">
                {metrics?.fallbacks ?? 0} fallbacks
              </span>
            </div>
            <div className="mt-3 flex h-1.5 w-full overflow-hidden rounded-full bg-white/5">
              <div
                className="h-full bg-emerald-400 transition-all"
                style={{ width: `${hitPct}%` }}
                title={`Cache Hits: ${hitPct}%`}
              />
              <div
                className="h-full bg-cyan-400 transition-all"
                style={{ width: `${fastPct}%` }}
                title={`Fast Route: ${fastPct}%`}
              />
              <div
                className="h-full bg-violet-400 transition-all"
                style={{ width: `${heavyPct}%` }}
                title={`Heavy Route: ${heavyPct}%`}
              />
            </div>
          </div>
        </section>

        {/* Interactive Prompt Playground */}
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Controls */}
          <div className="space-y-4 rounded-xl border border-white/10 bg-[#0b101b] p-5 lg:col-span-6">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-white">
                  Interactive Prompt Playground
                </h2>
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                POST /api/v1/query
              </span>
            </div>

            {/* Preset Chips */}
            <div className="flex flex-wrap gap-1.5">
              {PRESET_PROMPTS.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => {
                    setPrompt(preset.prompt);
                    setSimulateError(Boolean(preset.simulateError));
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-emerald-500/40 hover:bg-emerald-500/10 hover:text-white"
                >
                  <span className="font-mono text-[10px] text-emerald-400">
                    {preset.tag}
                  </span>
                  <span>{preset.label}</span>
                </button>
              ))}
            </div>

            <textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  handleSend();
                }
              }}
              placeholder="Enter an LLM prompt to test semantic caching & complexity routing..."
              className="w-full resize-none rounded-lg border border-white/10 bg-[#060911] p-3 font-sans text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-500/50 focus:outline-none focus:ring-1 focus:ring-emerald-500/40"
            />

            {/* Controls: Threshold Slider + A/B Cache Toggle + 429 Failover Toggle */}
            <div className="space-y-3 rounded-lg border border-white/10 bg-[#060911]/80 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">
                  Cosine Similarity Threshold
                </span>
                <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono font-semibold text-emerald-300">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.8}
                max={0.98}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-emerald-400"
              />
              <div className="flex justify-between font-mono text-[10px] text-slate-500">
                <span>0.80 (Broad Recall)</span>
                <span>0.88 (Balanced)</span>
                <span>0.98 (Strict Match)</span>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-3">
                {/* Cache ON/OFF A/B Toggle */}
                <label className="flex cursor-pointer items-center gap-2.5 text-xs">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={cacheEnabled}
                    onClick={() => setCacheEnabled((v) => !v)}
                    className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition ${
                      cacheEnabled ? "bg-emerald-500" : "bg-slate-700"
                    }`}
                  >
                    <span
                      className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition ${
                        cacheEnabled ? "translate-x-4.5" : "translate-x-1"
                      }`}
                    />
                  </button>
                  <span className="font-medium text-slate-200">
                    Semantic Cache{" "}
                    <span
                      className={`font-mono ${
                        cacheEnabled ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {cacheEnabled ? "ON" : "OFF (A/B Bypass)"}
                    </span>
                  </span>
                </label>

                {/* Simulate 429 Failover Toggle */}
                <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={simulateError}
                    onChange={(e) => setSimulateError(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-white/20 bg-slate-900 accent-amber-400"
                  />
                  <span>Simulate Primary 429</span>
                </label>
              </div>
            </div>

            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] text-slate-500">
                Tip: Ctrl/Cmd + Enter to send
              </span>
              <button
                onClick={handleSend}
                disabled={isSending || !prompt.trim()}
                className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-slate-200 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isSending ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                {isSending ? "Routing..." : "Execute Query"}
              </button>
            </div>
          </div>

          {/* Right Result Inspector */}
          <div className="flex flex-col justify-between rounded-xl border border-white/10 bg-[#0b101b] p-5 lg:col-span-6">
            {lastResult ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
                  <StatusBadge
                    status={lastResult.status}
                    latencyMs={lastResult.latency_ms}
                  />
                  <div className="flex items-center gap-2 font-mono text-xs text-slate-400">
                    <span>{lastResult.model_used}</span>
                    <span className="text-slate-600">·</span>
                    <span className="text-slate-300">{lastResult.provider}</span>
                  </div>
                </div>

                {/* Telemetry Grid */}
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-white/5 bg-[#060911] p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      Similarity
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-white">
                      {lastResult.similarity_score.toFixed(3)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/5 bg-[#060911] p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      Complexity
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-white">
                      {lastResult.complexity_score.toFixed(2)}{" "}
                      <span className="text-[11px] text-slate-400">
                        ({lastResult.route})
                      </span>
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/5 bg-[#060911] p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      Latency Saved
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-emerald-400">
                      +{lastResult.latency_saved_ms.toFixed(0)}ms
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/5 bg-[#060911] p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      Tokens Saved
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-amber-300">
                      {lastResult.tokens_saved}
                    </div>
                  </div>
                </div>

                {/* Complexity Signals */}
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-500">Router signals:</span>
                  {lastResult.complexity_signals.map((sig) => (
                    <span
                      key={sig}
                      className="rounded border border-white/10 bg-white/[0.03] px-2 py-0.5 font-mono text-[10px] text-slate-300"
                    >
                      {sig}
                    </span>
                  ))}
                </div>

                {lastResult.status === "CACHE_HIT" && lastResult.matched_prompt && (
                  <div className="flex items-start gap-2 rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-xs text-emerald-200">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    <div>
                      <span className="font-semibold">Matched Cached Prompt:</span>{" "}
                      <span className="italic text-emerald-100">
                        &ldquo;{lastResult.matched_prompt}&rdquo;
                      </span>
                    </div>
                  </div>
                )}

                {lastResult.fallback_reason && (
                  <div className="flex items-start gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 px-3 py-2 text-xs text-amber-200">
                    <Flame className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                    <div>
                      <span className="font-semibold">Auto-Failover Triggered:</span>{" "}
                      {lastResult.fallback_reason}
                    </div>
                  </div>
                )}

                {/* Response Body */}
                <div className="rounded-lg border border-white/10 bg-[#060911] p-3.5">
                  <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-500">
                    <span>Gateway Response</span>
                    <span className="font-mono">
                      {lastResult.tokens_prompt + lastResult.tokens_completion} tokens billed
                    </span>
                  </div>
                  <pre className="max-h-52 overflow-y-auto whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-200">
                    {lastResult.response}
                  </pre>
                </div>
              </div>
            ) : (
              <div className="flex h-full min-h-[300px] flex-col items-center justify-center text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-full border border-white/10 bg-white/[0.03] text-slate-400">
                  <ArrowRight className="h-5 w-5" />
                </div>
                <p className="mt-3 text-sm font-medium text-slate-200">
                  Ready to inspect live routing &amp; caching
                </p>
                <p className="mt-1 max-w-sm text-xs text-slate-400">
                  Send a prompt on the left or click{" "}
                  <strong className="text-emerald-400">1-Click Live Benchmark</strong>{" "}
                  above to see semantic hits, complexity routing, and 429 failover in
                  action.
                </p>
              </div>
            )}
          </div>
        </section>

        {/* Live Request Trace Table & Cache Inspector */}
        <section className="rounded-xl border border-white/10 bg-[#0b101b]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-5 py-3.5">
            <div className="flex items-center gap-2">
              <button
                onClick={() => setActiveTab("traces")}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === "traces"
                    ? "bg-white/10 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Live Request Traces ({traces.length})
              </button>
              <button
                onClick={() => setActiveTab("cache")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === "cache"
                    ? "bg-white/10 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Database className="h-3.5 w-3.5" />
                Semantic Cache Store ({cacheEntries.length})
              </button>
            </div>
            <button
              onClick={refreshAll}
              className="inline-flex items-center gap-1.5 font-mono text-[11px] text-slate-400 hover:text-white"
            >
              <RefreshCw className="h-3 w-3" />
              Refresh
            </button>
          </div>

          {activeTab === "traces" ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 bg-[#060911]/60 font-mono text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Prompt</th>
                    <th className="px-4 py-3">Route Taken</th>
                    <th className="px-4 py-3">Similarity</th>
                    <th className="px-4 py-3">Model Used</th>
                    <th className="px-4 py-3 text-right">Latency</th>
                    <th className="px-4 py-3 text-right">Tokens Saved</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {traces.length === 0 ? (
                    <tr>
                      <td
                        colSpan={6}
                        className="px-4 py-10 text-center text-xs text-slate-500"
                      >
                        No requests traced yet. Run a query or click{" "}
                        <span className="text-emerald-400">1-Click Live Benchmark</span>.
                      </td>
                    </tr>
                  ) : (
                    traces.map((t) => (
                      <tr
                        key={t.id}
                        className="transition hover:bg-white/[0.02]"
                      >
                        <td className="max-w-md px-4 py-3">
                          <div className="truncate font-medium text-slate-200" title={t.prompt}>
                            {t.prompt}
                          </div>
                          <div className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                            id:{t.id} · complexity:{t.complexity_score.toFixed(2)}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3">
                          <StatusBadge status={t.status} />
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 font-mono text-slate-300">
                          {t.similarity_score > 0 ? t.similarity_score.toFixed(3) : "—"}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 font-mono text-slate-300">
                          {t.model_used}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-right font-mono">
                          <span
                            className={
                              t.status === "CACHE_HIT"
                                ? "font-semibold text-emerald-400"
                                : "text-slate-200"
                            }
                          >
                            {t.latency_ms.toFixed(1)}ms
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-right font-mono">
                          {t.tokens_saved > 0 ? (
                            <span className="text-amber-300">+{t.tokens_saved}</span>
                          ) : (
                            <span className="text-slate-500">0</span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/10 bg-[#060911]/60 font-mono text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Cached Prompt</th>
                    <th className="px-4 py-3">Tier / Model</th>
                    <th className="px-4 py-3 text-right">Hits</th>
                    <th className="px-4 py-3 text-right">Tokens</th>
                    <th className="px-4 py-3 text-right">TTL Left</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {cacheEntries.length === 0 ? (
                    <tr>
                      <td
                        colSpan={5}
                        className="px-4 py-10 text-center text-xs text-slate-500"
                      >
                        Semantic cache is empty.
                      </td>
                    </tr>
                  ) : (
                    cacheEntries.map((entry) => (
                      <tr key={entry.id} className="hover:bg-white/[0.02]">
                        <td className="max-w-md px-4 py-3">
                          <div className="truncate font-medium text-slate-200">
                            {entry.prompt}
                          </div>
                          <div className="mt-0.5 truncate text-[11px] text-slate-500">
                            {entry.response_preview}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 font-mono text-slate-300">
                          {entry.route} · {entry.model}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-emerald-400">
                          {entry.hit_count}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-slate-300">
                          {entry.tokens_used}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-slate-400">
                          {entry.ttl_remaining_s}s
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
