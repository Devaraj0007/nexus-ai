"use client";

/**
 * The intelligence layer, made visible (phase 11, steps 23 and 24).
 *
 * This is the panel that answers "what does Nexus actually know right now" —
 * which models exist and whether any are trained, where inference is routed and
 * why, what the remote provider is costing, which applications it has profiles
 * for, and how much learning data has accumulated.
 *
 * It shows unbuilt things as unbuilt. Every model currently reports
 * MODEL_NOT_AVAILABLE and the dataset reports that it is too small to train on,
 * and both are displayed plainly rather than dressed up — a status panel that
 * flatters the system it monitors is worse than no panel.
 *
 * No chain-of-thought, per the spec: this is capability and cost, not
 * reasoning.
 */

import { Brain, Cpu, Database, Layers, RefreshCw, Route } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";

type ModelInfo = {
  name: string;
  version: string;
  kind: string;
  description: string;
  status: string;
};

type RouteInfo = {
  destination: string;
  reason: string;
  data_class: string;
  rejected: Array<{ destination: string; reason: string }>;
};

type ProviderUsage = {
  provider: string;
  calls: number;
  failures: number;
  failure_rate: number;
  average_latency_ms: number;
  last_model: string;
  last_error: string;
};

type ApplicationProfile = {
  name: string;
  display: string;
  observation_sources: string[];
  action_methods: string[];
  seeded: boolean;
};

type Learning = {
  rows: number;
  trainable: boolean;
  reason: string;
  strategies?: number;
  applications?: number;
  success_rate?: number;
};

type Payload = {
  models: ModelInfo[];
  models_available: string[];
  routing: { local_available: boolean; user_request: RouteInfo; screen: RouteInfo };
  provider_usage: Record<string, ProviderUsage>;
  applications: ApplicationProfile[];
  learning: Learning;
};

const STATUS_TONE: Record<string, string> = {
  ready: "text-signal-ok",
  model_not_available: "text-slate-500",
  loading: "text-signal-warn",
  error: "text-signal-risk",
};

function Section({
  title,
  icon: Icon,
  children,
}: {
  title: string;
  icon: typeof Brain;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border border-white/[0.05] p-2.5">
      <h3 className="mb-2 flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-slate-600">
        <Icon className="h-3 w-3" aria-hidden />
        {title}
      </h3>
      {children}
    </div>
  );
}

export default function IntelligencePanel() {
  const [data, setData] = useState<Payload | null>(null);
  const [loading, setLoading] = useState(false);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setData((await api.intelligence()) as Payload);
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Could not read the intelligence layer",
        body: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setLoading(false);
    }
  }, [pushNotification]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <section
      className="glass flex min-h-0 flex-1 flex-col rounded-xl p-3"
      aria-label="Intelligence layer"
    >
      <header className="mb-2 flex items-center justify-between">
        <h2 className="panel-title">Intelligence</h2>
        <button
          onClick={() => void refresh()}
          disabled={loading}
          className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-200 disabled:opacity-40"
        >
          <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} aria-hidden />
          Refresh
        </button>
      </header>

      {!data ? (
        <p className="px-1 py-3 text-xs text-slate-600">
          {loading ? "Reading…" : "No data."}
        </p>
      ) : (
        <div className="scrollbar-thin min-h-0 flex-1 space-y-2.5 overflow-y-auto">
          <Section title="Models" icon={Brain}>
            {data.models_available.length === 0 && (
              <p className="mb-1.5 text-[11px] text-slate-500">
                No trained model is installed. Every prediction path returns{" "}
                <span className="font-mono text-slate-400">MODEL_NOT_AVAILABLE</span> rather than a
                guess.
              </p>
            )}
            <ul className="space-y-0.5">
              {data.models.map((model) => (
                <li key={model.name} className="flex items-baseline gap-2 text-[11px]">
                  <span className="w-40 shrink-0 truncate font-mono text-slate-300">
                    {model.name}
                  </span>
                  <span className={`w-36 shrink-0 ${STATUS_TONE[model.status] ?? "text-slate-500"}`}>
                    {model.status}
                  </span>
                  <span className="min-w-0 flex-1 truncate text-slate-600">
                    {model.description}
                  </span>
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Inference routing" icon={Route}>
            <p className="mb-1.5 text-[11px] text-slate-500">
              Local model:{" "}
              <span className={data.routing.local_available ? "text-signal-ok" : "text-slate-400"}>
                {data.routing.local_available ? "available" : "not installed"}
              </span>
            </p>
            {(["user_request", "screen"] as const).map((key) => {
              const route = data.routing[key];
              return (
                <div key={key} className="mb-1 text-[11px]">
                  <span className="text-slate-400">{key.replace("_", " ")}</span>
                  {" → "}
                  <span
                    className={
                      route.destination === "none" ? "text-signal-warn" : "text-signal-ok"
                    }
                  >
                    {route.destination}
                  </span>
                  <span className="text-slate-600"> — {route.reason}</span>
                </div>
              );
            })}
            <p className="mt-1 text-[10px] text-slate-600">
              Screen pixels, keystrokes, credentials and the browser session never leave this
              machine.
            </p>
          </Section>

          <Section title="Provider usage" icon={Cpu}>
            {Object.keys(data.provider_usage).length === 0 ? (
              <p className="text-[11px] text-slate-600">No AI calls yet this session.</p>
            ) : (
              <ul className="space-y-0.5">
                {Object.values(data.provider_usage).map((usage) => (
                  <li key={usage.provider} className="flex items-baseline gap-2 text-[11px]">
                    <span className="w-20 shrink-0 text-slate-300">{usage.provider}</span>
                    <span className="w-24 shrink-0 tabular-nums text-slate-400">
                      {usage.calls} call{usage.calls === 1 ? "" : "s"}
                    </span>
                    <span className="w-24 shrink-0 tabular-nums text-slate-400">
                      {usage.average_latency_ms} ms avg
                    </span>
                    <span
                      className={`shrink-0 ${usage.failures ? "text-signal-risk" : "text-slate-600"}`}
                    >
                      {usage.failures} failed
                    </span>
                    <span className="min-w-0 flex-1 truncate text-slate-600">
                      {usage.last_model}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Section>

          <Section title="Application profiles" icon={Layers}>
            <ul className="space-y-0.5">
              {data.applications.map((profile) => (
                <li key={profile.name} className="flex items-baseline gap-2 text-[11px]">
                  <span className="w-28 shrink-0 truncate text-slate-300">
                    {profile.display || profile.name}
                  </span>
                  <span className="min-w-0 flex-1 truncate text-slate-500">
                    {profile.observation_sources.join(" → ") || "—"}
                  </span>
                  <span className="shrink-0 text-[9px] uppercase tracking-wider text-slate-600">
                    {profile.seeded ? "seeded" : "learned"}
                  </span>
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Learning dataset" icon={Database}>
            <p className="text-[11px] text-slate-400">
              {data.learning.rows} task outcome{data.learning.rows === 1 ? "" : "s"} recorded
              {data.learning.strategies !== undefined &&
                ` · ${data.learning.strategies} strategies · ${data.learning.applications} applications`}
              {data.learning.success_rate !== undefined &&
                ` · ${Math.round(data.learning.success_rate * 100)}% succeeded`}
            </p>
            <p
              className={`mt-1 text-[11px] ${data.learning.trainable ? "text-signal-ok" : "text-slate-600"}`}
            >
              {data.learning.trainable
                ? "Enough data to train on."
                : data.learning.reason || "Not yet enough data to train on."}
            </p>
            <p className="mt-1 text-[10px] text-slate-600">
              Outcomes only — tool parameters, page content and transcripts are never recorded.
            </p>
          </Section>
        </div>
      )}
    </section>
  );
}
