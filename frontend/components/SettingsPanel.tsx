"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { NexusConfig, ToolInfo } from "@/types";

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 py-1.5 text-xs">
      <span className="text-slate-500">{label}</span>
      <span className="truncate text-right font-mono text-slate-300">{value}</span>
    </div>
  );
}

export default function SettingsPanel() {
  const config = useNexusStore((s) => s.config);
  const notify = useNexusStore((s) => s.pushNotification);

  const [serverConfig, setServerConfig] = useState<NexusConfig | null>(null);
  const [preferences, setPreferences] = useState<Record<string, unknown>>({});
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [aiHealth, setAiHealth] = useState<{ healthy: boolean; error: string; model: string } | null>(
    null,
  );
  const [checking, setChecking] = useState(false);

  const load = useCallback(async () => {
    try {
      const [settings, toolData] = await Promise.all([api.settings(), api.tools()]);
      setServerConfig(settings.config);
      setPreferences(settings.preferences);
      setTools(toolData.tools);
    } catch (exc) {
      notify({ tone: "error", title: "Could not load settings", body: String(exc) });
    }
  }, [notify]);

  useEffect(() => {
    void load();
  }, [load]);

  async function checkAi() {
    setChecking(true);
    try {
      const health = await api.aiHealth();
      setAiHealth(health);
      notify({
        tone: health.healthy ? "success" : "error",
        title: health.healthy ? "NVIDIA reachable" : "NVIDIA unreachable",
        body: health.healthy ? `Model ${health.model} responded.` : health.error,
      });
    } catch (exc) {
      notify({ tone: "error", title: "Health check failed", body: String(exc) });
    } finally {
      setChecking(false);
    }
  }

  async function togglePreference(key: string, value: unknown) {
    setPreferences((p) => ({ ...p, [key]: value }));
    try {
      const result = await api.updatePreferences({ [key]: value });
      if (result.errors.length) {
        notify({ tone: "warn", title: "Preference rejected", body: result.errors.join("; ") });
        void load();
      }
    } catch (exc) {
      notify({ tone: "error", title: "Could not save", body: String(exc) });
    }
  }

  const active = serverConfig ?? config;
  const byCategory = tools.reduce<Record<string, ToolInfo[]>>((acc, tool) => {
    (acc[tool.category] ??= []).push(tool);
    return acc;
  }, {});

  return (
    <div className="scrollbar-thin min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
      <section className="glass rounded-xl p-4">
        <span className="panel-title">Runtime</span>
        <div className="mt-2 divide-y divide-white/[0.04]">
          <Row
            label="Automation mode"
            value={
              <span
                className={
                  active?.automation_mode === "production"
                    ? "text-signal-warn"
                    : "text-signal-ok"
                }
              >
                {active?.automation_mode ?? "—"}
              </span>
            }
          />
          <Row label="Security level" value={active?.security_level ?? "—"} />
          <Row label="Max steps per plan" value={active?.max_steps ?? "—"} />
          <Row label="Registered tools" value={tools.length || "—"} />
        </div>
        {active?.automation_mode === "test" && (
          <p className="mt-3 flex gap-2 rounded-lg border border-signal-ok/20 bg-signal-ok/5 p-2.5 text-[11px] text-slate-400">
            <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal-ok" />
            Test mode: destructive tools and network access are blocked, and the filesystem is
            confined to the project sandbox. Set NEXUS_AUTOMATION_MODE=production in .env to work
            on real files and the web.
          </p>
        )}
      </section>

      <section className="glass rounded-xl p-4">
        <div className="flex items-center justify-between">
          <span className="panel-title">NVIDIA AI</span>
          <button
            onClick={checkAi}
            disabled={checking}
            className="focus-ring rounded-md border border-white/10 bg-void-800 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-void-750 disabled:opacity-50"
          >
            {checking ? <Loader2 className="h-3 w-3 animate-spin" /> : "Test connection"}
          </button>
        </div>
        <div className="mt-2 divide-y divide-white/[0.04]">
          <Row label="Model" value={active?.nvidia_model ?? "—"} />
          <Row
            label="API key"
            value={
              active?.nvidia_configured ? (
                <span className="text-signal-ok">configured</span>
              ) : (
                <span className="text-signal-warn">not set</span>
              )
            }
          />
          {aiHealth && (
            <Row
              label="Last probe"
              value={
                aiHealth.healthy ? (
                  <span className="text-signal-ok">healthy</span>
                ) : (
                  <span className="text-signal-risk">{aiHealth.error.slice(0, 40)}</span>
                )
              }
            />
          )}
        </div>
        {!active?.nvidia_configured && (
          <p className="mt-3 flex gap-2 rounded-lg border border-signal-warn/20 bg-signal-warn/5 p-2.5 text-[11px] text-slate-400">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-signal-warn" />
            Without NVIDIA_API_KEY, deterministic fast-path commands still work but open-ended
            planning, verification reasoning and summaries are disabled.
          </p>
        )}
      </section>

      <section className="glass rounded-xl p-4">
        <span className="panel-title">Voice</span>
        <div className="mt-2 divide-y divide-white/[0.04]">
          <Row label="Wake word" value={active?.wake_word ?? "—"} />
          <Row label="Speech to text" value={active?.stt_provider ?? "—"} />
          <Row label="Text to speech" value={active?.tts_provider ?? "—"} />
        </div>
        <label className="mt-3 flex cursor-pointer items-center justify-between text-xs">
          <span className="text-slate-400">Speak task results aloud</span>
          <input
            type="checkbox"
            checked={Boolean(preferences.speak_responses ?? true)}
            onChange={(e) => togglePreference("speak_responses", e.target.checked)}
            className="h-4 w-4 rounded border-white/20 bg-void-800 accent-cortex"
          />
        </label>
      </section>

      <section className="glass rounded-xl p-4">
        <span className="panel-title">Workspace roots</span>
        <ul className="mt-2 space-y-1">
          {(active?.workspace_roots ?? []).map((root) => (
            <li key={root} className="break-all font-mono text-[10px] text-slate-500">
              {root}
            </li>
          ))}
        </ul>
        <p className="mt-2 text-[10px] text-slate-600">
          Filesystem tools refuse to write anywhere else, and always refuse system and credential
          locations.
        </p>
      </section>

      <section className="glass rounded-xl p-4">
        <span className="panel-title">Tool registry</span>
        <div className="mt-2 space-y-2.5">
          {Object.entries(byCategory).map(([category, list]) => (
            <div key={category}>
              <p className="text-[10px] uppercase tracking-wider text-slate-600">{category}</p>
              <div className="mt-1 flex flex-wrap gap-1">
                {list.map((tool) => (
                  <span
                    key={tool.name}
                    title={`${tool.description} · ${tool.risk_label}`}
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                      tool.permission_level >= 2
                        ? "border-signal-warn/25 text-signal-warn"
                        : tool.permission_level === 1
                          ? "border-cortex/25 text-cortex/90"
                          : "border-white/[0.07] text-slate-500"
                    }`}
                  >
                    {tool.name}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
