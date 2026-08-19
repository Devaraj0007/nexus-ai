"use client";

/**
 * Nexus Execution View (phase 15, steps 23, 24).
 *
 * One screen for one execution: the task, the state, the plan, the capability
 * being used, the device, the risk, the permission, the current action, the
 * verification, any recovery, and the final result — plus the timeline that
 * shows the pipeline in the order it actually ran.
 *
 * Three rules this panel keeps, and they are the reason it looks the way it
 * does rather than showing more.
 *
 * **No chain of thought.** The backend never puts the model's narration into
 * the context, the events or the result, so there is nothing here to leak. What
 * is displayed is what happened: a stage, a capability, a verdict.
 *
 * **Nothing is rounded up.** An execution whose verification came back UNKNOWN
 * says UNKNOWN. Turning that into a tick would quietly undo the layer that
 * exists to tell "it worked" apart from "it claimed to work".
 *
 * **A control the backend would refuse is not offered as though it would
 * work.** Pause is shown while an execution is live, and when the backend
 * answers PAUSE_UNSUPPORTED that answer is displayed rather than swallowed —
 * a pause button that silently does nothing is worse than one that says no.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Ban,
  Boxes,
  CheckCircle2,
  CircleDashed,
  Cpu,
  HelpCircle,
  Laptop,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Timer,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type {
  KernelExecution,
  KernelResult,
  KernelStepRecord,
  KernelTimelineEntry,
} from "@/types";

/** The canonical pipeline, in order. Drives the timeline rail. */
const PIPELINE: Array<{ key: string; label: string }> = [
  { key: "context_building", label: "Context" },
  { key: "intent_analysis", label: "Intent" },
  { key: "planning", label: "Plan" },
  { key: "capability_resolution", label: "Capability" },
  { key: "policy_check", label: "Policy" },
  { key: "waiting_for_permission", label: "Permission" },
  { key: "executing", label: "Execute" },
  { key: "observing", label: "Observe" },
  { key: "verifying", label: "Verify" },
  { key: "recovering", label: "Recover" },
  { key: "completed", label: "Result" },
];

const STATE_TONE: Record<string, string> = {
  COMPLETED: "text-signal-ok",
  FAILED: "text-signal-risk",
  CANCELLED: "text-slate-500",
  EXECUTING: "text-cortex",
  RECOVERING: "text-signal-warn",
  WAITING_FOR_PERMISSION: "text-signal-warn",
};

const STATUS_TONE: Record<string, string> = {
  SUCCESS: "text-signal-ok",
  PARTIAL_SUCCESS: "text-signal-warn",
  FAILED: "text-signal-risk",
  BLOCKED: "text-signal-risk",
  TIMEOUT: "text-signal-warn",
  CANCELLED: "text-slate-500",
};

const RISK_LABEL = ["SAFE", "MODERATE", "SENSITIVE", "HIGH RISK"];
const RISK_TONE = [
  "text-signal-ok",
  "text-slate-300",
  "text-signal-warn",
  "text-signal-risk",
];

const LIVE_STATES = new Set([
  "CREATED", "CONTEXT_BUILDING", "INTENT_ANALYSIS", "PLANNING",
  "CAPABILITY_RESOLUTION", "POLICY_CHECK", "WAITING_FOR_PERMISSION",
  "READY", "EXECUTING", "OBSERVING", "VERIFYING", "RECOVERING",
]);

/** Verification is shown exactly as the backend judged it. */
function VerificationMark({ verdict }: { verdict: string }) {
  if (verdict === "PASS")
    return <CheckCircle2 className="h-3 w-3 text-signal-ok" aria-label="verified" />;
  if (verdict === "FAIL")
    return <XCircle className="h-3 w-3 text-signal-risk" aria-label="verification failed" />;
  if (verdict === "TIMEOUT")
    return <Timer className="h-3 w-3 text-signal-warn" aria-label="verification timed out" />;
  return (
    <HelpCircle
      className="h-3 w-3 text-slate-500"
      aria-label="nothing could confirm this"
    />
  );
}

function Field({
  label,
  value,
  tone = "text-slate-300",
  icon: Icon,
}: {
  label: string;
  value: string;
  tone?: string;
  icon?: typeof Cpu;
}) {
  return (
    <div className="rounded-lg border border-white/[0.05] bg-void-850/40 px-2.5 py-1.5">
      <p className="text-[9px] uppercase tracking-wide text-slate-600">{label}</p>
      <p className={`mt-0.5 flex items-center gap-1 truncate text-[11px] ${tone}`}>
        {Icon && <Icon className="h-3 w-3 shrink-0" aria-hidden />}
        {value || "—"}
      </p>
    </div>
  );
}

/** The pipeline rail: which stages ran, and where it stopped. */
function Timeline({
  entries,
  state,
}: {
  entries: KernelTimelineEntry[];
  state: string;
}) {
  const reached = useMemo(() => {
    const seen = new Map<string, KernelTimelineEntry>();
    for (const entry of entries) {
      // Keep the last visit to a stage: a retried step visits some twice, and
      // the outcome that matters is the one it ended on.
      seen.set(entry.stage, entry);
    }
    return seen;
  }, [entries]);

  const failedAt = entries.find((e) => !e.ok)?.stage;

  return (
    <ol className="flex flex-wrap items-stretch gap-1">
      {PIPELINE.map(({ key, label }) => {
        const entry = reached.get(key);
        const visited = Boolean(entry);
        const failed = key === failedAt || (entry && !entry.ok);
        const current = state.toLowerCase() === key;
        return (
          <li
            key={key}
            title={entry?.message ?? "not reached"}
            className={[
              "flex min-w-[74px] flex-1 flex-col gap-0.5 rounded-lg border px-2 py-1.5 transition-colors",
              failed
                ? "border-signal-risk/30 bg-signal-risk/5"
                : visited
                  ? "border-cortex/25 bg-cortex/5"
                  : "border-white/[0.04] bg-void-850/30",
            ].join(" ")}
          >
            <span
              className={[
                "text-[9px] uppercase tracking-wide",
                failed
                  ? "text-signal-risk"
                  : visited
                    ? "text-cortex"
                    : "text-slate-600",
              ].join(" ")}
            >
              {label}
            </span>
            <span className="flex items-center gap-1 text-[10px] text-slate-500">
              {current && LIVE_STATES.has(state) ? (
                <Loader2 className="h-2.5 w-2.5 animate-spin text-cortex" aria-hidden />
              ) : visited ? (
                failed ? (
                  <XCircle className="h-2.5 w-2.5 text-signal-risk" aria-hidden />
                ) : (
                  <CheckCircle2 className="h-2.5 w-2.5 text-signal-ok" aria-hidden />
                )
              ) : (
                <CircleDashed className="h-2.5 w-2.5 text-slate-700" aria-hidden />
              )}
              {entry ? `${entry.duration_ms || ""}` : ""}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

function StepRow({ step }: { step: KernelStepRecord }) {
  const tone =
    step.status === "SUCCESS"
      ? "text-signal-ok"
      : step.status === "BLOCKED"
        ? "text-signal-risk"
        : step.status === "SKIPPED"
          ? "text-slate-500"
          : "text-signal-warn";

  return (
    <li className="rounded-lg border border-white/[0.05] bg-void-850/40 px-2.5 py-1.5">
      <div className="flex items-center gap-2">
        <VerificationMark verdict={step.verification} />
        <span className="min-w-0 flex-1 truncate text-[11px] text-slate-300">
          {step.description || step.capability}
        </span>
        <span className={`shrink-0 text-[9px] uppercase ${tone}`}>{step.status}</span>
      </div>
      <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-[10px] text-slate-600">
        <span className="font-mono">{step.capability}</span>
        <span>· {step.provider.replace(/_/g, " ")}</span>
        <span>· {step.target}</span>
        <span className={RISK_TONE[step.risk] ?? "text-slate-500"}>
          · {RISK_LABEL[step.risk] ?? "?"}
        </span>
        {step.duration_ms > 0 && <span>· {step.duration_ms} ms</span>}
        {step.attempts > 1 && (
          <span className="text-signal-warn">· attempt {step.attempts}</span>
        )}
      </div>
      {step.verification_detail && step.verification !== "PASS" && (
        <p className="mt-0.5 text-[10px] text-slate-500">{step.verification_detail}</p>
      )}
      {step.error && <p className="mt-0.5 text-[10px] text-signal-risk">{step.error}</p>}
    </li>
  );
}

export default function KernelPanel() {
  const revision = useNexusStore((s) => s.kernelRevision);
  const followed = useNexusStore((s) => s.kernelExecutionId);
  const setFollowed = useNexusStore((s) => s.setKernelExecution);

  const [active, setActive] = useState<KernelExecution[]>([]);
  const [history, setHistory] = useState<KernelResult[]>([]);
  const [detail, setDetail] = useState<KernelExecution | null>(null);
  const [timeline, setTimeline] = useState<KernelTimelineEntry[]>([]);
  const [result, setResult] = useState<KernelResult | null>(null);
  const [command, setCommand] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");

  const load = useCallback(async () => {
    try {
      const data = await api.kernelExecutions(25);
      setActive(data.active);
      setHistory(data.history);
      if (!followed && data.active.length) setFollowed(data.active[0].execution_id);
    } catch {
      /* the socket will bring it back */
    }
  }, [followed, setFollowed]);

  const loadDetail = useCallback(async (executionId: string) => {
    try {
      const [execution, trail] = await Promise.all([
        api.kernelExecution(executionId),
        api.kernelTimeline(executionId),
      ]);
      setDetail(execution);
      setTimeline(trail.timeline ?? []);
    } catch {
      setDetail(null);
    }
    try {
      setResult(await api.kernelResult(executionId));
    } catch {
      setResult(null);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, revision]);

  useEffect(() => {
    if (followed) void loadDetail(followed);
  }, [followed, loadDetail, revision]);

  const run = async () => {
    const text = command.trim();
    if (!text || busy) return;
    setBusy(true);
    setNotice("");
    try {
      const response = await api.kernelExecute({ request: text, source: "text" });
      if (response.execution_id) setFollowed(response.execution_id);
      if (response.warnings?.length) setNotice(response.warnings[0]);
      setCommand("");
    } catch (error) {
      setNotice(String(error));
    } finally {
      setBusy(false);
    }
  };

  const control = async (fn: () => Promise<{ reason?: string } | Record<string, unknown>>) => {
    setBusy(true);
    try {
      const outcome = (await fn()) as { reason?: string };
      if (outcome?.reason === "PAUSE_UNSUPPORTED") {
        setNotice("This execution cannot be paused — there is no safe boundary left.");
      } else if (outcome?.reason) {
        setNotice(outcome.reason);
      }
    } catch (error) {
      setNotice(String(error));
    } finally {
      setBusy(false);
      await load();
      if (followed) await loadDetail(followed);
    }
  };

  const state = detail?.state ?? result?.state ?? "";
  const live = LIVE_STATES.has(state);
  const currentStep = detail?.steps?.length ?? 0;
  const totalSteps = detail?.plan?.steps?.length ?? 0;
  const activeCapability =
    detail?.plan?.steps?.[Math.min(currentStep, Math.max(totalSteps - 1, 0))]?.capability ?? "";

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto">
      {/* ---- run controls ------------------------------------------- */}
      <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
        <div className="mb-2 flex items-center gap-2">
          <Cpu className="h-3.5 w-3.5 text-cortex" aria-hidden />
          <h2 className="text-xs font-medium text-slate-200">Execution</h2>
          <span className="text-[10px] text-slate-600">
            one pipeline: intent → plan → policy → execute → verify
          </span>
        </div>

        <div className="flex items-center gap-2">
          <input
            value={command}
            onChange={(e) => setCommand(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && void run()}
            placeholder="Ask Nexus to do something…"
            className="focus-ring min-w-0 flex-1 rounded-lg border border-white/[0.06] bg-void-850/60 px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-600"
          />
          <button
            onClick={() => void run()}
            disabled={busy || !command.trim()}
            className="focus-ring flex items-center gap-1 rounded-lg bg-cortex/15 px-2.5 py-1.5 text-[11px] text-cortex hover:bg-cortex/25 disabled:opacity-40"
          >
            <Play className="h-3 w-3" /> Run
          </button>
          <button
            onClick={() => followed && void control(() => api.kernelPause(followed))}
            disabled={busy || !followed || !live}
            className="focus-ring flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] text-slate-400 hover:text-slate-200 disabled:opacity-30"
          >
            <Pause className="h-3 w-3" /> Pause
          </button>
          <button
            onClick={() => followed && void control(() => api.kernelResume(followed))}
            disabled={busy || !followed}
            className="focus-ring flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] text-slate-400 hover:text-signal-ok disabled:opacity-30"
          >
            <Play className="h-3 w-3" /> Resume
          </button>
          <button
            onClick={() => followed && void control(() => api.kernelCancel(followed))}
            disabled={busy || !followed || !live}
            className="focus-ring flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] text-slate-400 hover:text-signal-risk disabled:opacity-30"
          >
            <Ban className="h-3 w-3" /> Cancel
          </button>
          <button
            onClick={() => void load()}
            className="focus-ring rounded-lg p-1.5 text-slate-500 hover:text-slate-300"
            aria-label="Refresh"
          >
            <RefreshCw className="h-3 w-3" />
          </button>
        </div>

        {notice && (
          <p className="mt-1.5 flex items-start gap-1 text-[10px] text-signal-warn">
            <AlertTriangle className="mt-px h-3 w-3 shrink-0" aria-hidden />
            {notice}
          </p>
        )}
      </section>

      {/* ---- the followed execution --------------------------------- */}
      {detail ? (
        <>
          <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
            <div className="mb-2 flex items-start gap-2">
              {live && <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-cortex" aria-hidden />}
              <div className="min-w-0 flex-1">
                <p className="truncate text-xs text-slate-200">
                  {detail.plan?.goal || detail.request || detail.kind}
                </p>
                <p className="mt-0.5 font-mono text-[10px] text-slate-600">
                  {detail.execution_id}
                </p>
              </div>
              <span
                className={`shrink-0 text-[10px] uppercase ${STATE_TONE[state] ?? "text-slate-400"}`}
              >
                {state.replace(/_/g, " ")}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
              <Field
                label="Plan"
                value={totalSteps ? `${Math.min(currentStep, totalSteps)}/${totalSteps} steps` : "—"}
                icon={Boxes}
              />
              <Field label="Capability" value={activeCapability} icon={Activity} />
              <Field label="Device" value={detail.device} icon={Laptop} />
              <Field
                label="Risk"
                value={RISK_LABEL[detail.risk] ?? "?"}
                tone={RISK_TONE[detail.risk] ?? "text-slate-300"}
                icon={ShieldCheck}
              />
              <Field
                label="Permission"
                value={
                  state === "WAITING_FOR_PERMISSION"
                    ? "awaiting you"
                    : detail.permissions?.length
                      ? `${detail.permissions.length} required`
                      : "none required"
                }
                tone={state === "WAITING_FOR_PERMISSION" ? "text-signal-warn" : undefined}
              />
              <Field
                label="Verification"
                value={detail.verification}
                tone={
                  detail.verification === "PASS"
                    ? "text-signal-ok"
                    : detail.verification === "FAIL"
                      ? "text-signal-risk"
                      : "text-slate-400"
                }
              />
            </div>

            {detail.policy?.reason && (
              <p className="mt-1.5 text-[10px] text-slate-500">Policy: {detail.policy.reason}</p>
            )}
            {detail.paused && (
              <p className="mt-1 text-[10px] text-signal-warn">
                Paused at a step boundary. Nothing new will start until you resume.
              </p>
            )}
          </section>

          {/* ---- timeline (step 24) --------------------------------- */}
          <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
            <h3 className="mb-2 text-[11px] font-medium text-slate-300">Timeline</h3>
            <Timeline entries={timeline} state={state} />
            {timeline.some((e) => e.stage === "recovery") && (
              <ul className="mt-2 space-y-1">
                {timeline
                  .filter((e) => e.stage === "recovery")
                  .map((entry, index) => (
                    <li
                      key={`${entry.at}-${index}`}
                      className="flex items-start gap-1 text-[10px] text-signal-warn"
                    >
                      <RefreshCw className="mt-px h-2.5 w-2.5 shrink-0" aria-hidden />
                      {entry.message}
                    </li>
                  ))}
              </ul>
            )}
          </section>

          {/* ---- steps ---------------------------------------------- */}
          {detail.steps.length > 0 && (
            <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
              <h3 className="mb-2 text-[11px] font-medium text-slate-300">Actions</h3>
              <ul className="space-y-1">
                {detail.steps.map((step, index) => (
                  <StepRow key={`${step.id}-${index}`} step={step} />
                ))}
              </ul>
            </section>
          )}

          {/* ---- result --------------------------------------------- */}
          {result && (
            <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
              <div className="flex items-center gap-2">
                <h3 className="text-[11px] font-medium text-slate-300">Result</h3>
                <span
                  className={`text-[10px] uppercase ${STATUS_TONE[result.status] ?? "text-slate-400"}`}
                >
                  {result.status.replace(/_/g, " ")}
                </span>
                <span className="text-[10px] text-slate-600">
                  {result.duration_ms} ms · {result.steps.length} action(s) ·{" "}
                  verification {result.verification}
                </span>
              </div>
              {result.errors.length > 0 && (
                <ul className="mt-1 space-y-0.5">
                  {result.errors.map((error, index) => (
                    <li key={index} className="text-[10px] text-signal-risk">
                      {error}
                    </li>
                  ))}
                </ul>
              )}
              {result.artifacts.length > 0 && (
                <p className="mt-1 text-[10px] text-slate-500">
                  {result.artifacts.length} artifact(s):{" "}
                  {result.artifacts.map((a) => a.kind).join(", ")}
                </p>
              )}
            </section>
          )}
        </>
      ) : (
        <p className="rounded-xl border border-white/[0.05] bg-void-900/50 p-4 text-[11px] text-slate-600">
          No execution selected. Run a command above, or pick one from the history.
        </p>
      )}

      {/* ---- everything else ---------------------------------------- */}
      <section className="rounded-xl border border-white/[0.05] bg-void-900/50 p-3">
        <h3 className="mb-2 text-[11px] font-medium text-slate-300">
          Recent executions
        </h3>
        {active.length === 0 && history.length === 0 ? (
          <p className="text-[10px] text-slate-600">Nothing has run through the kernel yet.</p>
        ) : (
          <ul className="space-y-1">
            <AnimatePresence initial={false}>
              {[
                ...active.map((a) => ({
                  id: a.execution_id,
                  label: a.plan?.goal || a.request || a.kind,
                  status: a.state,
                  live: true,
                })),
                ...history.map((h) => ({
                  id: h.execution_id,
                  label: h.goal || h.kind,
                  status: h.status,
                  live: false,
                })),
              ]
                .filter((row, index, rows) => rows.findIndex((r) => r.id === row.id) === index)
                .slice(0, 20)
                .map((row) => (
                  <motion.li
                    key={row.id}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <button
                      onClick={() => setFollowed(row.id)}
                      className={[
                        "focus-ring flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left transition-colors",
                        row.id === followed
                          ? "border-cortex/25 bg-cortex/5"
                          : "border-white/[0.04] bg-void-850/30 hover:border-white/[0.08]",
                      ].join(" ")}
                    >
                      {row.live && (
                        <Loader2 className="h-3 w-3 shrink-0 animate-spin text-cortex" aria-hidden />
                      )}
                      <span className="min-w-0 flex-1 truncate text-[11px] text-slate-300">
                        {row.label}
                      </span>
                      <span
                        className={`shrink-0 text-[9px] uppercase ${
                          STATUS_TONE[row.status] ?? STATE_TONE[row.status] ?? "text-slate-500"
                        }`}
                      >
                        {row.status.replace(/_/g, " ")}
                      </span>
                    </button>
                  </motion.li>
                ))}
            </AnimatePresence>
          </ul>
        )}
      </section>
    </div>
  );
}
