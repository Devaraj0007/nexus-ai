"use client";

/**
 * Workflow Center (phase 12, steps 32, 36, 48).
 *
 * The list, the detail, the run controls and the history — everything the spec
 * asks the frontend to show: name, status, trigger, current step, progress,
 * risk, permissions, verification, error, recovery and artifacts.
 *
 * Two conventions carried over from `TaskCenter`, for the same reasons.
 *
 * **A control the backend would refuse is not offered.** A workflow missing a
 * permission shows a Grant button rather than a Run button that 409s. A draft
 * with validation errors cannot be enabled, so Enable is disabled and the
 * reason is displayed instead of being discovered by clicking.
 *
 * **Nothing here claims more than the backend reported.** A step whose
 * verification came back `unknown` is shown as unknown, not as a tick. That
 * distinction is the whole point of the verification layer, and rounding it up
 * to a green check in the UI would quietly undo it.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Ban,
  CalendarClock,
  CheckCircle2,
  ChevronRight,
  CircleDashed,
  Clock,
  Eye,
  FileOutput,
  Loader2,
  Pause,
  Play,
  Plus,
  Power,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type {
  WorkflowDef,
  WorkflowExplanation,
  WorkflowRun,
  WorkflowStatusReport,
} from "@/types";
import WorkflowBuilder from "./WorkflowBuilder";

const RISK_TONE: Record<string, string> = {
  LOW: "text-signal-ok",
  MEDIUM: "text-signal-warn",
  HIGH: "text-signal-risk",
  CRITICAL: "text-signal-risk",
};

const STATE_TONE: Record<string, string> = {
  completed: "text-signal-ok",
  failed: "text-signal-risk",
  cancelled: "text-slate-500",
  running: "text-cortex",
  paused: "text-signal-warn",
  waiting_for_approval: "text-signal-warn",
  waiting_for_permission: "text-signal-warn",
  recovering: "text-signal-warn",
};

/** Verification is reported exactly as the backend judged it. */
function VerificationMark({ verdict }: { verdict: string }) {
  if (verdict === "pass")
    return <CheckCircle2 className="h-3 w-3 text-signal-ok" aria-label="verified" />;
  if (verdict === "fail")
    return <XCircle className="h-3 w-3 text-signal-risk" aria-label="verification failed" />;
  if (verdict === "skipped")
    return <CircleDashed className="h-3 w-3 text-slate-600" aria-label="skipped" />;
  return (
    <span className="text-[9px] uppercase text-slate-500" title="Nothing could confirm this step">
      {verdict}
    </span>
  );
}

function RunRow({ run, onAction }: { run: WorkflowRun; onAction: (fn: () => Promise<unknown>) => void }) {
  const done = run.completed_steps.length;
  const total = run.total_steps ?? done;
  const live = !["completed", "failed", "cancelled"].includes(run.state);

  return (
    <li className="rounded-lg border border-white/[0.05] bg-void-850/40 px-3 py-2">
      <div className="flex items-center gap-2">
        {run.state === "running" && (
          <Loader2 className="h-3 w-3 shrink-0 animate-spin text-cortex" aria-hidden />
        )}
        <span className="min-w-0 flex-1 truncate text-xs text-slate-300">
          {run.workflow_name ?? run.workflow_id}
        </span>
        <span className={`shrink-0 text-[10px] uppercase ${STATE_TONE[run.state] ?? "text-slate-500"}`}>
          {run.state.replace(/_/g, " ")}
        </span>
      </div>

      <div className="mt-1 flex items-center gap-2">
        <div className="h-1 flex-1 overflow-hidden rounded-full bg-white/5">
          <div
            className="h-full rounded-full bg-cortex transition-all"
            style={{ width: `${total ? (done / total) * 100 : 0}%` }}
          />
        </div>
        <span className="shrink-0 text-[10px] text-slate-600">
          {done}/{total || "?"}
        </span>
      </div>

      {run.current_step && live && (
        <p className="mt-1 text-[10px] text-slate-500">Current step: {run.current_step}</p>
      )}
      {run.reason && <p className="mt-0.5 text-[10px] text-slate-600">Started by {run.reason}</p>}
      {run.error && <p className="mt-1 text-[10px] text-signal-risk">{run.error}</p>}

      {live && (
        <div className="mt-1.5 flex items-center gap-1">
          {run.state === "running" && (
            <button
              onClick={() => onAction(() => api.pauseRun(run.execution_id))}
              className="focus-ring flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-slate-200"
            >
              <Pause className="h-3 w-3" /> Pause
            </button>
          )}
          {run.state === "paused" && (
            <button
              onClick={() => onAction(() => api.resumeRun(run.execution_id))}
              className="focus-ring flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-signal-ok"
            >
              <Play className="h-3 w-3" /> Resume
            </button>
          )}
          <button
            onClick={() => onAction(() => api.cancelRun(run.execution_id))}
            className="focus-ring flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-signal-risk"
          >
            <Ban className="h-3 w-3" /> Cancel
          </button>
        </div>
      )}
    </li>
  );
}

function Detail({
  workflowId,
  onAction,
  onEdit,
  onDeleted,
}: {
  workflowId: string;
  onAction: (fn: () => Promise<unknown>) => void;
  onEdit: () => void;
  onDeleted: () => void;
}) {
  const [workflow, setWorkflow] = useState<WorkflowDef | null>(null);
  const [history, setHistory] = useState<WorkflowRun[]>([]);
  const revision = useNexusStore((s) => s.workflowRevision);

  const load = useCallback(async () => {
    try {
      const [definition, past] = await Promise.all([
        api.workflow(workflowId),
        api.workflowHistory(workflowId, 20),
      ]);
      setWorkflow(definition);
      setHistory(past.history.slice().reverse());
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, [workflowId]);

  useEffect(() => {
    void load();
  }, [load, revision]);

  if (!workflow) {
    return <p className="p-3 text-[11px] text-slate-600">Loading…</p>;
  }

  const explanation = workflow.explanation as WorkflowExplanation | undefined;
  const outstanding = workflow.required_permissions.filter(
    (p) => !workflow.approved_permissions.includes(p),
  );
  const invalid = workflow.validation && !workflow.validation.valid;

  return (
    <div className="space-y-3">
      <div>
        <div className="flex items-center gap-2">
          <h3 className="min-w-0 flex-1 truncate text-sm text-slate-200">{workflow.name}</h3>
          <span className={`shrink-0 text-[10px] uppercase ${RISK_TONE[workflow.risk]}`}>
            {workflow.risk}
          </span>
          <span className="shrink-0 rounded border border-white/10 px-1.5 py-0.5 text-[10px] uppercase text-slate-400">
            {workflow.status}
          </span>
        </div>
        <p className="mt-0.5 text-[11px] text-slate-500">v{workflow.version}</p>
      </div>

      {/* Step 36: a plain, structural account. */}
      {explanation?.summary && (
        <p className="rounded-lg border border-white/[0.05] bg-void-850/40 px-2.5 py-2 text-[11px] leading-relaxed text-slate-400">
          {explanation.summary}
        </p>
      )}

      {invalid && (
        <div className="rounded-lg border border-signal-risk/30 bg-signal-risk/[0.06] px-2.5 py-2">
          <div className="flex items-center gap-1.5">
            <AlertTriangle className="h-3 w-3 text-signal-risk" aria-hidden />
            <span className="text-[11px] text-signal-risk">Cannot be enabled</span>
          </div>
          <ul className="mt-1 space-y-0.5">
            {workflow.validation?.errors.map((issue, i) => (
              <li key={i} className="text-[10px] text-slate-400">
                {issue.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {outstanding.length > 0 && (
        <div className="rounded-lg border border-signal-warn/30 bg-signal-warn/[0.06] px-2.5 py-2">
          <p className="text-[11px] text-signal-warn">
            Needs your permission: {outstanding.join(", ")}
          </p>
          <button
            onClick={() =>
              onAction(() => api.grantWorkflowPermissions(workflowId, workflow.required_permissions))
            }
            className="focus-ring mt-1.5 rounded bg-signal-warn/20 px-2 py-1 text-[10px] text-signal-warn hover:bg-signal-warn/30"
          >
            Grant these permissions
          </button>
        </div>
      )}

      {/* ---- steps ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
          Steps ({workflow.steps.length})
        </p>
        <ol className="space-y-1">
          {workflow.steps.map((step, i) => (
            <li
              key={step.step_id}
              className="flex items-center gap-2 rounded border border-white/[0.04] bg-void-850/30 px-2 py-1.5"
            >
              <span className="w-4 shrink-0 text-[10px] text-slate-600">{i + 1}</span>
              <div className="min-w-0 flex-1">
                <p className="truncate text-[11px] text-slate-300">
                  {step.description || step.action}
                </p>
                <p className="truncate text-[10px] text-slate-600">
                  {step.kind === "approval" ? "waits for you" : step.action}
                  {step.depends_on.length ? ` · after ${step.depends_on.join(", ")}` : ""}
                  {step.verification?.method !== "none"
                    ? ` · checked by ${step.verification.method.replace(/_/g, " ")}`
                    : " · no automatic check"}
                </p>
              </div>
              <span className={`shrink-0 text-[10px] uppercase ${RISK_TONE[step.risk]}`}>
                {step.risk}
              </span>
            </li>
          ))}
        </ol>
      </div>

      {/* ---- controls (step 32) ---- */}
      <div className="flex flex-wrap items-center gap-1.5 border-t border-white/[0.05] pt-2">
        <button
          onClick={() => onAction(() => api.runWorkflow(workflowId))}
          disabled={Boolean(invalid) || outstanding.length > 0}
          className="focus-ring flex items-center gap-1 rounded bg-cortex/20 px-2.5 py-1 text-[11px] text-cortex hover:bg-cortex/30 disabled:opacity-40"
        >
          <Play className="h-3 w-3" /> Run now
        </button>
        <button
          onClick={() => onAction(() => api.dryRunWorkflow(workflowId))}
          className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-white/5"
        >
          <Eye className="h-3 w-3" /> Dry run
        </button>
        {workflow.status === "enabled" ? (
          <button
            onClick={() => onAction(() => api.disableWorkflow(workflowId))}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-warn hover:bg-white/5"
          >
            <Power className="h-3 w-3" /> Disable
          </button>
        ) : (
          <button
            onClick={() => onAction(() => api.enableWorkflow(workflowId))}
            disabled={Boolean(invalid) || outstanding.length > 0}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-ok hover:bg-white/5 disabled:opacity-40"
          >
            <Power className="h-3 w-3" /> Enable
          </button>
        )}
        <button
          onClick={onEdit}
          className="focus-ring rounded border border-white/10 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-white/5"
        >
          Edit
        </button>
        <button
          onClick={() => onAction(async () => {
            await api.deleteWorkflow(workflowId);
            onDeleted();
          })}
          className="focus-ring flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:text-signal-risk"
        >
          <Trash2 className="h-3 w-3" /> Delete
        </button>
      </div>

      {/* ---- history (step 25) ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
          History ({history.length})
        </p>
        {history.length === 0 ? (
          <p className="text-[11px] text-slate-600">It has not run yet.</p>
        ) : (
          <ul className="space-y-1">
            {history.map((run) => (
              <li
                key={run.execution_id}
                className="rounded border border-white/[0.04] bg-void-850/30 px-2 py-1.5"
              >
                <div className="flex items-center gap-2">
                  <span className={`text-[10px] uppercase ${STATE_TONE[run.state] ?? "text-slate-500"}`}>
                    {run.state}
                  </span>
                  <span className="flex-1 truncate text-[10px] text-slate-600">
                    {run.finished_at?.slice(0, 19).replace("T", " ")} · {run.triggered_by}
                  </span>
                </div>
                {run.error && <p className="mt-0.5 text-[10px] text-signal-risk">{run.error}</p>}

                <ul className="mt-1 space-y-0.5">
                  {run.completed_steps.map((result) => (
                    <li key={result.step_id} className="flex items-center gap-1.5">
                      <VerificationMark verdict={result.verification} />
                      <span className="min-w-0 flex-1 truncate text-[10px] text-slate-500">
                        {result.step_id}
                        {result.attempts > 1 ? ` (${result.attempts} attempts)` : ""}
                        {result.skipped ? " — skipped" : ""}
                      </span>
                      <span className="shrink-0 text-[10px] text-slate-700">
                        {result.duration_ms}ms
                      </span>
                    </li>
                  ))}
                </ul>

                {run.artifacts.length > 0 && (
                  <div className="mt-1 flex flex-wrap gap-1">
                    {run.artifacts.map((artifact, i) => (
                      <span
                        key={i}
                        className="flex items-center gap-1 rounded bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-500"
                        title={artifact.value}
                      >
                        <FileOutput className="h-2.5 w-2.5" />
                        {artifact.type}
                      </span>
                    ))}
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

export default function WorkflowPanel() {
  const [workflows, setWorkflows] = useState<WorkflowDef[]>([]);
  const [status, setStatus] = useState<WorkflowStatusReport | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [building, setBuilding] = useState(false);
  const [editing, setEditing] = useState<string | undefined>(undefined);
  const [busy, setBusy] = useState(false);
  const revision = useNexusStore((s) => s.workflowRevision);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const refresh = useCallback(async () => {
    try {
      const [list, report] = await Promise.all([api.workflows(), api.workflowStatus()]);
      setWorkflows(list.workflows);
      setStatus(report);
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh, revision]);

  const onAction = useCallback(
    (fn: () => Promise<unknown>) => {
      setBusy(true);
      void fn()
        .then(() => refresh())
        .catch((error) =>
          pushNotification({
            tone: "error",
            title: "That did not work",
            body: error instanceof Error ? error.message : String(error),
          }),
        )
        .finally(() => setBusy(false));
    },
    [refresh, pushNotification],
  );

  const missed = status?.missed_runs ?? [];
  const activeRuns = status?.active_runs ?? [];

  const nextRuns = useMemo(
    () =>
      (status?.schedules ?? [])
        .filter((s) => s.active && s.next_run)
        .sort((a, b) => a.next_run.localeCompare(b.next_run))
        .slice(0, 3),
    [status],
  );

  if (building || editing !== undefined) {
    return (
      <WorkflowBuilder
        workflowId={editing}
        onSaved={(id) => {
          setSelected(id);
          void refresh();
        }}
        onClose={() => {
          setBuilding(false);
          setEditing(undefined);
          void refresh();
        }}
      />
    );
  }

  return (
    <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-hidden lg:grid-cols-2">
      {/* ---- list ---- */}
      <section
        aria-label="Workflows"
        className="scrollbar-thin flex min-h-0 flex-col overflow-y-auto rounded-xl border border-white/[0.06] bg-void-900/50 p-3"
      >
        <header className="mb-2 flex items-center gap-2">
          <CalendarClock className="h-4 w-4 text-cortex" aria-hidden />
          <h2 className="flex-1 text-xs font-semibold uppercase tracking-wider text-slate-300">
            Workflows
          </h2>
          {busy && <Loader2 className="h-3 w-3 animate-spin text-cortex" aria-hidden />}
          <button
            onClick={() => setBuilding(true)}
            className="focus-ring flex items-center gap-1 rounded bg-cortex/15 px-2 py-1 text-[10px] text-cortex hover:bg-cortex/25"
          >
            <Plus className="h-3 w-3" /> New
          </button>
        </header>

        {missed.length > 0 && (
          <div className="mb-2 rounded-lg border border-signal-warn/30 bg-signal-warn/[0.06] px-2.5 py-2">
            <p className="text-[11px] text-signal-warn">
              {missed.length} scheduled run(s) were missed while Nexus was not running.
            </p>
            <p className="mt-0.5 text-[10px] text-slate-500">
              They were skipped rather than started late. Run them by hand if you still want them.
            </p>
          </div>
        )}

        {activeRuns.length > 0 && (
          <div className="mb-2">
            <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
              Running now ({activeRuns.length}/{status?.max_concurrent})
            </p>
            <ul className="space-y-1">
              {activeRuns.map((run) => (
                <RunRow key={run.execution_id} run={run} onAction={onAction} />
              ))}
            </ul>
          </div>
        )}

        {nextRuns.length > 0 && (
          <div className="mb-2 rounded-lg border border-white/[0.05] px-2.5 py-2">
            <p className="mb-1 flex items-center gap-1 text-[10px] uppercase tracking-wider text-slate-500">
              <Clock className="h-3 w-3" /> Next scheduled
            </p>
            {nextRuns.map((s) => (
              <p key={s.workflow_id} className="text-[10px] text-slate-500">
                {s.name} — {s.next_run.slice(0, 16).replace("T", " ")}
              </p>
            ))}
          </div>
        )}

        <ul className="space-y-1">
          {workflows.map((w) => (
            <li key={w.workflow_id}>
              <button
                onClick={() => setSelected(w.workflow_id)}
                aria-current={selected === w.workflow_id ? "true" : undefined}
                className={`focus-ring w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                  selected === w.workflow_id
                    ? "border-cortex/40 bg-cortex/[0.06]"
                    : "border-white/[0.05] bg-void-850/40 hover:border-white/10"
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className="min-w-0 flex-1 truncate text-xs text-slate-300">{w.name}</span>
                  {w.valid === false && (
                    <AlertTriangle className="h-3 w-3 shrink-0 text-signal-risk" aria-label="invalid" />
                  )}
                  <span className={`shrink-0 text-[10px] uppercase ${RISK_TONE[w.risk]}`}>
                    {w.risk}
                  </span>
                  <span className="shrink-0 rounded border border-white/10 px-1 text-[9px] uppercase text-slate-500">
                    {w.status}
                  </span>
                  <ChevronRight className="h-3 w-3 shrink-0 text-slate-600" aria-hidden />
                </div>
                {typeof w.explanation === "string" && (
                  <p className="mt-0.5 truncate text-[10px] text-slate-600">{w.explanation}</p>
                )}
              </button>
            </li>
          ))}
        </ul>

        {workflows.length === 0 && (
          <p className="rounded-lg border border-dashed border-white/[0.06] py-6 text-center text-[11px] text-slate-600">
            No workflows yet. Create one, or describe it in words.
          </p>
        )}
      </section>

      {/* ---- detail ---- */}
      <section
        aria-label="Workflow detail"
        className="scrollbar-thin flex min-h-0 flex-col overflow-y-auto rounded-xl border border-white/[0.06] bg-void-900/50 p-3"
      >
        <AnimatePresence mode="wait">
          <motion.div
            key={selected ?? "none"}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.12 }}
          >
            {selected ? (
              <Detail
                workflowId={selected}
                onAction={onAction}
                onEdit={() => setEditing(selected)}
                onDeleted={() => setSelected(null)}
              />
            ) : (
              <p className="py-8 text-center text-[11px] text-slate-600">
                Select a workflow to see its steps, permissions and history.
              </p>
            )}
          </motion.div>
        </AnimatePresence>
      </section>
    </div>
  );
}
