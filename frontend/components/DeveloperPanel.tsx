"use client";

/**
 * Observability / developer view (phase 10.10, 10.16).
 *
 * Enough to debug a failed task without reading server logs: per-step timings,
 * status, retries and errors, plus the reasoning artefacts the backend already
 * records (complexity tier, plan validation, self-critique).
 *
 * Two deliberate exclusions:
 *
 * - **No secrets.** Everything shown comes from endpoints whose payloads are
 *   already redacted; nothing here reads configuration directly.
 * - **No chain-of-thought.** Step records, verdicts and durations are facts
 *   about what happened. The model's internal deliberation is not shown here
 *   any more than it is in the agent overlay.
 */

import { AlertTriangle, Play, RefreshCw, Stethoscope } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { StepRecord, TaskSummary } from "@/types";

type DiagnosticCheck = {
  name: string;
  level: "ok" | "warn" | "fail" | "unknown";
  detail: string;
  duration_ms: number;
};

const LEVEL_TONE: Record<string, string> = {
  ok: "text-signal-ok",
  warn: "text-signal-warn",
  fail: "text-signal-risk",
  unknown: "text-slate-500",
};

function StepTable({ steps }: { steps: StepRecord[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[11px]">
        <caption className="sr-only">Step-by-step execution detail</caption>
        <thead className="text-slate-600">
          <tr>
            <th scope="col" className="py-1 pr-2 font-medium">#</th>
            <th scope="col" className="py-1 pr-2 font-medium">Tool</th>
            <th scope="col" className="py-1 pr-2 font-medium">Status</th>
            <th scope="col" className="py-1 pr-2 font-medium">Verified</th>
            <th scope="col" className="py-1 pr-2 text-right font-medium">Duration</th>
            <th scope="col" className="py-1 font-medium">Detail</th>
          </tr>
        </thead>
        <tbody className="text-slate-400">
          {steps.map((step) => (
            <tr key={step.index} className="border-t border-white/[0.04]">
              <td className="py-1 pr-2 text-slate-600">{step.index}</td>
              <td className="py-1 pr-2 font-mono text-slate-300">{step.tool}</td>
              <td
                className={`py-1 pr-2 ${step.success ? "text-signal-ok" : "text-signal-risk"}`}
              >
                {step.success ? "ok" : "failed"}
              </td>
              <td className="py-1 pr-2">{step.verification?.verdict ?? "—"}</td>
              <td className="py-1 pr-2 text-right tabular-nums">{step.duration_ms} ms</td>
              <td className="max-w-[18rem] truncate py-1" title={step.error || step.message}>
                {step.error || step.message || "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function DeveloperPanel() {
  const [task, setTask] = useState<TaskSummary | null>(null);
  const [checks, setChecks] = useState<DiagnosticCheck[] | null>(null);
  const [running, setRunning] = useState(false);
  const taskHistory = useNexusStore((s) => s.taskHistory);
  const setTaskHistory = useNexusStore((s) => s.setTaskHistory);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const loadTasks = useCallback(async () => {
    try {
      const data = await api.tasks(20);
      setTaskHistory(data.tasks);
      if (data.tasks[0]) setTask(await api.task(data.tasks[0].task_id));
    } catch {
      /* connection state is reported in the title bar */
    }
  }, [setTaskHistory]);

  useEffect(() => {
    void loadTasks();
  }, [loadTasks]);

  const inspect = async (taskId: string) => {
    try {
      setTask(await api.task(taskId));
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Could not load the task",
        body: error instanceof Error ? error.message : String(error),
      });
    }
  };

  const runDiagnostics = async () => {
    setRunning(true);
    try {
      const report = await api.diagnostics();
      setChecks(report.checks as DiagnosticCheck[]);
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Diagnostics failed",
        body: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setRunning(false);
    }
  };

  return (
    <section className="glass flex min-h-0 flex-1 flex-col rounded-xl p-3" aria-label="Developer view">
      <header className="mb-2 flex items-center justify-between">
        <h2 className="panel-title">Developer</h2>
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => void loadTasks()}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-200"
          >
            <RefreshCw className="h-3 w-3" aria-hidden />
            Refresh
          </button>
          <button
            onClick={() => void runDiagnostics()}
            disabled={running}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-200 disabled:opacity-40"
          >
            <Stethoscope className={`h-3 w-3 ${running ? "animate-pulse" : ""}`} aria-hidden />
            {running ? "Checking…" : "Run diagnostics"}
          </button>
        </div>
      </header>

      <div className="scrollbar-thin min-h-0 flex-1 space-y-3 overflow-y-auto">
        {checks && (
          <div className="rounded-lg border border-white/[0.05] p-2">
            <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
              System diagnostic
            </h3>
            <ul className="space-y-0.5">
              {checks.map((check) => (
                <li key={check.name} className="flex items-baseline gap-2 text-[11px]">
                  <span className={`w-10 shrink-0 uppercase ${LEVEL_TONE[check.level]}`}>
                    {check.level}
                  </span>
                  <span className="w-32 shrink-0 text-slate-300">{check.name}</span>
                  <span className="min-w-0 flex-1 truncate text-slate-500">{check.detail}</span>
                  <span className="shrink-0 tabular-nums text-slate-600">{check.duration_ms} ms</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="rounded-lg border border-white/[0.05] p-2">
          <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
            Recent tasks
          </h3>
          <ul className="flex flex-wrap gap-1">
            {taskHistory.slice(0, 12).map((row) => (
              <li key={row.task_id}>
                <button
                  onClick={() => void inspect(row.task_id)}
                  aria-pressed={task?.task_id === row.task_id}
                  className={`focus-ring max-w-[14rem] truncate rounded border px-2 py-0.5 text-[10px] ${
                    task?.task_id === row.task_id
                      ? "border-cortex/40 bg-cortex/10 text-cortex"
                      : "border-white/10 text-slate-500 hover:text-slate-300"
                  }`}
                  title={row.request}
                >
                  {row.request || row.task_id}
                </button>
              </li>
            ))}
          </ul>
        </div>

        {task && (
          <div className="rounded-lg border border-white/[0.05] p-2">
            <h3 className="mb-1.5 flex items-center gap-2 text-[10px] uppercase tracking-wider text-slate-600">
              <Play className="h-3 w-3" aria-hidden />
              <span className="font-mono normal-case text-slate-400">{task.task_id}</span>
              <span className={task.status === "completed" ? "text-signal-ok" : "text-signal-risk"}>
                {task.status}
              </span>
            </h3>

            <dl className="mb-2 grid grid-cols-2 gap-x-4 gap-y-0.5 text-[11px] lg:grid-cols-4">
              <dt className="text-slate-600">Complexity</dt>
              <dd className="text-slate-300">{task.budget?.complexity ?? "—"}</dd>
              <dt className="text-slate-600">AI planned</dt>
              <dd className="text-slate-300">{task.budget?.use_ai ? "yes" : "no"}</dd>
              <dt className="text-slate-600">Plan valid</dt>
              <dd className="text-slate-300">
                {task.validation ? (task.validation.valid ? "yes" : "no") : "—"}
              </dd>
              <dt className="text-slate-600">Recoveries</dt>
              <dd className="text-slate-300">{task.evaluation?.recovery_attempts ?? 0}</dd>
              <dt className="text-slate-600">Efficiency</dt>
              <dd className="text-slate-300">
                {task.evaluation ? `${Math.round(task.evaluation.efficiency * 100)}%` : "—"}
              </dd>
              <dt className="text-slate-600">Total</dt>
              <dd className="text-slate-300">{task.evaluation?.duration_ms ?? 0} ms</dd>
            </dl>

            {task.evaluation && task.evaluation.findings.length > 0 && (
              <ul className="mb-2 space-y-0.5">
                {task.evaluation.findings.map((finding, i) => (
                  <li key={i} className="flex items-start gap-1.5 text-[11px] text-signal-warn">
                    <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" aria-hidden />
                    <span>{finding.message}</span>
                  </li>
                ))}
              </ul>
            )}

            {task.steps && task.steps.length > 0 ? (
              <StepTable steps={task.steps} />
            ) : (
              <p className="text-[11px] text-slate-600">This task recorded no steps.</p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
