"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { TaskSummary } from "@/types";

const STATUS_TONE: Record<string, string> = {
  completed: "text-signal-ok border-signal-ok/30 bg-signal-ok/10",
  failed: "text-signal-risk border-signal-risk/30 bg-signal-risk/10",
  cancelled: "text-slate-400 border-white/10 bg-white/5",
  awaiting_user: "text-signal-warn border-signal-warn/30 bg-signal-warn/10",
};

export default function TaskHistory() {
  const tasks = useNexusStore((s) => s.taskHistory);
  const setTasks = useNexusStore((s) => s.setTaskHistory);
  const agentStatus = useNexusStore((s) => s.agentStatus);
  const [selected, setSelected] = useState<TaskSummary | null>(null);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const { tasks: rows } = await api.tasks(40);
      setTasks(rows);
    } catch {
      /* the socket will catch us up */
    } finally {
      setLoading(false);
    }
  }, [setTasks]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Refresh whenever a task reaches a terminal state.
  useEffect(() => {
    if (["completed", "failed", "cancelled"].includes(agentStatus)) void refresh();
  }, [agentStatus, refresh]);

  async function open(taskId: string) {
    try {
      setSelected(await api.task(taskId));
    } catch {
      /* ignore */
    }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <div className="glass flex min-h-0 flex-1 flex-col rounded-xl">
        <header className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5">
          <span className="panel-title">Task history</span>
          <button
            onClick={refresh}
            className="focus-ring rounded-md p-1.5 text-slate-500 hover:text-slate-300"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </header>

        <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-2">
          {tasks.length === 0 && (
            <p className="p-4 text-xs text-slate-600">No tasks have run yet.</p>
          )}
          {tasks.map((task) => (
            <button
              key={task.task_id}
              onClick={() => open(task.task_id)}
              className={`focus-ring mb-1 block w-full rounded-lg px-3 py-2 text-left transition-colors hover:bg-white/[0.03] ${
                selected?.task_id === task.task_id ? "bg-white/[0.04]" : ""
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <p className="truncate text-xs text-slate-300">{task.request}</p>
                <span
                  className={`shrink-0 rounded-full border px-1.5 py-0.5 text-[9px] uppercase tracking-wide ${
                    STATUS_TONE[task.status] ?? "border-cortex/30 bg-cortex/10 text-cortex"
                  }`}
                >
                  {task.status}
                </span>
              </div>
              <p className="mt-0.5 font-mono text-[10px] text-slate-600">
                {task.created_at.slice(11, 19)} · {task.completed_count}/{task.step_count} steps
                {task.risk_level > 0 && ` · L${task.risk_level}`}
              </p>
            </button>
          ))}
        </div>
      </div>

      {selected && (
        <div className="glass max-h-64 shrink-0 overflow-hidden rounded-xl">
          <header className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2">
            <span className="panel-title">Steps · {selected.task_id.slice(0, 8)}</span>
            <button
              onClick={() => setSelected(null)}
              className="focus-ring text-[10px] text-slate-500 hover:text-slate-300"
            >
              close
            </button>
          </header>
          <div className="scrollbar-thin max-h-52 overflow-y-auto p-3">
            {selected.final?.detail && (
              <p className="mb-2 rounded-lg bg-void-950/50 p-2 text-xs text-slate-400">
                {selected.final.detail}
              </p>
            )}
            {(selected.steps ?? []).map((step) => (
              <div key={`${step.index}-${step.tool}`} className="mb-1.5 flex gap-2 text-[11px]">
                <span className={step.success ? "text-signal-ok" : "text-signal-risk"}>
                  {step.success ? "✓" : "✕"}
                </span>
                <div className="min-w-0">
                  <p className="font-mono text-slate-400">{step.tool}</p>
                  <p className="break-words text-slate-600">{step.message || step.error}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
