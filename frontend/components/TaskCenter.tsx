"use client";

/**
 * Task Center (phase 9.8): what is running, what is waiting, and what happened.
 *
 * Every control here maps to a real backend endpoint, and the ones the backend
 * refuses are disabled rather than shown and then rejected. A running task
 * cannot be paused — stopping automation mid-gesture is a cancel, not a pause —
 * so the pause button is simply not offered for it.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronDown,
  ChevronUp,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { QueueEntry, TaskPriority, TaskSummary } from "@/types";

const PRIORITIES: TaskPriority[] = ["low", "normal", "high", "urgent"];

const STATUS_TONE: Record<string, string> = {
  completed: "text-signal-ok",
  failed: "text-signal-risk",
  cancelled: "text-slate-500",
  executing: "text-cortex",
  planning: "text-cortex",
  queued: "text-signal-warn",
  awaiting_user: "text-signal-warn",
};

function Row({
  entry,
  task,
  onAction,
}: {
  entry?: QueueEntry;
  task?: TaskSummary;
  onAction: (fn: () => Promise<unknown>) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const id = entry?.task_id ?? task?.task_id ?? "";
  const request = entry?.request ?? task?.request ?? "";
  const status = entry?.state ?? task?.status ?? "";
  const waiting = entry?.state === "queued";
  const paused = entry?.state === "paused";
  const running = entry?.state === "running" || task?.status === "executing";
  const finished = Boolean(task && ["completed", "failed", "cancelled"].includes(task.status));

  return (
    <li className="rounded-lg border border-white/[0.05] bg-void-850/40">
      <div className="flex items-center gap-2 px-3 py-2">
        {running && <Loader2 className="h-3 w-3 shrink-0 animate-spin text-cortex" aria-hidden />}
        <span className="min-w-0 flex-1 truncate text-xs text-slate-300" title={request}>
          {request || "(no request text)"}
        </span>

        <span className={`shrink-0 text-[10px] uppercase tracking-wider ${STATUS_TONE[status] ?? "text-slate-500"}`}>
          {status}
        </span>

        {entry && (waiting || paused) && (
          <select
            value={entry.priority}
            onChange={(event) =>
              onAction(() => api.prioritiseTask(id, event.target.value as TaskPriority))
            }
            aria-label={`Priority for ${request}`}
            className="focus-ring shrink-0 rounded border border-white/10 bg-void-900 px-1 py-0.5 text-[10px] text-slate-400"
          >
            {PRIORITIES.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        )}

        <div className="flex shrink-0 items-center gap-1">
          {waiting && (
            <button
              onClick={() => onAction(() => api.pauseTask(id))}
              className="focus-ring rounded p-1 text-slate-500 hover:text-slate-300"
              aria-label={`Pause ${request}`}
              title="Hold this task back"
            >
              <Pause className="h-3.5 w-3.5" />
            </button>
          )}
          {paused && (
            <button
              onClick={() => onAction(() => api.resumeTask(id))}
              className="focus-ring rounded p-1 text-signal-ok hover:text-signal-ok/80"
              aria-label={`Resume ${request}`}
            >
              <Play className="h-3.5 w-3.5" />
            </button>
          )}
          {finished && (
            <button
              onClick={() => onAction(() => api.retryTask(id))}
              className="focus-ring rounded p-1 text-slate-500 hover:text-cortex"
              aria-label={`Run ${request} again`}
              title="Run again as a new task"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          )}
          {!finished && (
            <button
              onClick={() => onAction(() => api.cancelTask(id))}
              className="focus-ring rounded p-1 text-slate-500 hover:text-signal-risk"
              aria-label={`Cancel ${request}`}
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
          {task && (
            <button
              onClick={() => setExpanded((v) => !v)}
              className="focus-ring rounded p-1 text-slate-500 hover:text-slate-300"
              aria-expanded={expanded}
              aria-label={`${expanded ? "Hide" : "Show"} details for ${request}`}
            >
              {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
          )}
        </div>
      </div>

      <AnimatePresence>
        {expanded && task && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.15 }}
            className="overflow-hidden border-t border-white/[0.05] px-3 py-2"
          >
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px]">
              <dt className="text-slate-500">Steps</dt>
              <dd className="text-slate-300">
                {task.completed_count} / {task.step_count}
              </dd>

              {task.budget && (
                <>
                  <dt className="text-slate-500">Complexity</dt>
                  <dd className="text-slate-300">
                    {task.budget.complexity}
                    {task.budget.use_ai ? " · AI planned" : " · deterministic"}
                  </dd>
                </>
              )}

              {task.evaluation && (
                <>
                  <dt className="text-slate-500">Efficiency</dt>
                  <dd className="text-slate-300">
                    {Math.round(task.evaluation.efficiency * 100)}% · {task.evaluation.summary}
                  </dd>
                </>
              )}

              {task.error && (
                <>
                  <dt className="text-slate-500">Error</dt>
                  <dd className="text-signal-risk">{task.error}</dd>
                </>
              )}
            </dl>
          </motion.div>
        )}
      </AnimatePresence>
    </li>
  );
}

export default function TaskCenter() {
  const queue = useNexusStore((s) => s.queue);
  const setQueue = useNexusStore((s) => s.setQueue);
  const taskHistory = useNexusStore((s) => s.taskHistory);
  const setTaskHistory = useNexusStore((s) => s.setTaskHistory);
  const pushNotification = useNexusStore((s) => s.pushNotification);
  const agentStatus = useNexusStore((s) => s.agentStatus);

  const refresh = useCallback(async () => {
    try {
      const [q, t] = await Promise.all([api.queue(), api.tasks(30)]);
      setQueue(q.queue);
      setTaskHistory(t.tasks);
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, [setQueue, setTaskHistory]);

  useEffect(() => {
    void refresh();
  }, [refresh, agentStatus]);

  const onAction = useCallback(
    (fn: () => Promise<unknown>) => {
      void (async () => {
        try {
          await fn();
        } catch (error) {
          pushNotification({
            tone: "error",
            title: "Could not change the task",
            body: error instanceof Error ? error.message : String(error),
          });
        } finally {
          await refresh();
        }
      })();
    },
    [pushNotification, refresh],
  );

  const waiting = queue.filter((e) => e.state === "queued" || e.state === "paused" || e.state === "running");
  const finishedIds = new Set(waiting.map((e) => e.task_id));
  const history = taskHistory.filter((t) => !finishedIds.has(t.task_id));

  return (
    <section className="glass flex min-h-0 flex-1 flex-col rounded-xl p-3" aria-label="Task center">
      <header className="mb-2 flex items-center justify-between">
        <h2 className="panel-title">Task center</h2>
        <span className="text-[10px] text-slate-500">
          {waiting.length} active · {history.length} recent
        </span>
      </header>

      <div className="scrollbar-thin min-h-0 flex-1 space-y-3 overflow-y-auto">
        <div>
          <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
            Running &amp; queued
          </h3>
          {waiting.length === 0 ? (
            <p className="px-1 py-2 text-xs text-slate-600">Nothing queued.</p>
          ) : (
            <ul className="space-y-1.5">
              {waiting.map((entry) => (
                <Row
                  key={entry.task_id}
                  entry={entry}
                  task={taskHistory.find((t) => t.task_id === entry.task_id)}
                  onAction={onAction}
                />
              ))}
            </ul>
          )}
        </div>

        <div>
          <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">Recent</h3>
          {history.length === 0 ? (
            <p className="px-1 py-2 text-xs text-slate-600">No tasks yet.</p>
          ) : (
            <ul className="space-y-1.5">
              {history.slice(0, 25).map((task) => (
                <Row key={task.task_id} task={task} onAction={onAction} />
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}
