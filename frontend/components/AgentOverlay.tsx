"use client";

/**
 * The "Nexus is working" overlay (phase 9.5 / 9.6).
 *
 * Shows the goal, the step being executed, and progress — all of it derived
 * from `goal_state`, which the backend projects from the plan and the steps
 * that have actually settled. Nothing here is a guess at how far along we are.
 *
 * What it deliberately does not show is reasoning. The plan is explicit: no
 * chain-of-thought. The user gets what Nexus is doing and why at the level of
 * "searching the results page", never the model's internal deliberation.
 */

import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, CircleDashed, Loader2, SkipForward, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { SubGoal } from "@/types";

const ACTIVE_STATES = new Set([
  "planning",
  "executing",
  "verifying",
  "recovering",
  "waiting_for_permission",
]);

function StepIcon({ status }: { status: SubGoal["status"] }) {
  const common = "h-3.5 w-3.5 shrink-0";
  if (status === "done") return <CheckCircle2 className={`${common} text-signal-ok`} />;
  if (status === "failed") return <XCircle className={`${common} text-signal-risk`} />;
  if (status === "skipped") return <SkipForward className={`${common} text-slate-500`} />;
  return <CircleDashed className={`${common} text-slate-600`} />;
}

export default function AgentOverlay() {
  const agentStatus = useNexusStore((s) => s.agentStatus);
  const goalState = useNexusStore((s) => s.goalState);
  const currentTaskId = useNexusStore((s) => s.currentTaskId);

  const visible = ACTIVE_STATES.has(agentStatus) && goalState !== null;
  const percent = Math.round((goalState?.progress ?? 0) * 100);

  return (
    <AnimatePresence>
      {visible && goalState && (
        <motion.section
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 12 }}
          transition={{ duration: 0.18 }}
          role="status"
          aria-live="polite"
          aria-label="Agent progress"
          className="surface-elevated pointer-events-auto fixed bottom-24 left-1/2 z-40 w-[min(30rem,calc(100vw-2rem))] -translate-x-1/2 p-4 shadow-2xl"
        >
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <p className="flex items-center gap-2 text-[10px] font-semibold uppercase tracking-[0.18em] text-cortex">
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden />
                Nexus is working
              </p>
              <h2 className="mt-1 truncate text-sm font-medium text-slate-100" title={goalState.goal}>
                {goalState.goal || "Working"}
              </h2>
            </div>

            <button
              onClick={() => currentTaskId && void api.cancelTask(currentTaskId)}
              className="focus-ring shrink-0 rounded-md border border-signal-risk/30 px-2 py-1 text-[10px] uppercase tracking-wider text-signal-risk transition-colors hover:bg-signal-risk/10"
              aria-label="Stop the running task"
            >
              Stop
            </button>
          </div>

          {goalState.next_action && (
            <p className="mt-2 truncate text-xs text-slate-400">{goalState.next_action}</p>
          )}

          <div className="mt-3">
            <div
              className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]"
              role="progressbar"
              aria-valuenow={percent}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`${percent} percent complete`}
            >
              <motion.div
                className="h-full rounded-full bg-gradient-to-r from-cortex-dim to-cortex"
                initial={{ width: 0 }}
                animate={{ width: `${percent}%` }}
                transition={{ duration: 0.3 }}
              />
            </div>
            <div className="mt-1.5 flex justify-between text-[10px] text-slate-500">
              <span>
                {goalState.completed.length} of {goalState.subgoals.length} steps
                {goalState.failed.length > 0 && (
                  <span className="text-signal-risk"> · {goalState.failed.length} failed</span>
                )}
              </span>
              <span>{percent}%</span>
            </div>
          </div>

          {goalState.subgoals.length > 0 && (
            <ol className="scrollbar-thin mt-3 max-h-32 space-y-1 overflow-y-auto">
              {goalState.subgoals.map((subgoal) => (
                <li
                  key={`${subgoal.index}-${subgoal.key}`}
                  className={`flex items-center gap-2 text-[11px] ${
                    subgoal.status === "pending" ? "text-slate-500" : "text-slate-300"
                  }`}
                >
                  <StepIcon status={subgoal.status} />
                  <span className="truncate">{subgoal.description}</span>
                </li>
              ))}
            </ol>
          )}
        </motion.section>
      )}
    </AnimatePresence>
  );
}
