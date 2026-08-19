"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { Eraser, ShieldCheck } from "lucide-react";
import { useNexusStore } from "@/stores/useNexusStore";
import type { ActivityLog } from "@/types";

const TONE_STYLES: Record<ActivityLog["tone"], { dot: string; text: string }> = {
  info: { dot: "bg-cortex/70", text: "text-slate-300" },
  success: { dot: "bg-signal-ok", text: "text-signal-ok" },
  warn: { dot: "bg-signal-warn", text: "text-signal-warn" },
  error: { dot: "bg-signal-risk", text: "text-signal-risk" },
  security: { dot: "bg-violet-400", text: "text-violet-300" },
};

const LABELS: Record<string, string> = {
  agent_started: "Command received",
  intent_detected: "Intent understood",
  planning: "Planning",
  plan_created: "Plan created",
  security_check: "Security check",
  tool_selected: "Tool selected",
  action_started: "Action",
  action_completed: "Action complete",
  action_failed: "Action failed",
  observation: "Observed",
  screenshot_updated: "Screen captured",
  verification_started: "Verifying",
  verification_completed: "Verified",
  recovery_started: "Recovering",
  permission_required: "Permission needed",
  permission_resolved: "Permission answered",
  question_asked: "Question",
  task_completed: "Task complete",
  task_failed: "Task failed",
  task_cancelled: "Task cancelled",
  voice_state: "Voice",
  voice_transcript: "Heard",
  speaking: "Speaking",
  audit: "Audit",
  connected: "Connected",
  status_changed: "Status",
};

export default function AgentActivity() {
  const logs = useNexusStore((s) => s.activityLogs);
  const clear = useNexusStore((s) => s.clearActivity);
  const [showAudit, setShowAudit] = useState(false);

  const endRef = useRef<HTMLDivElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const pinnedRef = useRef(true);

  const visible = showAudit ? logs : logs.filter((l) => l.type !== "audit");

  useEffect(() => {
    if (pinnedRef.current) endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [visible.length]);

  function onScroll() {
    const el = scrollRef.current;
    if (!el) return;
    pinnedRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
  }

  return (
    <section className="glass flex min-h-0 flex-1 flex-col rounded-xl">
      <header className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5">
        <span className="panel-title">AI Workspace</span>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowAudit((v) => !v)}
            title="Toggle audit lines"
            className={`focus-ring rounded-md p-1.5 transition-colors ${
              showAudit ? "bg-violet-500/15 text-violet-300" : "text-slate-500 hover:text-slate-300"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={clear}
            title="Clear stream"
            className="focus-ring rounded-md p-1.5 text-slate-500 transition-colors hover:text-slate-300"
          >
            <Eraser className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      <div
        ref={scrollRef}
        onScroll={onScroll}
        className="scrollbar-thin min-h-0 flex-1 space-y-1 overflow-y-auto px-4 py-3"
      >
        {visible.length === 0 && (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
            <p className="text-sm text-slate-500">Nexus is ready.</p>
            <p className="max-w-xs text-xs text-slate-600">
              Try &ldquo;open notepad&rdquo;, &ldquo;create a folder called Reports on my
              desktop&rdquo;, or &ldquo;what is on my screen&rdquo;.
            </p>
          </div>
        )}

        <AnimatePresence initial={false}>
          {visible.map((log) => {
            const tone = TONE_STYLES[log.tone];
            return (
              <motion.div
                key={log.id}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
                className="group flex gap-3 rounded-md px-2 py-1.5 hover:bg-white/[0.025]"
              >
                <span className="pt-1.5">
                  <span className={`block h-1.5 w-1.5 rounded-full ${tone.dot}`} />
                </span>
                <span className="w-14 shrink-0 pt-0.5 font-mono text-[10px] text-slate-600">
                  {log.timestamp.slice(11, 19)}
                </span>
                <div className="min-w-0 flex-1">
                  <span className={`text-[11px] font-medium uppercase tracking-wide ${tone.text}`}>
                    {LABELS[log.type] ?? log.type.replace(/_/g, " ")}
                  </span>
                  {log.message && (
                    <p className="break-words text-xs leading-relaxed text-slate-400">
                      {log.message}
                    </p>
                  )}
                </div>
              </motion.div>
            );
          })}
        </AnimatePresence>
        <div ref={endRef} />
      </div>
    </section>
  );
}
