"use client";

import { motion } from "framer-motion";
import {
  Activity,
  Brain,
  CheckCircle2,
  CircleSlash,
  Clock,
  Loader2,
  ShieldQuestion,
  TriangleAlert,
} from "lucide-react";
import { useNexusStore } from "@/stores/useNexusStore";
import type { AgentStatus as Status } from "@/types";

const DESCRIPTORS: Record<
  Status | "idle",
  { label: string; tone: string; icon: React.ElementType; spin?: boolean }
> = {
  idle: { label: "Idle", tone: "text-slate-400", icon: Activity },
  pending: { label: "Starting", tone: "text-slate-400", icon: Loader2, spin: true },
  // Accepted and waiting for the desktop to be free. Distinct from `pending`,
  // which is a task about to start: this one is behind something else.
  queued: { label: "Waiting in queue", tone: "text-signal-warn", icon: Clock },
  planning: { label: "Planning", tone: "text-cortex", icon: Brain, spin: true },
  waiting_for_permission: {
    label: "Awaiting approval",
    tone: "text-signal-warn",
    icon: ShieldQuestion,
  },
  executing: { label: "Executing", tone: "text-cortex-glow", icon: Loader2, spin: true },
  verifying: { label: "Verifying", tone: "text-cortex-glow", icon: Loader2, spin: true },
  recovering: { label: "Recovering", tone: "text-signal-warn", icon: TriangleAlert },
  awaiting_user: { label: "Needs you", tone: "text-signal-warn", icon: ShieldQuestion },
  completed: { label: "Completed", tone: "text-signal-ok", icon: CheckCircle2 },
  failed: { label: "Failed", tone: "text-signal-risk", icon: TriangleAlert },
  cancelled: { label: "Cancelled", tone: "text-slate-500", icon: CircleSlash },
};

export default function AgentStatus({ compact = false }: { compact?: boolean }) {
  const status = useNexusStore((s) => s.agentStatus);
  const plan = useNexusStore((s) => s.currentPlan);
  const stepIndex = useNexusStore((s) => s.currentStepIndex);

  const descriptor = DESCRIPTORS[status] ?? DESCRIPTORS.idle;
  const Icon = descriptor.icon;
  const active = !["idle", "completed", "failed", "cancelled"].includes(status);

  if (compact) {
    return (
      <div className="flex items-center gap-2">
        <Icon className={`h-3.5 w-3.5 ${descriptor.tone} ${descriptor.spin ? "animate-spin" : ""}`} />
        <span className={`text-xs font-medium ${descriptor.tone}`}>{descriptor.label}</span>
      </div>
    );
  }

  return (
    <div className="glass rounded-xl p-4">
      <div className="flex items-center justify-between">
        <span className="panel-title">Agent</span>
        {plan.length > 0 && (
          <span className="font-mono text-[10px] text-slate-500">
            {Math.min(stepIndex, plan.length)}/{plan.length}
          </span>
        )}
      </div>

      <div className="mt-3 flex items-center gap-3">
        <div className="relative flex h-9 w-9 items-center justify-center">
          {active && (
            <span className="absolute inset-0 animate-pulse-ring rounded-full border border-cortex/40" />
          )}
          <span className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-void-800">
            <Icon
              className={`h-4 w-4 ${descriptor.tone} ${descriptor.spin ? "animate-spin" : ""}`}
            />
          </span>
        </div>
        <div className="min-w-0">
          <p className={`text-sm font-medium ${descriptor.tone}`}>{descriptor.label}</p>
          <p className="truncate text-xs text-slate-500">
            {plan.length > 0 && stepIndex < plan.length
              ? plan[stepIndex]?.description || plan[stepIndex]?.tool
              : "No active step"}
          </p>
        </div>
      </div>

      {plan.length > 0 && (
        <div className="mt-3 h-1 overflow-hidden rounded-full bg-void-750">
          <motion.div
            className="h-full rounded-full bg-gradient-to-r from-cortex-dim to-cortex-glow"
            initial={{ width: 0 }}
            animate={{ width: `${(Math.min(stepIndex, plan.length) / plan.length) * 100}%` }}
            transition={{ type: "spring", stiffness: 120, damping: 20 }}
          />
        </div>
      )}
    </div>
  );
}
