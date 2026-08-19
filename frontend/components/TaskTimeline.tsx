"use client";

import { motion } from "framer-motion";
import { Check, ChevronRight, Circle, Loader2 } from "lucide-react";
import { useNexusStore } from "@/stores/useNexusStore";

const RISK_BADGE = ["", "L1", "L2", "L3"];

export default function TaskTimeline() {
  const plan = useNexusStore((s) => s.currentPlan);
  const index = useNexusStore((s) => s.currentStepIndex);
  const status = useNexusStore((s) => s.agentStatus);

  if (plan.length === 0) {
    return (
      <div className="glass rounded-xl p-4">
        <span className="panel-title">Plan</span>
        <p className="mt-3 text-xs text-slate-600">No plan yet.</p>
      </div>
    );
  }

  const failed = status === "failed";

  return (
    <div className="glass rounded-xl p-4">
      <span className="panel-title">Plan</span>
      <ol className="mt-3 space-y-1.5">
        {plan.map((step, i) => {
          const done = i < index;
          const active = i === index && !["completed", "failed", "cancelled"].includes(status);
          const errored = failed && i === index;

          return (
            <motion.li
              key={`${step.tool}-${i}`}
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.03 }}
              className={`flex items-start gap-2.5 rounded-lg px-2 py-1.5 ${
                active ? "bg-cortex/10" : ""
              }`}
            >
              <span className="pt-0.5">
                {done ? (
                  <Check className="h-3.5 w-3.5 text-signal-ok" />
                ) : errored ? (
                  <Circle className="h-3.5 w-3.5 fill-signal-risk/20 text-signal-risk" />
                ) : active ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-cortex" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5 text-slate-700" />
                )}
              </span>
              <div className="min-w-0 flex-1">
                <p
                  className={`truncate text-xs ${
                    done ? "text-slate-500" : active ? "text-cortex-glow" : "text-slate-400"
                  }`}
                >
                  {step.description || step.tool}
                </p>
                <p className="truncate font-mono text-[10px] text-slate-600">{step.tool}</p>
              </div>
            </motion.li>
          );
        })}
      </ol>
    </div>
  );
}
