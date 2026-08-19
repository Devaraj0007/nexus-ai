"use client";

/**
 * Workflow approval prompt (phase 12, step 15).
 *
 * A workflow that reaches an APPROVAL step stops and waits. Because a workflow
 * often runs unattended, the request has to be able to find the user rather than
 * sitting on a panel they are not looking at — so this is modal, like
 * `PermissionDialog`, and it appears wherever they are in the app.
 *
 * There is no default action and no timeout that approves. Dismissing is not
 * offered: the run is already paused and the only two answers that move it are
 * the two buttons. An approval that could be clicked away by accident is not an
 * approval.
 */

import { AnimatePresence, motion } from "framer-motion";
import { ShieldQuestion } from "lucide-react";
import { useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";

export default function WorkflowApprovalDialog() {
  const approval = useNexusStore((s) => s.workflowApproval);
  const dismiss = useNexusStore((s) => s.dismissWorkflowApproval);
  const pushNotification = useNexusStore((s) => s.pushNotification);
  const [busy, setBusy] = useState(false);

  const answer = async (approved: boolean) => {
    if (!approval) return;
    setBusy(true);
    try {
      await api.approveRun(approval.executionId, approved);
      pushNotification({
        tone: approved ? "success" : "warn",
        title: approved ? "Approved" : "Denied",
        body: approved ? "The workflow is continuing." : "The workflow was stopped.",
      });
    } catch (error) {
      pushNotification({
        tone: "error",
        title: "Could not answer",
        body: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setBusy(false);
      dismiss();
    }
  };

  return (
    <AnimatePresence>
      {approval && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="workflow-approval-title"
        >
          <motion.div
            initial={{ scale: 0.96, y: 8 }}
            animate={{ scale: 1, y: 0 }}
            exit={{ scale: 0.96, y: 8 }}
            className="w-[min(28rem,90vw)] rounded-xl border border-signal-warn/30 bg-void-900 p-4 shadow-2xl"
          >
            <div className="mb-2 flex items-center gap-2">
              <ShieldQuestion className="h-4 w-4 text-signal-warn" aria-hidden />
              <h2
                id="workflow-approval-title"
                className="text-sm font-semibold text-slate-200"
              >
                A workflow is waiting for you
              </h2>
            </div>

            <p className="text-xs leading-relaxed text-slate-400">{approval.prompt}</p>
            <p className="mt-2 text-[10px] text-slate-600">
              The run is paused at this step. It will not continue until you answer.
            </p>

            <div className="mt-4 flex gap-2">
              <button
                onClick={() => answer(true)}
                disabled={busy}
                className="focus-ring flex-1 rounded bg-signal-ok/20 py-1.5 text-xs text-signal-ok hover:bg-signal-ok/30 disabled:opacity-40"
              >
                Approve
              </button>
              <button
                onClick={() => answer(false)}
                disabled={busy}
                className="focus-ring flex-1 rounded bg-signal-risk/20 py-1.5 text-xs text-signal-risk hover:bg-signal-risk/30 disabled:opacity-40"
              >
                Deny
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
