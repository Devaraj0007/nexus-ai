"use client";

import { AnimatePresence, motion } from "framer-motion";
import { ShieldAlert } from "lucide-react";
import { useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";

const RISK_STYLES: Record<number, { border: string; text: string; label: string }> = {
  0: { border: "border-slate-500/30", text: "text-slate-300", label: "Safe" },
  1: { border: "border-cortex/30", text: "text-cortex", label: "Moderate" },
  2: { border: "border-signal-warn/40", text: "text-signal-warn", label: "Sensitive" },
  3: { border: "border-signal-risk/50", text: "text-signal-risk", label: "High risk" },
};

export default function PermissionDialog() {
  const requests = useNexusStore((s) => s.permissionRequests);
  const dismiss = useNexusStore((s) => s.dismissPermission);
  const notify = useNexusStore((s) => s.pushNotification);
  const [busy, setBusy] = useState(false);
  const [remember, setRemember] = useState(false);

  const request = requests[0];

  async function answer(approved: boolean) {
    if (!request || busy) return;
    setBusy(true);
    try {
      await api.resolvePermission(request.request_id, approved, remember && approved);
      dismiss(request.request_id);
      setRemember(false);
    } catch (exc) {
      notify({ tone: "error", title: "Could not answer", body: String(exc) });
    } finally {
      setBusy(false);
    }
  }

  const risk = RISK_STYLES[request?.risk_level ?? 2] ?? RISK_STYLES[2];

  return (
    <AnimatePresence>
      {request && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-void-950/80 p-4 backdrop-blur-sm"
        >
          <motion.div
            initial={{ scale: 0.96, y: 12 }}
            animate={{ scale: 1, y: 0 }}
            exit={{ scale: 0.96, y: 12 }}
            transition={{ type: "spring", stiffness: 260, damping: 24 }}
            className={`glass w-full max-w-md rounded-2xl border-2 ${risk.border} p-5`}
            role="alertdialog"
            aria-modal="true"
          >
            <div className="flex items-start gap-3">
              <span className="rounded-lg border border-white/10 bg-void-800 p-2">
                <ShieldAlert className={`h-5 w-5 ${risk.text}`} />
              </span>
              <div className="min-w-0">
                <h2 className="text-sm font-semibold text-slate-100">Permission required</h2>
                <p className={`text-xs ${risk.text}`}>
                  {request.risk_label ?? `Level ${request.risk_level} — ${risk.label}`}
                </p>
              </div>
            </div>

            <p className="mt-4 text-sm text-slate-300">{request.reason}</p>

            <div className="mt-3 rounded-lg border border-white/[0.06] bg-void-950/60 p-3">
              <p className="font-mono text-xs text-cortex-glow">{request.tool}</p>
              <pre className="scrollbar-thin mt-1.5 max-h-32 overflow-auto whitespace-pre-wrap break-all font-mono text-[10px] leading-relaxed text-slate-500">
                {JSON.stringify(request.parameters, null, 2)}
              </pre>
            </div>

            {request.risk_level < 3 && (
              <label className="mt-3 flex cursor-pointer items-center gap-2 text-xs text-slate-500">
                <input
                  type="checkbox"
                  checked={remember}
                  onChange={(e) => setRemember(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-white/20 bg-void-800 accent-cortex"
                />
                Allow this tool for the rest of the session
              </label>
            )}

            <div className="mt-5 flex gap-2">
              <button
                onClick={() => answer(false)}
                disabled={busy}
                className="focus-ring flex-1 rounded-lg border border-white/10 bg-void-800 py-2.5 text-sm font-medium text-slate-300 transition-colors hover:bg-void-750 disabled:opacity-50"
              >
                Deny
              </button>
              <button
                onClick={() => answer(true)}
                disabled={busy}
                className="focus-ring flex-1 rounded-lg bg-cortex py-2.5 text-sm font-semibold text-void-950 transition-colors hover:bg-cortex-glow disabled:opacity-50"
              >
                {busy ? "Sending…" : "Approve"}
              </button>
            </div>

            <p className="mt-3 text-center text-[10px] text-slate-600">
              Nexus never elevates privileges or bypasses Windows security.
            </p>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
