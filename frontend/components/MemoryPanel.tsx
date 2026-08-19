"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { api } from "@/lib/api";

interface AuditEntry {
  timestamp: string;
  event: string;
  task_id: string | null;
  message: string;
}

const SECURITY_EVENTS = new Set([
  "SECURITY_CHECK_BLOCKED",
  "PERMISSION_REQUESTED",
  "PERMISSION_DENIED",
  "INJECTION_DETECTED",
  "HIJACK_DETECTED",
  "PLAN_REJECTED",
]);

export default function MemoryPanel() {
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [securityOnly, setSecurityOnly] = useState(false);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await api.audit(300);
      setEntries(data.entries as unknown as AuditEntry[]);
    } catch {
      /* ignore */
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(refresh, 6000);
    return () => clearInterval(timer);
  }, [refresh]);

  const visible = securityOnly
    ? entries.filter((e) => SECURITY_EVENTS.has(e.event))
    : entries;

  return (
    <div className="glass flex min-h-0 flex-1 flex-col rounded-xl">
      <header className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5">
        <span className="panel-title">Audit log</span>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setSecurityOnly((v) => !v)}
            title="Security events only"
            className={`focus-ring rounded-md p-1.5 transition-colors ${
              securityOnly
                ? "bg-violet-500/15 text-violet-300"
                : "text-slate-500 hover:text-slate-300"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={refresh}
            className="focus-ring rounded-md p-1.5 text-slate-500 hover:text-slate-300"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </header>

      <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-3 font-mono text-[11px]">
        {visible.length === 0 && <p className="text-slate-600">No entries.</p>}
        {visible
          .slice()
          .reverse()
          .map((entry, i) => (
            <div key={`${entry.timestamp}-${i}`} className="mb-1 flex gap-2">
              <span className="shrink-0 text-slate-600">{entry.timestamp.slice(11, 19)}</span>
              <span
                className={`shrink-0 ${
                  SECURITY_EVENTS.has(entry.event)
                    ? "text-violet-300"
                    : entry.event.includes("FAILED")
                      ? "text-signal-risk"
                      : entry.event.includes("COMPLETED") || entry.event.includes("PASSED")
                        ? "text-signal-ok"
                        : "text-cortex/80"
                }`}
              >
                {entry.event}
              </span>
              <span className="min-w-0 break-words text-slate-500">{entry.message}</span>
            </div>
          ))}
      </div>
    </div>
  );
}
