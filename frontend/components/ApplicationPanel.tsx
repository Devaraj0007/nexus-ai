"use client";

import { useCallback, useEffect, useState } from "react";
import { AppWindow, ExternalLink, RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { WindowInfo } from "@/types";

interface KnownApp {
  key: string;
  display: string;
  installed: boolean;
}

export default function ApplicationPanel() {
  const [known, setKnown] = useState<KnownApp[]>([]);
  const [windows, setWindows] = useState<WindowInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const notify = useNexusStore((s) => s.pushNotification);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await api.apps();
      setKnown(data.known);
      setWindows(data.open_windows);
    } catch (exc) {
      notify({ tone: "error", title: "Could not read applications", body: String(exc) });
    } finally {
      setLoading(false);
    }
  }, [notify]);

  useEffect(() => {
    void refresh();
    const timer = setInterval(refresh, 8000);
    return () => clearInterval(timer);
  }, [refresh]);

  async function launch(app: KnownApp) {
    try {
      await api.sendCommand(`open ${app.key}`);
    } catch (exc) {
      notify({ tone: "error", title: `Could not open ${app.display}`, body: String(exc) });
    }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <div className="glass rounded-xl">
        <header className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5">
          <span className="panel-title">Installed applications</span>
          <button
            onClick={refresh}
            className="focus-ring rounded-md p-1.5 text-slate-500 hover:text-slate-300"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </header>
        <div className="grid grid-cols-2 gap-1.5 p-3">
          {known.map((app) => (
            <button
              key={app.key}
              onClick={() => launch(app)}
              disabled={!app.installed}
              className="focus-ring flex items-center gap-2 rounded-lg border border-white/[0.06] bg-void-850/50 px-3 py-2 text-left transition-colors hover:border-cortex/30 disabled:cursor-not-allowed disabled:opacity-35"
            >
              <ExternalLink className="h-3 w-3 shrink-0 text-slate-500" />
              <span className="truncate text-xs text-slate-300">{app.display}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="glass flex min-h-0 flex-1 flex-col rounded-xl">
        <header className="border-b border-white/[0.06] px-4 py-2.5">
          <span className="panel-title">Open windows ({windows.length})</span>
        </header>
        <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-2">
          {windows.map((w) => (
            <div key={w.handle} className="flex items-start gap-2 rounded-lg px-3 py-1.5">
              <AppWindow className="mt-0.5 h-3 w-3 shrink-0 text-slate-600" />
              <div className="min-w-0">
                <p className="truncate text-xs text-slate-300">{w.title}</p>
                <p className="truncate font-mono text-[10px] text-slate-600">
                  {w.process_name} · pid {w.pid}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
