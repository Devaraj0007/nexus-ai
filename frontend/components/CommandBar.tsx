"use client";

import { useEffect, useRef, useState } from "react";
import { Send, Square } from "lucide-react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import VoiceButton from "./VoiceButton";

const SUGGESTIONS = [
  "open notepad",
  "create a folder called Reports on my desktop",
  "what is on my screen",
  "search google for python interview questions",
  "show me cpu and memory",
];

export default function CommandBar() {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState<string[]>([]);
  const [historyIndex, setHistoryIndex] = useState(-1);

  const inputRef = useRef<HTMLInputElement>(null);

  const status = useNexusStore((s) => s.agentStatus);
  const currentTaskId = useNexusStore((s) => s.currentTaskId);
  const connected = useNexusStore((s) => s.connected);
  const notify = useNexusStore((s) => s.pushNotification);
  const lastTranscript = useNexusStore((s) => s.lastTranscript);

  const running = ["planning", "executing", "verifying", "recovering", "waiting_for_permission"].includes(
    status,
  );

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "/" && document.activeElement !== inputRef.current) {
        e.preventDefault();
        inputRef.current?.focus();
      }
      if (e.key === "Escape" && running) void cancel();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, currentTaskId]);

  async function submit() {
    const command = text.trim();
    if (!command || busy || running) return;

    setBusy(true);
    try {
      const response = await api.sendCommand(command);
      setHistory((h) => [command, ...h].slice(0, 30));
      setHistoryIndex(-1);
      setText("");
      response.warnings?.forEach((body) =>
        notify({ tone: "warn", title: "Input notice", body }),
      );
    } catch (exc) {
      notify({ tone: "error", title: "Command rejected", body: String(exc) });
    } finally {
      setBusy(false);
    }
  }

  /** Full emergency stop, not just a task cancel: also releases held keys,
   *  closes the browser and stops listening. */
  async function cancel() {
    try {
      const result = await api.stopEverything("operator pressed stop");
      if (result.errors?.length) {
        notify({
          tone: "warn",
          title: "Stopped with warnings",
          body: result.errors.join("; "),
        });
      }
    } catch (exc) {
      notify({ tone: "error", title: "Could not stop", body: String(exc) });
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") {
      void submit();
      return;
    }
    if (e.key === "ArrowUp" && history.length) {
      e.preventDefault();
      const next = Math.min(historyIndex + 1, history.length - 1);
      setHistoryIndex(next);
      setText(history[next]);
    }
    if (e.key === "ArrowDown" && historyIndex >= 0) {
      e.preventDefault();
      const next = historyIndex - 1;
      setHistoryIndex(next);
      setText(next >= 0 ? history[next] : "");
    }
  }

  return (
    <div className="glass rounded-xl p-3">
      {!text && !running && (
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              onClick={() => {
                setText(s);
                inputRef.current?.focus();
              }}
              className="focus-ring rounded-full border border-white/[0.07] bg-void-850/60 px-2.5 py-1 text-[11px] text-slate-500 transition-colors hover:border-cortex/30 hover:text-cortex"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      <div className="flex items-center gap-2">
        <VoiceButton />

        <div className="relative flex-1">
          <input
            ref={inputRef}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={running}
            placeholder={
              running
                ? "Nexus is working… press Escape to stop"
                : connected
                  ? "Speak or type a command…    /"
                  : "Connecting to the Nexus backend…"
            }
            className="focus-ring w-full rounded-xl border border-white/[0.07] bg-void-950/70 px-4 py-3 text-sm text-slate-200 placeholder:text-slate-600 disabled:opacity-60"
          />
          {lastTranscript && !text && (
            <span className="pointer-events-none absolute -top-5 left-1 text-[10px] text-slate-600">
              heard: “{lastTranscript.slice(0, 60)}”
            </span>
          )}
        </div>

        {running ? (
          <button
            onClick={cancel}
            className="focus-ring flex h-11 items-center gap-2 rounded-xl border border-signal-risk/40 bg-signal-risk/10 px-4 text-sm font-semibold text-signal-risk transition-colors hover:bg-signal-risk/20"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
            Stop
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={!text.trim() || busy || !connected}
            className="focus-ring flex h-11 items-center gap-2 rounded-xl bg-cortex px-5 text-sm font-semibold text-void-950 transition-colors hover:bg-cortex-glow disabled:cursor-not-allowed disabled:bg-void-750 disabled:text-slate-600"
          >
            <Send className="h-3.5 w-3.5" />
            Execute
          </button>
        )}
      </div>
    </div>
  );
}
