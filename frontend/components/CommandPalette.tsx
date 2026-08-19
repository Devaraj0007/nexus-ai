"use client";

/**
 * The command palette (phase 9.12). Ctrl+Space anywhere.
 *
 * Two kinds of entry, kept visually distinct because they do very different
 * things:
 *
 * - **Navigate** switches a panel. Free, instant, reversible.
 * - **Run** submits a real command to the agent, which will touch the actual
 *   desktop. These are labelled and require Enter on a deliberate selection —
 *   never on a highlighted-by-default first row that the user did not choose.
 *
 * Anything typed that matches no entry is offered as a literal command, so the
 * palette is also the fastest way to type a request.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AppWindow,
  Camera,
  Database,
  Gauge,
  ListChecks,
  Mic,
  Play,
  Search,
  Settings2,
  Square,
  Terminal,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";

type Entry = {
  id: string;
  label: string;
  hint: string;
  kind: "navigate" | "run" | "control";
  icon: typeof Activity;
  perform: () => void | Promise<unknown>;
};

export default function CommandPalette() {
  const open = useNexusStore((s) => s.paletteOpen);
  const setOpen = useNexusStore((s) => s.setPaletteOpen);
  const setPanel = useNexusStore((s) => s.setPanel);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const entries = useMemo<Entry[]>(
    () => [
      { id: "nav-activity", label: "Go to Command", hint: "Live agent activity", kind: "navigate", icon: Activity, perform: () => setPanel("activity") },
      { id: "nav-tasks", label: "Go to Tasks", hint: "Queue and history", kind: "navigate", icon: ListChecks, perform: () => setPanel("tasks") },
      { id: "nav-apps", label: "Go to Apps", hint: "Installed and open windows", kind: "navigate", icon: AppWindow, perform: () => setPanel("apps") },
      { id: "nav-voice", label: "Go to Voice", hint: "Microphone and speech state", kind: "navigate", icon: Mic, perform: () => setPanel("voice") },
      { id: "nav-memory", label: "Go to Memory", hint: "Knowledge and audit", kind: "navigate", icon: Database, perform: () => setPanel("memory") },
      { id: "nav-system", label: "Go to System", hint: "CPU, memory, screen", kind: "navigate", icon: Gauge, perform: () => setPanel("system") },
      { id: "nav-settings", label: "Go to Settings", hint: "Configuration", kind: "navigate", icon: Settings2, perform: () => setPanel("settings") },
      {
        id: "run-screenshot",
        label: "Take a screenshot",
        hint: "Runs on your real desktop",
        kind: "run",
        icon: Camera,
        perform: () => api.sendCommand("take a screenshot"),
      },
      {
        id: "run-system",
        label: "Show CPU and memory",
        hint: "Reads live system state",
        kind: "run",
        icon: Gauge,
        perform: () => api.sendCommand("show me cpu and memory"),
      },
      {
        id: "control-stop",
        label: "Stop everything",
        hint: "Emergency stop — halts tasks, input, browser and voice",
        kind: "control",
        icon: Square,
        perform: () => api.stopEverything("operator used the command palette"),
      },
    ],
    [setPanel],
  );

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return entries;
    return entries.filter(
      (e) => e.label.toLowerCase().includes(needle) || e.hint.toLowerCase().includes(needle),
    );
  }, [entries, query]);

  // A query matching nothing is still useful: send it as a command.
  const literal: Entry | null = useMemo(() => {
    const text = query.trim();
    if (!text || filtered.length > 0) return null;
    return {
      id: "literal",
      label: `Ask Nexus: "${text}"`,
      hint: "Submits this as a command",
      kind: "run",
      icon: Terminal,
      perform: () => api.sendCommand(text),
    };
  }, [filtered.length, query]);

  const options = literal ? [literal] : filtered;

  const close = useCallback(() => {
    setOpen(false);
    setQuery("");
    setCursor(0);
  }, [setOpen]);

  const choose = useCallback(
    async (entry: Entry) => {
      close();
      try {
        await entry.perform();
      } catch (error) {
        pushNotification({
          tone: "error",
          title: "Command failed",
          body: error instanceof Error ? error.message : String(error),
        });
      }
    },
    [close, pushNotification],
  );

  // Ctrl+Space toggles from anywhere, including from inside the command bar.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey && event.code === "Space") {
        event.preventDefault();
        setOpen(!useNexusStore.getState().paletteOpen);
      } else if (event.key === "Escape" && useNexusStore.getState().paletteOpen) {
        event.preventDefault();
        close();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [close, setOpen]);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    setCursor(0);
  }, [query]);

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setCursor((c) => Math.min(c + 1, options.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setCursor((c) => Math.max(c - 1, 0));
    } else if (event.key === "Enter" && options[cursor]) {
      event.preventDefault();
      void choose(options[cursor]);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.12 }}
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 pt-[15vh] backdrop-blur-sm"
          onClick={close}
        >
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.98 }}
            transition={{ duration: 0.14 }}
            role="dialog"
            aria-modal="true"
            aria-label="Command palette"
            className="surface-elevated w-[min(34rem,calc(100vw-2rem))] overflow-hidden shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center gap-2 border-b border-white/[0.07] px-3">
              <Search className="h-4 w-4 shrink-0 text-slate-500" aria-hidden />
              <input
                ref={inputRef}
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                onKeyDown={onKeyDown}
                placeholder="Search commands, or type a request…"
                aria-label="Search commands"
                aria-controls="palette-options"
                className="w-full bg-transparent py-3 text-sm text-slate-100 placeholder:text-slate-600 focus:outline-none"
              />
              <kbd className="shrink-0 rounded border border-white/10 px-1.5 py-0.5 text-[10px] text-slate-500">
                Esc
              </kbd>
            </div>

            <ul id="palette-options" role="listbox" className="scrollbar-thin max-h-80 overflow-y-auto p-1.5">
              {options.length === 0 && (
                <li className="px-3 py-6 text-center text-xs text-slate-500">No matching command</li>
              )}
              {options.map((entry, index) => {
                const Icon = entry.icon;
                const active = index === cursor;
                return (
                  <li key={entry.id} role="option" aria-selected={active}>
                    <button
                      onClick={() => void choose(entry)}
                      onMouseEnter={() => setCursor(index)}
                      className={`focus-ring flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left transition-colors ${
                        active ? "bg-cortex/10" : "hover:bg-white/[0.04]"
                      }`}
                    >
                      <Icon
                        className={`h-4 w-4 shrink-0 ${
                          entry.kind === "control"
                            ? "text-signal-risk"
                            : entry.kind === "run"
                              ? "text-signal-warn"
                              : "text-slate-500"
                        }`}
                        aria-hidden
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-sm text-slate-200">{entry.label}</span>
                        <span className="block truncate text-[11px] text-slate-500">{entry.hint}</span>
                      </span>
                      {entry.kind !== "navigate" && (
                        <span
                          className={`shrink-0 rounded px-1.5 py-0.5 text-[9px] uppercase tracking-wider ${
                            entry.kind === "control"
                              ? "bg-signal-risk/10 text-signal-risk"
                              : "bg-signal-warn/10 text-signal-warn"
                          }`}
                        >
                          <Play className="mr-0.5 inline h-2.5 w-2.5" aria-hidden />
                          {entry.kind === "control" ? "stop" : "runs"}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
