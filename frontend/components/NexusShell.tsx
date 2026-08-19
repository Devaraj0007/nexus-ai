"use client";

import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AppWindow,
  Bug,
  Database,
  Cpu,
  Gauge,
  ListChecks,
  Laptop,
  Mic,
  Blocks,
  Settings2,
  Workflow,
} from "lucide-react";
import { useEffect } from "react";
import { api } from "@/lib/api";
import { useWebSocket } from "@/hooks/useWebSocket";
import { useNexusStore, type ConnectionStatus } from "@/stores/useNexusStore";
import AgentActivity from "./AgentActivity";
import AgentOverlay from "./AgentOverlay";
import AgentStatus from "./AgentStatus";
import ApplicationPanel from "./ApplicationPanel";
import CommandBar from "./CommandBar";
import CommandPalette from "./CommandPalette";
import DeveloperPanel from "./DeveloperPanel";
import DevicesPanel from "./DevicesPanel";
import IntelligencePanel from "./IntelligencePanel";
import KernelPanel from "./KernelPanel";
import KnowledgePanel from "./KnowledgePanel";
import MemoryPanel from "./MemoryPanel";
import TaskCenter from "./TaskCenter";
import VoiceCenter from "./VoiceCenter";
import WorkflowApprovalDialog from "./WorkflowApprovalDialog";
import SkillsPanel from "./SkillsPanel";
import WorkflowPanel from "./WorkflowPanel";
import NotificationCenter from "./NotificationCenter";
import PermissionDialog from "./PermissionDialog";
import ScreenshotViewer from "./ScreenshotViewer";
import SettingsPanel from "./SettingsPanel";
import SystemMonitor from "./SystemMonitor";
import TaskTimeline from "./TaskTimeline";

const CONNECTION_LABEL: Record<ConnectionStatus, string> = {
  connecting: "Connecting",
  online: "System online",
  reconnecting: "Reconnecting",
  offline: "Offline",
};

const NAV = [
  { key: "activity", label: "Command", icon: Activity },
  { key: "kernel", label: "Kernel", icon: Cpu },
  { key: "tasks", label: "Tasks", icon: ListChecks },
  { key: "workflows", label: "Flows", icon: Workflow },
  { key: "skills", label: "Skills", icon: Blocks },
  { key: "devices", label: "Devices", icon: Laptop },
  { key: "apps", label: "Apps", icon: AppWindow },
  { key: "voice", label: "Voice", icon: Mic },
  { key: "memory", label: "Memory", icon: Database },
  { key: "system", label: "System", icon: Gauge },
  { key: "developer", label: "Dev", icon: Bug },
  { key: "settings", label: "Settings", icon: Settings2 },
] as const;

export default function NexusShell() {
  useWebSocket();

  const connectionStatus = useNexusStore((s) => s.connectionStatus);
  const config = useNexusStore((s) => s.config);
  const setConfig = useNexusStore((s) => s.setConfig);
  const panel = useNexusStore((s) => s.activePanel);
  const setPanel = useNexusStore((s) => s.setPanel);
  const voiceState = useNexusStore((s) => s.voiceState);

  // Pull config over HTTP too, so a cold socket does not leave the UI blank.
  useEffect(() => {
    if (config) return;
    void api
      .settings()
      .then((data) => setConfig(data.config))
      .catch(() => undefined);
  }, [config, setConfig]);

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-void-grid bg-grid">
      {/* First tab stop: keyboard users should not have to walk the whole nav
          rail to reach the thing they came to use. */}
      <a href="#nexus-command" className="skip-link">
        Skip to the command bar
      </a>

      {/* ---- title bar ---- */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-white/[0.06] bg-void-900/70 px-4 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          <div className="flex h-6 w-6 items-center justify-center rounded-md bg-gradient-to-br from-cortex to-cortex-dim shadow-glow">
            <span className="text-[11px] font-bold text-void-950">N</span>
          </div>
          <h1 className="text-sm font-semibold tracking-[0.2em] text-slate-200">NEXUS</h1>
          <span className="hidden text-[10px] text-slate-600 sm:inline">
            AI desktop operating environment
          </span>
        </div>

        <div className="flex items-center gap-4">
          {config && (
            <span
              className={`rounded-full border px-2 py-0.5 text-[10px] uppercase tracking-wider ${
                config.automation_mode === "production"
                  ? "border-signal-warn/40 bg-signal-warn/10 text-signal-warn"
                  : "border-signal-ok/30 bg-signal-ok/10 text-signal-ok"
              }`}
              title={
                config.automation_mode === "production"
                  ? "Real files and network access are enabled"
                  : "Destructive and network actions are blocked"
              }
            >
              {config.automation_mode}
            </span>
          )}

          {voiceState !== "idle" && (
            <span className="text-[10px] uppercase tracking-wider text-cortex">{voiceState}</span>
          )}

          <AgentStatus compact />

          <div className="flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                connectionStatus === "online"
                  ? "bg-signal-ok shadow-[0_0_8px_#3ddc97]"
                  : connectionStatus === "offline"
                    ? "bg-signal-risk"
                    : "bg-signal-warn animate-pulse"
              }`}
            />
            <span className="text-[10px] uppercase tracking-wider text-slate-500">
              {CONNECTION_LABEL[connectionStatus]}
            </span>
          </div>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {/* ---- command center rail ---- */}
        <nav
          aria-label="Nexus sections"
          className="flex w-[68px] shrink-0 flex-col items-center gap-1 border-r border-white/[0.06] bg-void-900/40 py-3 backdrop-blur-xl"
        >
          {NAV.map(({ key, label, icon: Icon }) => {
            const active = panel === key;
            return (
              <button
                key={key}
                onClick={() => setPanel(key)}
                aria-current={active ? "page" : undefined}
                className={`focus-ring group relative flex w-14 flex-col items-center gap-1 rounded-lg py-2.5 transition-colors ${
                  active ? "bg-cortex/10 text-cortex" : "text-slate-500 hover:text-slate-300"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="nav-active"
                    className="absolute left-0 top-1/2 h-6 w-0.5 -translate-y-1/2 rounded-r bg-cortex"
                  />
                )}
                <Icon className="h-4 w-4" />
                <span className="text-[9px] font-medium tracking-wide">{label}</span>
              </button>
            );
          })}
        </nav>

        {/* ---- workspace ---- */}
        <main className="flex min-w-0 flex-1 flex-col gap-3 p-3">
          <div className="flex min-h-0 flex-1 gap-3">
            <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
              <AnimatePresence mode="wait">
                <motion.div
                  key={panel}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  transition={{ duration: 0.15 }}
                  className="flex min-h-0 flex-1 flex-col"
                >
                  {panel === "activity" && <AgentActivity />}
                  {panel === "tasks" && <TaskCenter />}
                  {panel === "kernel" && <KernelPanel />}
                  {panel === "workflows" && <WorkflowPanel />}
                  {panel === "skills" && <SkillsPanel />}
                  {panel === "devices" && <DevicesPanel />}
                  {panel === "apps" && <ApplicationPanel />}
                  {panel === "memory" && (
                    <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-hidden lg:grid-cols-2">
                      <KnowledgePanel />
                      <MemoryPanel />
                    </div>
                  )}
                  {panel === "voice" && (
                    <div className="grid min-h-0 flex-1 grid-cols-1 content-start gap-3 overflow-auto lg:grid-cols-2">
                      <VoiceCenter />
                      <AgentActivity />
                    </div>
                  )}
                  {panel === "settings" && <SettingsPanel />}
                  {panel === "system" && (
                    <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-auto lg:grid-cols-2">
                      <SystemMonitor />
                      <ScreenshotViewer />
                    </div>
                  )}
                  {panel === "developer" && (
                    <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-hidden xl:grid-cols-2">
                      <DeveloperPanel />
                      <IntelligencePanel />
                    </div>
                  )}
                </motion.div>
              </AnimatePresence>
            </div>

            {/* ---- right rail ---- */}
            <aside className="scrollbar-thin hidden w-72 shrink-0 space-y-3 overflow-y-auto xl:block">
              <AgentStatus />
              <TaskTimeline />
              {panel !== "system" && <SystemMonitor />}
              {panel !== "system" && <ScreenshotViewer />}
            </aside>
          </div>

          <div id="nexus-command">
            <CommandBar />
          </div>
        </main>
      </div>

      <AgentOverlay />
      <CommandPalette />
      <PermissionDialog />
      <WorkflowApprovalDialog />
      <NotificationCenter />
    </div>
  );
}
