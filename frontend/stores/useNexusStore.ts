"use client";

import { create } from "zustand";
import type {
  ActivityLog,
  AgentStatus,
  GoalState,
  KernelState,
  QueueEntry,
  NexusConfig,
  Notification,
  PermissionRequest,
  PlanStep,
  SystemStats,
  TaskSummary,
  VoiceState,
  WSFrame,
  WindowInfo,
} from "@/types";

const MAX_LOGS = 400;

/** Which visual tone an event stream line should carry. */
function toneFor(type: string): ActivityLog["tone"] {
  if (type.includes("failed") || type === "task_cancelled") return "error";
  if (type.includes("completed") || type === "action_completed") return "success";
  if (type === "security_check" || type === "permission_required" || type === "audit")
    return "security";
  if (type === "recovery_started" || type === "question_asked") return "warn";
  return "info";
}

/** Lifecycle of the backend socket. `connected` is the boolean projection of this. */
export type ConnectionStatus = "connecting" | "online" | "reconnecting" | "offline";

interface NexusState {
  connected: boolean;
  connectionStatus: ConnectionStatus;
  config: NexusConfig | null;

  agentStatus: AgentStatus | "idle";
  currentTask: TaskSummary | null;
  currentTaskId: string | null;
  currentPlan: PlanStep[];
  currentStepIndex: number;
  /** Derived by the backend from the plan and the steps settled so far. */
  goalState: GoalState | null;
  queue: QueueEntry[];
  paletteOpen: boolean;

  taskHistory: TaskSummary[];
  activityLogs: ActivityLog[];

  voiceState: VoiceState;
  voiceListening: boolean;
  lastTranscript: string;
  speaking: boolean;

  systemStats: SystemStats | null;
  activeWindow: WindowInfo | null;
  currentScreenshot: string | null;

  permissionRequests: PermissionRequest[];
  notifications: Notification[];

  /** Bumped whenever a workflow event arrives, so panels can refetch. */
  workflowRevision: number;
  /** Same, for skill lifecycle and execution events. */
  skillRevision: number;
  deviceRevision: number;
  /** Bumped on every kernel event, so the execution view can refetch. */
  kernelRevision: number;
  /** The kernel execution the UI is following, if any. */
  kernelExecutionId: string | null;
  kernelState: KernelState | null;
  /** The run currently waiting on a human answer, if any. */
  workflowApproval: {
    executionId: string;
    workflowId: string;
    prompt: string;
  } | null;

  activePanel:
    | "activity"
    | "kernel"
    | "tasks"
    | "workflows"
    | "skills"
    | "devices"
    | "apps"
    | "voice"
    | "memory"
    | "system"
    | "developer"
    | "settings";

  // actions
  setConnected: (value: boolean) => void;
  setConnectionStatus: (status: ConnectionStatus) => void;
  setConfig: (config: NexusConfig) => void;
  handleFrame: (frame: WSFrame) => void;
  setTaskHistory: (tasks: TaskSummary[]) => void;
  setCurrentTask: (task: TaskSummary | null) => void;
  setSystemStats: (stats: SystemStats) => void;
  dismissPermission: (requestId: string) => void;
  pushNotification: (n: Omit<Notification, "id" | "timestamp">) => void;
  dismissNotification: (id: string) => void;
  setPanel: (panel: NexusState["activePanel"]) => void;
  dismissWorkflowApproval: () => void;
  bumpSkills: () => void;
  bumpDevices: () => void;
  setKernelExecution: (executionId: string | null) => void;
  setQueue: (queue: QueueEntry[]) => void;
  setPaletteOpen: (open: boolean) => void;
  setVoiceListening: (listening: boolean) => void;
  clearActivity: () => void;
  reset: () => void;
}

let logCounter = 0;

export const useNexusStore = create<NexusState>((set, get) => ({
  connected: false,
  connectionStatus: "connecting",
  config: null,

  agentStatus: "idle",
  currentTask: null,
  currentTaskId: null,
  currentPlan: [],
  currentStepIndex: 0,
  goalState: null,
  queue: [],
  paletteOpen: false,

  taskHistory: [],
  activityLogs: [],

  voiceState: "idle",
  voiceListening: false,
  lastTranscript: "",
  speaking: false,

  systemStats: null,
  activeWindow: null,
  currentScreenshot: null,

  permissionRequests: [],
  notifications: [],

  workflowRevision: 0,
  workflowApproval: null,
  skillRevision: 0,
  deviceRevision: 0,
  kernelRevision: 0,
  kernelExecutionId: null,
  kernelState: null,

  activePanel: "activity",

  // The two connection fields are always written together so they cannot drift.
  setConnected: (value) =>
    set({ connected: value, connectionStatus: value ? "online" : "offline" }),
  setConnectionStatus: (status) =>
    set({ connectionStatus: status, connected: status === "online" }),
  setConfig: (config) => set({ config }),
  setTaskHistory: (taskHistory) => set({ taskHistory }),
  setCurrentTask: (currentTask) => set({ currentTask }),
  setSystemStats: (systemStats) => set({ systemStats }),
  setPanel: (activePanel) => set({ activePanel }),
  dismissWorkflowApproval: () => set({ workflowApproval: null }),
  bumpSkills: () => set((state) => ({ skillRevision: state.skillRevision + 1 })),
  bumpDevices: () => set((state) => ({ deviceRevision: state.deviceRevision + 1 })),
  setKernelExecution: (kernelExecutionId) =>
    set({ kernelExecutionId, kernelState: null }),
  setQueue: (queue) => set({ queue }),
  setPaletteOpen: (paletteOpen) => set({ paletteOpen }),
  setVoiceListening: (voiceListening) => set({ voiceListening }),
  clearActivity: () => set({ activityLogs: [] }),

  dismissPermission: (requestId) =>
    set((state) => ({
      permissionRequests: state.permissionRequests.filter((p) => p.request_id !== requestId),
    })),

  pushNotification: (n) =>
    set((state) => ({
      notifications: [
        {
          ...n,
          id: `n${++logCounter}`,
          timestamp: new Date().toISOString(),
        },
        ...state.notifications,
      ].slice(0, 8),
    })),

  dismissNotification: (id) =>
    set((state) => ({ notifications: state.notifications.filter((n) => n.id !== id) })),

  reset: () =>
    set({
      agentStatus: "idle",
      currentTaskId: null,
      currentPlan: [],
      currentStepIndex: 0,
      permissionRequests: [],
    }),

  handleFrame: (frame) => {
    const { type, payload, message, task_id: taskId } = frame;
    const state = get();

    // Every frame becomes a line in the activity stream, except the noisy ones.
    if (type !== "system_stats" && type !== "pong") {
      const log: ActivityLog = {
        id: `l${++logCounter}`,
        type,
        message,
        timestamp: frame.timestamp,
        taskId,
        tone: toneFor(type),
        detail: payload,
      };
      set({ activityLogs: [...state.activityLogs, log].slice(-MAX_LOGS) });
    }

    switch (type) {
      case "connected":
        set({
          connected: true,
          connectionStatus: "online",
          config: (payload.config as NexusConfig) ?? null,
        });
        break;

      case "agent_started":
        set({
          agentStatus: "planning",
          currentTaskId: taskId,
          currentPlan: [],
          currentStepIndex: 0,
          goalState: null,
        });
        break;

      case "status_changed":
        set({
          agentStatus: (payload.status as AgentStatus) ?? "idle",
          // The backend attaches goal state to status frames as it re-projects
          // it; absent means "unchanged", not "cleared".
          ...(payload.goal_state
            ? { goalState: payload.goal_state as unknown as GoalState }
            : {}),
        });
        break;

      case "plan_created":
        set({
          currentPlan: (payload.steps as PlanStep[]) ?? [],
          currentStepIndex: 0,
        });
        break;

      case "tool_selected": {
        const index = state.currentPlan.findIndex((s) => s.tool === payload.tool);
        if (index >= 0) set({ currentStepIndex: index });
        break;
      }

      case "action_completed":
        set({ currentStepIndex: Math.min(state.currentStepIndex + 1, state.currentPlan.length) });
        break;

      case "screenshot_updated":
        set({ currentScreenshot: (payload.path as string) ?? null });
        break;

      case "observation":
        set({ activeWindow: (payload.active_window as WindowInfo) ?? null });
        break;

      case "permission_required": {
        const req = payload as unknown as PermissionRequest;
        if (req.request_id) {
          set({
            permissionRequests: [
              ...state.permissionRequests.filter((p) => p.request_id !== req.request_id),
              req,
            ],
            agentStatus: "waiting_for_permission",
          });
        }
        break;
      }

      case "permission_resolved":
        set({ permissionRequests: [] });
        break;

      case "voice_state":
        set({
          voiceState: (payload.state as VoiceState) ?? "idle",
          speaking: payload.state === "speaking",
        });
        break;

      case "voice_transcript":
        set({ lastTranscript: (payload.text as string) ?? message });
        break;

      case "system_stats":
        set({ systemStats: payload as SystemStats });
        break;

      case "task_completed":
        set({ agentStatus: "completed", currentStepIndex: state.currentPlan.length });
        get().pushNotification({ tone: "success", title: "Task complete", body: message });
        break;

      case "task_failed":
        set({ agentStatus: "failed" });
        get().pushNotification({ tone: "error", title: "Task failed", body: message });
        break;

      case "task_cancelled":
        set({ agentStatus: "cancelled" });
        get().pushNotification({ tone: "warn", title: "Task cancelled", body: message });
        break;

      case "question_asked":
        set({ agentStatus: "awaiting_user" });
        get().pushNotification({ tone: "warn", title: "Nexus needs input", body: message });
        break;

      // ---- intelligence kernel (phase 15) ------------------------------
      // The kernel publishes on this same bus, so its pipeline is visible in
      // the activity stream like everything else. These cases additionally
      // keep the execution view pointed at the run that is actually happening.
      case "kernel_execution_created":
        set({
          kernelExecutionId: (payload.execution_id as string) ?? taskId ?? null,
          kernelState: (payload.state as KernelState) ?? "CREATED",
          kernelRevision: state.kernelRevision + 1,
        });
        break;

      case "kernel_execution_completed":
        set({
          kernelState: (payload.state as KernelState) ?? "COMPLETED",
          kernelRevision: state.kernelRevision + 1,
        });
        get().pushNotification({ tone: "success", title: "Execution finished", body: message });
        break;

      case "kernel_execution_failed":
        set({
          kernelState: (payload.state as KernelState) ?? "FAILED",
          kernelRevision: state.kernelRevision + 1,
        });
        get().pushNotification({ tone: "error", title: "Execution failed", body: message });
        break;

      case "kernel_execution_cancelled":
        set({
          kernelState: "CANCELLED",
          kernelRevision: state.kernelRevision + 1,
        });
        get().pushNotification({ tone: "warn", title: "Execution cancelled", body: message });
        break;

      case "kernel_permission_required":
        set({
          kernelState: (payload.state as KernelState) ?? "WAITING_FOR_PERMISSION",
          kernelRevision: state.kernelRevision + 1,
        });
        break;

      case "kernel_intent_resolved":
      case "kernel_plan_created":
      case "kernel_capability_resolved":
      case "kernel_policy_checked":
      case "kernel_execution_started":
      case "kernel_action_started":
      case "kernel_action_completed":
      case "kernel_observation_completed":
      case "kernel_verification_completed":
      case "kernel_recovery_started":
      case "kernel_execution_paused":
      case "kernel_execution_resumed":
        set({
          kernelState: (payload.state as KernelState) ?? state.kernelState,
          kernelRevision: state.kernelRevision + 1,
        });
        break;

      // ---- workflows (phase 12) ----------------------------------------
      // An unattended run has nobody watching the screen, so the outcomes it
      // reports are exactly the ones worth interrupting for.
      case "workflow_approval_required":
        set({
          workflowApproval: {
            executionId: (payload.execution_id as string) ?? taskId ?? "",
            workflowId: (payload.workflow_id as string) ?? "",
            prompt: message,
          },
          workflowRevision: state.workflowRevision + 1,
        });
        break;

      case "workflow_completed":
        set({ workflowRevision: state.workflowRevision + 1 });
        get().pushNotification({ tone: "success", title: "Workflow finished", body: message });
        break;

      case "workflow_failed":
        set({ workflowRevision: state.workflowRevision + 1 });
        get().pushNotification({ tone: "error", title: "Workflow failed", body: message });
        break;

      case "workflow_started":
      case "workflow_paused":
      case "workflow_resumed":
      case "workflow_cancelled":
      case "workflow_created":
      case "workflow_updated":
      case "workflow_enabled":
      case "workflow_disabled":
      case "workflow_step_started":
      case "workflow_step_completed":
      case "workflow_step_failed":
      case "workflow_recovery_started":
        set({ workflowRevision: state.workflowRevision + 1 });
        break;

      // ---- skills (phase 13) -------------------------------------------
      case "skill_installed":
      case "skill_enabled":
      case "skill_disabled":
      case "skill_updated":
      case "skill_rolled_back":
      case "skill_removed":
      case "skill_started":
      case "skill_completed":
        set({ skillRevision: state.skillRevision + 1 });
        break;

      case "skill_failed":
        set({ skillRevision: state.skillRevision + 1 });
        get().pushNotification({ tone: "error", title: "Skill failed", body: message });
        break;

      case "skill_permission_required":
        set({ skillRevision: state.skillRevision + 1 });
        get().pushNotification({
          tone: "warn",
          title: "A skill needs permission",
          body: message,
        });
        break;

      // ---- devices and remote tasks (phase 14) -------------------------
      // A device joining, being trusted or being revoked is a security event,
      // not a status change: each of the three gets the user's attention
      // rather than only bumping a counter behind a panel they may not be on.
      case "device_trust_requested":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({
          tone: "warn",
          title: "A device wants to pair",
          body: `${message} — code ${(payload.verification_code as string) ?? "?"}`,
        });
        break;

      case "device_trusted":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({ tone: "success", title: "Device trusted", body: message });
        break;

      case "device_revoked":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({ tone: "warn", title: "Device access withdrawn", body: message });
        break;

      case "device_offline":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({ tone: "warn", title: "Device offline", body: message });
        break;

      case "device_registered":
      case "device_online":
      case "device_capabilities_updated":
      case "remote_task_created":
      case "remote_task_dispatched":
      case "remote_task_started":
      case "remote_task_progress":
      case "remote_task_completed":
      case "remote_task_cancelled":
        set({ deviceRevision: state.deviceRevision + 1 });
        break;

      case "remote_task_waiting":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({
          tone: "warn",
          title: "A remote task is waiting for its device",
          body: message,
        });
        break;

      case "remote_task_failed":
        set({ deviceRevision: state.deviceRevision + 1 });
        get().pushNotification({ tone: "error", title: "Remote task failed", body: message });
        break;

      case "notification":
        if (payload.action_required) {
          get().pushNotification({
            tone: "warn",
            title: (payload.title as string) ?? "Nexus",
            body: message,
          });
        }
        break;

      default:
        break;
    }
  },
}));
