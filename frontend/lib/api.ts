import type {
  KnowledgeDocument,
  KnowledgeStats,
  NexusConfig,
  PermissionRequest,
  QueueEntry,
  SystemStats,
  TaskPriority,
  SkillCatalogue,
  SkillExecution,
  SkillInfo,
  SkillPermissionGrant,
  SkillResult,
  SkillTrust,
  SkillValidation,
  DeviceInfo,
  DispatchOutcome,
  KernelCapabilityEntry,
  KernelExecution,
  KernelMetrics,
  KernelResult,
  KernelTimelineEntry,
  DistributedMetricsSnapshot,
  DistributedStatus,
  PairingRequestInfo,
  RemoteTaskInfo,
  TaskSummary,
  ToolInfo,
  WindowInfo,
  WorkflowDef,
  WorkflowDraftResult,
  WorkflowDryRun,
  WorkflowExplanation,
  WorkflowRun,
  WorkflowStatusReport,
  WorkflowTemplate,
} from "@/types";

/** Requests go through Next's rewrite, so the browser sees one origin. */
const BASE = "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? body.error ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(`${response.status}: ${detail}`);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () =>
    request<{
      status: string;
      mode: string;
      ai_configured: boolean;
      tools: number;
      capabilities: Record<string, boolean>;
    }>("/api/health"),

  aiHealth: () =>
    request<{ configured: boolean; healthy: boolean; error: string; model: string }>(
      "/api/health/ai",
    ),

  sendCommand: (text: string, wait = false) =>
    request<{ task_id: string; status: string; warnings: string[] }>("/api/command", {
      method: "POST",
      body: JSON.stringify({ text, wait, source: "text" }),
    }),

  previewAction: (tool: string, parameters: Record<string, unknown>) =>
    request<{ allowed: boolean; reason: string; risk_level: number }>("/api/command/preview", {
      method: "POST",
      body: JSON.stringify({ tool, parameters }),
    }),

  tools: () => request<{ count: number; tools: ToolInfo[] }>("/api/tools"),

  tasks: (limit = 30) =>
    request<{ tasks: TaskSummary[]; active_task_id: string | null }>(`/api/tasks?limit=${limit}`),

  task: (id: string) => request<TaskSummary>(`/api/tasks/${id}`),

  cancelTask: (id: string) =>
    request<{ cancelled: boolean }>(`/api/tasks/${id}/cancel`, { method: "POST" }),

  cancelAll: () => request<{ cancelled: number }>("/api/tasks/cancel-all", { method: "POST" }),

  /** Phase 7 queue: what is waiting, in the order it will run. */
  queue: () =>
    request<{ queue: QueueEntry[]; depth: number; active_task_id: string | null }>("/api/queue"),

  pauseTask: (id: string) =>
    request<{ paused: boolean }>(`/api/tasks/${id}/pause`, { method: "POST" }),

  resumeTask: (id: string) =>
    request<{ resumed: boolean }>(`/api/tasks/${id}/resume`, { method: "POST" }),

  prioritiseTask: (id: string, priority: TaskPriority) =>
    request<{ priority: string }>(`/api/tasks/${id}/priority`, {
      method: "POST",
      body: JSON.stringify({ priority }),
    }),

  retryTask: (id: string) =>
    request<{ task_id: string; retry_of: string }>(`/api/tasks/${id}/retry`, { method: "POST" }),

  /** Runs the real system diagnostic. Slow: it opens devices and calls out. */
  diagnostics: (only?: string) =>
    request<{
      status: string;
      ready: boolean;
      checks: Array<{ name: string; level: string; detail: string; duration_ms: number }>;
      failures: number;
      warnings: number;
    }>(`/api/diagnostics${only ? `?only=${encodeURIComponent(only)}` : ""}`),

  /** Phase 11 intelligence layer: models, routing, usage, profiles, dataset. */
  intelligence: () => request<Record<string, unknown>>("/api/intelligence"),

  errorCatalog: () =>
    request<{ errors: Array<{ code: string; recoverable: boolean; user_message: string }> }>(
      "/api/errors",
    ),

  interruptedTasks: () =>
    request<{ interrupted: Array<Record<string, unknown>>; count: number }>(
      "/api/tasks/interrupted",
    ),

  resumeInterrupted: (id: string) =>
    request<{ task_id: string; resumed_from: string }>(`/api/tasks/interrupted/${id}/resume`, {
      method: "POST",
    }),

  discardInterrupted: (id: string) =>
    request<{ discarded: boolean }>(`/api/tasks/interrupted/${id}`, { method: "DELETE" }),

  /** Phase 5 knowledge store. */
  knowledge: () =>
    request<{ stats: KnowledgeStats; documents: KnowledgeDocument[] }>("/api/memory/knowledge"),

  addKnowledge: (payload: { text?: string; path?: string; title?: string; source?: string }) =>
    request<{ doc_id: string; chunks: number }>("/api/memory/knowledge", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  forgetKnowledge: (docId: string) =>
    request<{ chunks_removed: number }>(`/api/memory/knowledge/${docId}`, { method: "DELETE" }),

  /** What the planner would actually receive for a request, and why. */
  planningContext: (requestText: string) =>
    request<{
      context: string;
      used_rag: boolean;
      searched: boolean;
      strategies: Array<Record<string, unknown>>;
      hits: Array<Record<string, unknown>>;
      dropped: string[];
    }>(`/api/memory/context?request=${encodeURIComponent(requestText)}`),

  /** Emergency stop: halts tasks, input, browser and voice in one call. */
  stopEverything: (reason = "operator pressed stop") =>
    request<{ stopped: boolean; detail: Record<string, unknown>; errors: string[] }>(
      "/api/stop",
      { method: "POST", body: JSON.stringify({ reason }) },
    ),

  permissions: () => request<{ pending: PermissionRequest[] }>("/api/permissions"),

  resolvePermission: (requestId: string, approved: boolean, remember = false) =>
    request<{ approved: boolean }>(`/api/permissions/${requestId}`, {
      method: "POST",
      body: JSON.stringify({ approved, remember }),
    }),

  audit: (limit = 200, taskId?: string) =>
    request<{ entries: Array<Record<string, unknown>> }>(
      `/api/audit?limit=${limit}${taskId ? `&task_id=${taskId}` : ""}`,
    ),

  system: () =>
    request<{
      stats: SystemStats;
      active_window: WindowInfo;
      browser: { running: boolean; tabs: unknown[] };
      ai: Record<string, unknown>;
    }>("/api/system"),

  apps: () =>
    request<{
      known: Array<{ key: string; display: string; installed: boolean }>;
      open_windows: WindowInfo[];
    }>("/api/apps"),

  settings: () =>
    request<{ config: NexusConfig; preferences: Record<string, unknown> }>("/api/settings"),

  updatePreferences: (values: Record<string, unknown>) =>
    request<{ applied: Record<string, unknown>; errors: string[] }>(
      "/api/settings/preferences",
      { method: "PATCH", body: JSON.stringify({ values }) },
    ),

  voiceStatus: () =>
    request<{
      state: string;
      listening: boolean;
      wake_word: string;
      stt: { provider: string; client_side: boolean; available: boolean };
      tts: { provider: string; available: boolean };
    }>("/api/voice/status"),

  voiceStart: () => request<{ listening: boolean; mode: string }>("/api/voice/start", { method: "POST" }),

  voiceStop: () => request<{ listening: boolean }>("/api/voice/stop", { method: "POST" }),

  submitTranscript: (text: string, speakReply = true) =>
    request<{ accepted: boolean; task_id?: string; speech?: string; reason?: string }>(
      "/api/voice/transcript",
      { method: "POST", body: JSON.stringify({ text, speak_reply: speakReply }) },
    ),

  speak: (text: string) =>
    request<{ spoken: boolean }>("/api/voice/speak", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),

  screenshotUrl: (path?: string | null) => {
    if (!path) return "/api/screenshot/latest";
    const name = path.split(/[\\/]/).pop();
    return name ? `/api/screenshot/${name}` : "/api/screenshot/latest";
  },

  // ---- Phase 12 workflows ------------------------------------------------

  workflows: () =>
    request<{ workflows: WorkflowDef[]; count: number; active_runs: WorkflowRun[] }>(
      "/api/workflows",
    ),

  workflow: (id: string, version?: number) =>
    request<WorkflowDef>(`/api/workflows/${id}${version ? `?version=${version}` : ""}`),

  workflowStatus: () => request<WorkflowStatusReport>("/api/workflows/status"),

  workflowTemplates: () =>
    request<{ templates: WorkflowTemplate[] }>("/api/workflows/templates"),

  createFromTemplate: (key: string) =>
    request<{ workflow: WorkflowDef; warning: string }>(`/api/workflows/templates/${key}`, {
      method: "POST",
    }),

  createWorkflow: (workflow: Partial<WorkflowDef>) =>
    request<{ workflow: WorkflowDef; warning: string }>("/api/workflows", {
      method: "POST",
      body: JSON.stringify({ workflow }),
    }),

  updateWorkflow: (id: string, workflow: Partial<WorkflowDef>) =>
    request<{ workflow: WorkflowDef; version: number }>(`/api/workflows/${id}`, {
      method: "PUT",
      body: JSON.stringify({ workflow }),
    }),

  deleteWorkflow: (id: string) =>
    request<{ deleted: boolean }>(`/api/workflows/${id}`, { method: "DELETE" }),

  /** Draft a workflow from a sentence. Executes nothing. */
  designWorkflow: (text: string, save = false) =>
    request<WorkflowDraftResult>("/api/workflows/design", {
      method: "POST",
      body: JSON.stringify({ text, save }),
    }),

  editWorkflow: (id: string, instruction: string, save = false) =>
    request<WorkflowDraftResult>(`/api/workflows/${id}/edit`, {
      method: "POST",
      body: JSON.stringify({ instruction, save }),
    }),

  explainWorkflow: (id: string, stepId?: string) =>
    request<WorkflowExplanation & { explanation?: string }>(
      `/api/workflows/${id}/explain${stepId ? `?step_id=${encodeURIComponent(stepId)}` : ""}`,
    ),

  grantWorkflowPermissions: (id: string, permissions: string[]) =>
    request<{ message: string; approved: string[]; outstanding: string[] }>(
      `/api/workflows/${id}/permissions`,
      { method: "POST", body: JSON.stringify({ permissions }) },
    ),

  enableWorkflow: (id: string) =>
    request<{ enabled: boolean; message: string }>(`/api/workflows/${id}/enable`, {
      method: "POST",
    }),

  disableWorkflow: (id: string) =>
    request<{ enabled: boolean; message: string }>(`/api/workflows/${id}/disable`, {
      method: "POST",
    }),

  /** Reports what would happen. Executes nothing. */
  dryRunWorkflow: (id: string) =>
    request<WorkflowDryRun>(`/api/workflows/${id}/dry-run`, { method: "POST" }),

  runWorkflow: (id: string, force = false) =>
    request<{ started: boolean; execution_id: string; reason: string }>(
      `/api/workflows/${id}/run`,
      { method: "POST", body: JSON.stringify({ force }) },
    ),

  pauseRun: (executionId: string) =>
    request<{ paused: boolean; message: string }>(
      `/api/workflows/executions/${executionId}/pause`,
      { method: "POST" },
    ),

  resumeRun: (executionId: string) =>
    request<{ resumed: boolean; message: string }>(
      `/api/workflows/executions/${executionId}/resume`,
      { method: "POST" },
    ),

  cancelRun: (executionId: string) =>
    request<{ cancelled: boolean; message: string }>(
      `/api/workflows/executions/${executionId}/cancel`,
      { method: "POST" },
    ),

  approveRun: (executionId: string, approved: boolean) =>
    request<{ approved: boolean; message: string }>(
      `/api/workflows/executions/${executionId}/approve`,
      { method: "POST", body: JSON.stringify({ approved }) },
    ),

  workflowRun: (executionId: string) =>
    request<WorkflowRun>(`/api/workflows/executions/${executionId}`),

  workflowHistory: (id: string, limit = 50) =>
    request<{ history: WorkflowRun[]; count: number }>(
      `/api/workflows/${id}/history?limit=${limit}`,
    ),

  // ---- Phase 13 skills ---------------------------------------------------

  skills: () =>
    request<{ skills: SkillInfo[]; count: number; status: Record<string, unknown> }>(
      "/api/skills",
    ),

  skill: (id: string) => request<SkillInfo>(`/api/skills/${id}`),

  skillCapabilities: () => request<SkillCatalogue>("/api/skills/capabilities"),

  searchSkills: (q: string) =>
    request<{ skills: SkillInfo[]; count: number }>(
      `/api/skills/search?q=${encodeURIComponent(q)}`,
    ),

  /** Validates a manifest without installing it. Imports nothing. */
  validateSkill: (manifest: Record<string, unknown>) =>
    request<SkillValidation>("/api/skills/validate", {
      method: "POST",
      body: JSON.stringify({ manifest }),
    }),

  installSkill: (manifest: Record<string, unknown>, trust = "unknown") =>
    request<{ skill: SkillInfo; validation: SkillValidation }>("/api/skills/install", {
      method: "POST",
      body: JSON.stringify({ manifest, trust }),
    }),

  /** The only way a skill's Python becomes importable. */
  setSkillTrust: (id: string, trust: SkillTrust) =>
    request<{ trust: string; message: string }>(`/api/skills/${id}/trust`, {
      method: "POST",
      body: JSON.stringify({ trust }),
    }),

  grantSkillPermission: (
    id: string,
    permission: string,
    scope = "",
    persistent = true,
  ) =>
    request<{ message: string; granted: SkillPermissionGrant[]; outstanding: string[] }>(
      `/api/skills/${id}/permissions`,
      { method: "POST", body: JSON.stringify({ permission, scope, persistent }) },
    ),

  revokeSkillPermission: (id: string, permission: string) =>
    request<{ message: string; status: string }>(
      `/api/skills/${id}/permissions/${encodeURIComponent(permission)}`,
      { method: "DELETE" },
    ),

  enableSkill: (id: string) =>
    request<{ enabled: boolean; message: string }>(`/api/skills/${id}/enable`, {
      method: "POST",
    }),

  disableSkill: (id: string) =>
    request<{ enabled: boolean; message: string }>(`/api/skills/${id}/disable`, {
      method: "POST",
    }),

  updateSkill: (id: string, manifest: Record<string, unknown>) =>
    request<{ updated: boolean; message: string; skill: SkillInfo }>(
      `/api/skills/${id}/update`,
      { method: "POST", body: JSON.stringify({ manifest }) },
    ),

  rollbackSkill: (id: string) =>
    request<{ rolled_back: boolean; message: string; skill: SkillInfo }>(
      `/api/skills/${id}/rollback`,
      { method: "POST" },
    ),

  removeSkill: (id: string) =>
    request<{ removed: boolean }>(`/api/skills/${id}`, { method: "DELETE" }),

  executeSkill: (
    id: string,
    inputs: Record<string, unknown> = {},
    oncePermissions: Array<{ permission: string; scope?: string }> = [],
  ) =>
    request<SkillResult>(`/api/skills/${id}/execute`, {
      method: "POST",
      body: JSON.stringify({ inputs, once_permissions: oncePermissions }),
    }),

  skillExecutions: (skillId = "", limit = 50) =>
    request<{ executions: SkillExecution[]; count: number }>(
      `/api/skills/executions?limit=${limit}${skillId ? `&skill_id=${skillId}` : ""}`,
    ),

  skillEvents: (limit = 50) =>
    request<{ events: Array<Record<string, unknown>> }>(`/api/skills/events?limit=${limit}`),

  devPackages: () =>
    request<{ packages: Array<Record<string, unknown>>; directory: string }>(
      "/api/skills/dev/packages",
    ),

  devValidate: (name: string) =>
    request<SkillValidation>(`/api/skills/dev/${name}/validate`, { method: "POST" }),

  devReload: (name: string) =>
    request<{ reloaded: boolean; message: string }>(`/api/skills/dev/${name}/reload`, {
      method: "POST",
    }),
  // ---- Phase 14 devices --------------------------------------------------

  devices: () =>
    request<{ devices: DeviceInfo[]; count: number; status: DistributedStatus }>(
      "/api/devices",
    ),

  device: (id: string) => request<DeviceInfo>(`/api/devices/${id}`),

  distributedStatus: () => request<DistributedStatus>("/api/devices/status"),

  /** Latency and availability. Never payloads. */
  distributedMetrics: (limit = 50) =>
    request<DistributedMetricsSnapshot>(`/api/devices/metrics?limit=${limit}`),

  deviceCapabilities: (id: string) =>
    request<{
      device_id: string;
      capabilities: DeviceInfo["capabilities"];
      resource_summary: DeviceInfo["resource_summary"];
      applications: string[];
    }>(`/api/devices/${id}/capabilities`),

  deviceStatus: (id: string) =>
    request<{
      device_id: string;
      status: string;
      trust_state: string;
      executable: boolean;
      last_seen: string;
      missed_heartbeats: number;
      stale: boolean;
    }>(`/api/devices/${id}/status`),

  /** Ask a device right now whether it is there. */
  probeDevice: (id: string) =>
    request<{ answered: boolean; status: string; last_seen: string }>(
      `/api/devices/${id}/probe`,
      { method: "POST" },
    ),

  pollDevices: () =>
    request<{ answered: string[]; silent: string[]; went_offline: string[] }>(
      "/api/devices/poll",
      { method: "POST" },
    ),

  pairings: () =>
    request<{ pairings: PairingRequestInfo[]; count: number }>("/api/devices/pairings"),

  /**
   * Approve a pairing. The response carries the device credential once and
   * only once — it is handed to the joining device and never shown again.
   */
  approvePairing: (requestId: string) =>
    request<{
      device_id: string;
      device: DeviceInfo;
      credential: string;
      credential_fingerprint: string;
      trusted: boolean;
    }>(`/api/devices/pairings/${requestId}/approve`, { method: "POST" }),

  denyPairing: (requestId: string) =>
    request<{ denied: boolean }>(`/api/devices/pairings/${requestId}/deny`, {
      method: "POST",
    }),

  /** The only way a device becomes able to execute anything. */
  trustDevice: (id: string) =>
    request<{ trust_state: string; message: string }>(`/api/devices/${id}/trust`, {
      method: "POST",
    }),

  revokeDevice: (id: string) =>
    request<{ trust_state: string; message: string }>(`/api/devices/${id}/revoke`, {
      method: "POST",
    }),

  blockDevice: (id: string) =>
    request<{ trust_state: string; message: string }>(`/api/devices/${id}/block`, {
      method: "POST",
    }),

  unblockDevice: (id: string) =>
    request<{ trust_state: string; message: string }>(`/api/devices/${id}/unblock`, {
      method: "POST",
    }),

  removeDevice: (id: string) =>
    request<{ removed: boolean }>(`/api/devices/${id}`, { method: "DELETE" }),

  remoteTasks: (limit = 50) =>
    request<{ active: RemoteTaskInfo[]; recent: RemoteTaskInfo[]; count: number }>(
      `/api/devices/tasks?limit=${limit}`,
    ),

  remoteTask: (taskId: string) => request<RemoteTaskInfo>(`/api/devices/tasks/${taskId}`),

  remoteTaskHistory: (limit = 50, deviceId = "") =>
    request<{ history: Array<Record<string, unknown>>; count: number }>(
      `/api/devices/tasks/history?limit=${limit}${deviceId ? `&device_id=${deviceId}` : ""}`,
    ),

  sendRemoteTask: (payload: {
    target_device: string;
    tool?: string;
    skill_id?: string;
    parameters?: Record<string, unknown>;
    resources?: Record<string, { location: string; relative?: string }>;
    timeout?: number;
    dispatch?: boolean;
    force?: boolean;
  }) =>
    request<DispatchOutcome>("/api/devices/tasks", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  cancelRemoteTask: (taskId: string) =>
    request<{ cancelled: boolean; message: string }>(
      `/api/devices/tasks/${taskId}/cancel`,
      { method: "POST" },
    ),

  pauseRemoteTask: (taskId: string) =>
    request<{ paused: boolean; message: string }>(`/api/devices/tasks/${taskId}/pause`, {
      method: "POST",
    }),

  resumeRemoteTask: (taskId: string) =>
    request<DispatchOutcome>(`/api/devices/tasks/${taskId}/resume`, { method: "POST" }),

  // ---- intelligence kernel (phase 15) --------------------------------
  kernelExecute: (payload: {
    request?: string;
    kind?: "direct" | "tool" | "skill" | "workflow" | "remote" | "desktop";
    source?: "text" | "voice" | "api";
    tool?: string;
    skill_id?: string;
    workflow_id?: string;
    target_device?: string;
    parameters?: Record<string, unknown>;
    limits?: Record<string, number>;
    wait?: boolean;
  }) =>
    request<{
      accepted: boolean;
      warnings: string[];
      execution_id?: string;
      state?: string;
      result?: KernelResult;
    }>("/api/kernel/execute", { method: "POST", body: JSON.stringify(payload) }),

  kernelExecutions: (limit = 30) =>
    request<{ active: KernelExecution[]; history: KernelResult[] }>(
      `/api/kernel/executions?limit=${limit}`,
    ),

  kernelExecution: (executionId: string) =>
    request<KernelExecution>(`/api/kernel/executions/${executionId}`),

  kernelState: (executionId: string) =>
    request<{
      execution_id: string;
      state: string;
      paused?: boolean;
      steps_done?: number;
      steps_total?: number;
      risk?: number;
      device?: string;
      live: boolean;
    }>(`/api/kernel/executions/${executionId}/state`),

  kernelResult: (executionId: string) =>
    request<KernelResult>(`/api/kernel/executions/${executionId}/result`),

  kernelTimeline: (executionId: string) =>
    request<{
      execution_id: string;
      timeline: KernelTimelineEntry[];
      events: Array<Record<string, unknown>>;
    }>(`/api/kernel/executions/${executionId}/timeline`),

  kernelCancel: (executionId: string) =>
    request<{ execution_id: string; cancelled: boolean }>(
      `/api/kernel/executions/${executionId}/cancel`,
      { method: "POST" },
    ),

  kernelPause: (executionId: string) =>
    request<{ execution_id: string; paused: boolean; reason: string }>(
      `/api/kernel/executions/${executionId}/pause`,
      { method: "POST" },
    ),

  kernelResume: (executionId: string) =>
    request<{ execution_id: string; resumed: boolean; reason: string }>(
      `/api/kernel/executions/${executionId}/resume`,
      { method: "POST" },
    ),

  kernelMetrics: () => request<KernelMetrics>("/api/kernel/metrics"),

  kernelCapabilities: () =>
    request<{
      aliases: Record<string, string>;
      capabilities: KernelCapabilityEntry[];
      counts: Record<string, number>;
    }>("/api/kernel/capabilities"),
};
