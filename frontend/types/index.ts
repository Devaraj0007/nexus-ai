export type AgentStatus =
  | "pending"
  | "queued"
  | "planning"
  | "waiting_for_permission"
  | "executing"
  | "verifying"
  | "recovering"
  | "awaiting_user"
  | "completed"
  | "failed"
  | "cancelled";

export type VoiceState =
  | "idle"
  | "listening"
  | "transcribing"
  | "thinking"
  | "planning"
  | "executing"
  | "verifying"
  | "speaking"
  | "completed"
  | "error";

export interface WSFrame {
  type: string;
  task_id: string | null;
  message: string;
  timestamp: string;
  payload: Record<string, unknown>;
}

export interface ActivityLog {
  id: string;
  type: string;
  message: string;
  timestamp: string;
  taskId: string | null;
  tone: "info" | "success" | "warn" | "error" | "security";
  detail?: Record<string, unknown>;
}

export interface PlanStep {
  tool: string;
  parameters: Record<string, unknown>;
  description: string;
  expectation?: string;
}

export interface StepRecord {
  index: number;
  tool: string;
  parameters: Record<string, unknown>;
  description: string;
  expectation: string;
  success: boolean;
  message: string;
  error: string;
  evidence: string | null;
  duration_ms: number;
  risk_level: number;
  verification: { verdict?: string; confidence?: number; evidence?: string };
}

export interface TaskSummary {
  task_id: string;
  request: string;
  source: string;
  status: AgentStatus;
  error: string;
  question: string;
  final: { speech?: string; detail?: string };
  created_at: string;
  updated_at: string;
  finished_at: string;
  risk_level: number;
  step_count: number;
  completed_count: number;
  steps?: StepRecord[];
  plan?: PlanStep[];
  goal_state?: GoalState;
  budget?: ReasoningBudget;
  evaluation?: TaskEvaluation;
  validation?: { valid: boolean; summary: string };
}

export interface PermissionRequest {
  request_id: string;
  task_id: string;
  tool: string;
  parameters: Record<string, unknown>;
  risk_level: number;
  risk_label: string;
  reason: string;
  created_at: string;
}

export interface SystemStats {
  cpu_percent?: number;
  cpu_per_core?: number[];
  memory?: { total_gb: number; used_gb: number; available_gb: number; percent: number };
  disk?: { total_gb: number; free_gb: number; percent: number };
  process_count?: number;
  gpu?: {
    available: boolean;
    name?: string;
    utilisation_percent?: number;
    memory_used_mb?: number;
    memory_total_mb?: number;
    temperature_c?: number;
  };
  static?: Record<string, unknown>;
}

export interface WindowInfo {
  handle: number;
  title: string;
  process_name: string;
  pid: number;
  rect: number[];
}

export interface NexusConfig {
  automation_mode: "test" | "production";
  security_level: string;
  nvidia_model: string;
  nvidia_configured: boolean;
  max_steps: number;
  voice_enabled: boolean;
  stt_provider: string;
  tts_provider: string;
  wake_word: string;
  workspace_roots: string[];
}

export interface ToolInfo {
  name: string;
  description: string;
  category: string;
  permission_level: number;
  risk_label: string;
  destructive: boolean;
  external: boolean;
}

/* ---- phase 7: goal state, reasoning budget, queue ---- */

export type TaskPriority = "low" | "normal" | "high" | "urgent";

export type QueueEntryState = "queued" | "running" | "paused" | "done" | "cancelled";

export interface QueueEntry {
  task_id: string;
  request: string;
  source: string;
  priority: TaskPriority;
  state: QueueEntryState;
  sequence: number;
  attempts: number;
  created_at: string;
  updated_at: string;
}

export interface SubGoal {
  key: string;
  description: string;
  tool: string;
  index: number;
  status: "pending" | "done" | "failed" | "skipped";
}

export interface GoalState {
  goal: string;
  status: string;
  complexity: string;
  completed: string[];
  remaining: string[];
  failed: string[];
  current: SubGoal | null;
  next_action: string;
  progress: number;
  subgoals: SubGoal[];
}

export interface ReasoningBudget {
  complexity: string;
  use_ai: boolean;
  max_tokens: number;
  max_steps: number;
}

/** Post-task self-critique. Advisory only — never an instruction. */
export interface TaskEvaluation {
  succeeded: boolean;
  steps_run: number;
  steps_failed: number;
  steps_skipped: number;
  recovery_attempts: number;
  duration_ms: number;
  efficiency: number;
  summary: string;
  findings: Array<{ code: string; message: string; step_index: number | null }>;
  advisory_only: boolean;
}

/* ---- phase 5: knowledge store ---- */

export interface KnowledgeDocument {
  doc_id: string;
  title: string;
  source: string;
  trust: string;
  embedder: string;
  added_at: string;
  chunks: number;
  chars: number;
}

export interface KnowledgeStats {
  documents: number;
  chunks: number;
  searchable: number;
  stale: number;
  embedder: string;
  remote_embeddings: boolean;
  enabled: boolean;
}

export interface Notification {
  id: string;
  tone: "info" | "success" | "warn" | "error";
  title: string;
  body: string;
  timestamp: string;
}

// ---------------------------------------------------------------------------
// Workflows (phase 12)
// ---------------------------------------------------------------------------

export type WorkflowStatus =
  | "draft"
  | "enabled"
  | "paused"
  | "running"
  | "waiting"
  | "completed"
  | "failed"
  | "cancelled"
  | "disabled";

export type ExecutionState =
  | "created"
  | "validating"
  | "ready"
  | "running"
  | "waiting_for_condition"
  | "waiting_for_permission"
  | "waiting_for_approval"
  | "paused"
  | "recovering"
  | "completed"
  | "failed"
  | "cancelled";

export type TriggerType =
  | "manual"
  | "schedule"
  | "application_event"
  | "file_event"
  | "system_event"
  | "task_completed"
  | "workflow_completed"
  | "user_command";

export interface WorkflowTrigger {
  type: TriggerType;
  schedule_kind: string | null;
  at: string;
  weekday: number | null;
  interval_seconds: number;
  event_name: string;
  path_prefix: string;
  extensions: string[];
  application: string;
}

export interface WorkflowStepDef {
  step_id: string;
  kind: string;
  action: string;
  parameters: Record<string, unknown>;
  description: string;
  depends_on: string[];
  timeout: number;
  risk: string;
  permissions: string[];
  optional: boolean;
  verification: { method: string; expected_state: string; timeout: number };
  approval_prompt: string;
}

export interface ValidationIssue {
  code: string;
  message: string;
  severity: string;
  step_id: string;
}

export interface WorkflowValidation {
  valid: boolean;
  summary: string;
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
}

export interface WorkflowExplanation {
  summary: string;
  lines: string[];
  trigger: string;
  applications: string[];
  action_count: number;
  risk: string;
  permissions: string[];
}

export interface WorkflowDef {
  workflow_id: string;
  name: string;
  description: string;
  version: number;
  status: WorkflowStatus;
  trigger: WorkflowTrigger;
  steps: WorkflowStepDef[];
  risk: string;
  owner: string;
  created_at: string;
  updated_at: string;
  required_permissions: string[];
  approved_permissions: string[];
  /** Present on list responses. */
  valid?: boolean;
  explanation?: string | WorkflowExplanation;
  validation?: WorkflowValidation;
  versions?: number[];
}

export interface WorkflowStepResult {
  step_id: string;
  success: boolean;
  attempts: number;
  duration_ms: number;
  message: string;
  error: string;
  verification: string;
  skipped: boolean;
}

export interface WorkflowArtifact {
  type: string;
  value: string;
  created_by_step: string;
  created_at: string;
}

export interface WorkflowRun {
  execution_id: string;
  workflow_id: string;
  workflow_version: number;
  state: ExecutionState;
  current_step: string;
  completed_steps: WorkflowStepResult[];
  failed_step: WorkflowStepResult | null;
  artifacts: WorkflowArtifact[];
  error: string;
  pending_approval: string;
  started_at: string;
  finished_at: string;
  triggered_by: string;
  dry_run: boolean;
  /** Added by the manager for active runs. */
  workflow_name?: string;
  reason?: string;
  total_steps?: number;
}

export interface WorkflowTemplate {
  key: string;
  name: string;
  description: string;
  steps: number;
  risk: string;
  trigger: WorkflowTrigger;
  required_permissions: string[];
}

export interface WorkflowSchedule {
  workflow_id: string;
  name: string;
  next_run: string;
  last_run: string;
  last_result: string;
  missed_runs: number;
  active: boolean;
}

export interface WorkflowStatusReport {
  active_runs: WorkflowRun[];
  max_concurrent: number;
  schedules: WorkflowSchedule[];
  scheduler_running: boolean;
  missed_runs: Array<Record<string, unknown>>;
  trigger_registrations: Array<Record<string, unknown>>;
  file_watcher_running: boolean;
  application_watcher_running: boolean;
  notifications: Array<{
    kind: string;
    title: string;
    message: string;
    severity: string;
    created_at: string;
    action_required: boolean;
  }>;
}

export interface WorkflowDryRun {
  workflow_id: string;
  name: string;
  valid: boolean;
  validation: WorkflowValidation;
  risk: string;
  required_permissions: string[];
  unapproved_permissions: string[];
  waves: string[][];
  parallel_batches: string[][];
  steps: Array<{
    step_id: string;
    description: string;
    action: string;
    risk: string;
    verification: string;
    permissions: string[];
  }>;
  executed: boolean;
}

export interface WorkflowDraftResult {
  workflow: WorkflowDef;
  validation: WorkflowValidation;
  source: string;
  ready: boolean;
  needs_permissions: string[];
  notes: string[];
  explanation: WorkflowExplanation;
  executed: boolean;
  saved: boolean;
}

// ---------------------------------------------------------------------------
// Skills (phase 13)
// ---------------------------------------------------------------------------

export type SkillStatus =
  | "discovered"
  | "validating"
  | "installed"
  | "enabled"
  | "disabled"
  | "updated"
  | "removed";

export type SkillTrust = "trusted" | "untrusted" | "unknown" | "blocked";

export interface SkillPermissionGrant {
  permission: string;
  scope: string;
  persistent: boolean;
}

export interface SkillValidation {
  valid: boolean;
  summary: string;
  errors: Array<{ code: string; message: string; severity: string }>;
  warnings: Array<{ code: string; message: string; severity: string }>;
}

export interface SkillInfo {
  skill_id: string;
  name: string;
  version: string;
  description: string;
  kind: "declarative" | "python";
  status: SkillStatus;
  trust: SkillTrust;
  location: string;
  permissions: string[];
  tools: string[];
  dependencies: Array<{ skill: string; version: string } | string>;
  granted: SkillPermissionGrant[];
  ungranted_permissions: string[];
  installed_at: string;
  updated_at: string;
  last_error: string;
  manifest: Record<string, unknown>;
  /** Present on the detail response. */
  validation?: SkillValidation;
  history?: Array<{ version: string; updated_at: string }>;
  executions?: SkillExecution[];
}

export interface SkillToolCall {
  tool: string;
  success: boolean;
  duration_ms: number;
  error: string;
  verification: string;
}

export interface SkillExecution {
  execution_id: string;
  skill_id: string;
  skill_version: string;
  status: string;
  error_code: string | null;
  errors: string[];
  duration_ms: number;
  tool_calls: SkillToolCall[];
  verification: Record<string, unknown>;
  output_keys: string[];
  started_at: string;
  finished_at: string;
}

export interface SkillResult {
  status: string;
  output: Record<string, unknown>;
  verification: Record<string, unknown>;
  errors: string[];
  error_code: string | null;
  skill_id: string;
  execution_id: string;
  duration_ms: number;
  tool_calls: SkillToolCall[];
}

export interface SkillCapability {
  skill_id: string;
  name: string;
  description: string;
  inputs: string[];
  tools: string[];
  permissions: string[];
  applications: string[];
  available: boolean;
  unavailable_reason: string;
}

export interface SkillCatalogue {
  skills: SkillCapability[];
  available_skills: string[];
  tools: string[];
  tool_count: number;
  skill_count: number;
}

// ---------------------------------------------------------------------------
// Phase 14 — devices and remote tasks
// ---------------------------------------------------------------------------

export type DeviceStatus = "ONLINE" | "OFFLINE" | "CONNECTING" | "UNAVAILABLE" | "BLOCKED";
export type DeviceTrust = "PENDING" | "TRUSTED" | "REVOKED" | "BLOCKED";

export type RemoteTaskStatus =
  | "QUEUED"
  | "DISPATCHING"
  | "RUNNING"
  | "WAITING"
  | "WAITING_FOR_DEVICE"
  | "VERIFYING"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "TIMEOUT";

export interface DeviceCapability {
  capability_id: string;
  version: string;
  available: boolean;
  permissions: string[];
  constraints: Record<string, unknown>;
  metadata: Record<string, unknown>;
}

export interface DeviceResources {
  cpu_cores: number;
  cpu_percent: number;
  memory_total_gb: number;
  memory_available_gb: number;
  disk_total_gb: number;
  disk_free_gb: number;
  gpu_available: boolean;
  gpu_vendor: string;
  gpu_model: string;
  vram_total_mb: number;
  vram_used_mb: number;
  cuda_available: boolean;
  applications: string[];
  collected_at: string;
}

export interface DeviceInfo {
  device_id: string;
  name: string;
  platform: string;
  os_version: string;
  architecture: string;
  nexus_version: string;
  status: DeviceStatus;
  trust_state: DeviceTrust;
  capabilities: DeviceCapability[];
  resource_summary: DeviceResources;
  address: string;
  is_local: boolean;
  last_seen: string;
  missed_heartbeats: number;
  registered_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
  last_error: string;
  executable: boolean;
  /** Detail response only. Never the credential itself — only its fingerprint. */
  credential_fingerprint?: string;
  has_credential?: boolean;
  active_tasks?: RemoteTaskInfo[];
  task_history?: Array<Record<string, unknown>>;
  heartbeats?: Array<Record<string, unknown>>;
}

export interface RemoteVerification {
  status: string;
  method: string;
  detail: string;
}

export interface RemoteArtifactInfo {
  type: string;
  reference: string;
  device_id: string;
  bytes: number;
}

export interface RemoteTaskInfo {
  task_id: string;
  source_device: string;
  target_device: string;
  tool: string;
  skill_id: string;
  kind: "tool" | "skill";
  action: string;
  parameters: Record<string, unknown>;
  workflow_id: string;
  workflow_execution_id: string;
  workflow_step_id: string;
  requested_capabilities: string[];
  required_permissions: string[];
  priority: string;
  status: RemoteTaskStatus;
  timeout: number;
  approved: boolean;
  risk: string;
  created_at: string;
  started_at: string;
  completed_at: string;
  output: Record<string, unknown>;
  verification: RemoteVerification;
  artifacts: RemoteArtifactInfo[];
  error: string;
  error_code: string | null;
  attempts: number;
  events?: Array<Record<string, unknown>>;
}

export interface PairingRequestInfo {
  request_id: string;
  device_id: string;
  name: string;
  platform: string;
  os_version: string;
  architecture: string;
  nexus_version: string;
  address: string;
  verification_code: string;
  state: string;
  created_at: string;
  expires_at: string;
  expired: boolean;
}

export interface DistributedStatus {
  enabled: boolean;
  running: boolean;
  monitoring: boolean;
  local_device_id: string;
  local_device: DeviceInfo | null;
  devices: number;
  trusted: number;
  online: number;
  pending_pairings: number;
  active_remote_tasks: number;
  heartbeat_interval: number;
  heartbeat_timeout: number;
  missed_limit: number;
  replay_cache: number;
  protocol_version: string;
}

export interface DeviceMetrics {
  device_id: string;
  dispatched: number;
  completed: number;
  failed: number;
  rejected: number;
  cancelled: number;
  timed_out: number;
  failure_rate: number;
  availability: number;
  median_latency_ms: number;
  samples: number;
}

export interface DistributedMetricsSnapshot {
  devices: DeviceMetrics[];
  totals: Record<string, number>;
  recent: Array<{
    task_id: string;
    target_device: string;
    action: string;
    dispatch_ms: number;
    network_ms: number;
    execution_ms: number;
    total_ms: number;
    success: boolean;
    verification: string;
  }>;
}

export interface DispatchOutcome {
  dispatched: boolean;
  task: RemoteTaskInfo | null;
  task_id: string;
  reason: string;
  error_code: string | null;
  needs_approval: boolean;
  conflicts: string[];
}

// ---------------------------------------------------------------------------
// Intelligence kernel (phase 15)
// ---------------------------------------------------------------------------

export type KernelState =
  | "CREATED"
  | "INTENT_ANALYSIS"
  | "CONTEXT_BUILDING"
  | "PLANNING"
  | "CAPABILITY_RESOLUTION"
  | "POLICY_CHECK"
  | "WAITING_FOR_PERMISSION"
  | "READY"
  | "EXECUTING"
  | "OBSERVING"
  | "VERIFYING"
  | "RECOVERING"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED";

export type KernelStatus =
  | "SUCCESS"
  | "PARTIAL_SUCCESS"
  | "FAILED"
  | "CANCELLED"
  | "TIMEOUT"
  | "BLOCKED";

export type KernelVerification = "PASS" | "FAIL" | "UNKNOWN" | "TIMEOUT";

export interface KernelPlanStep {
  id: string;
  capability: string;
  parameters: Record<string, unknown>;
  target: string;
  description: string;
  risk: string;
  risk_level: number;
  verification: string;
  optional: boolean;
}

export interface KernelResolution {
  capability: string;
  provider: string | null;
  target: string;
  available: boolean;
  permissions: string[];
  risk: number;
  risk_label: string;
  verification: string;
  reason: string;
  error_code: string | null;
  handle: string;
}

export interface KernelStepRecord {
  id: string;
  capability: string;
  description: string;
  provider: string;
  target: string;
  status: string;
  risk: number;
  verification: KernelVerification;
  verification_detail: string;
  error: string;
  duration_ms: number;
  attempts: number;
  artifacts: Array<{ kind: string; reference: string; description: string }>;
}

export interface KernelTimelineEntry {
  stage: string;
  state: string;
  at: string;
  message: string;
  ok: boolean;
  detail: Record<string, unknown>;
  duration_ms: number;
}

export interface KernelExecution {
  execution_id: string;
  task_id: string;
  user_id: string;
  source: string;
  kind: string;
  device: string;
  target_device: string;
  request: string;
  intent: Record<string, unknown>;
  plan: {
    goal: string;
    steps: KernelPlanStep[];
    source: string;
    expected_outcome: string;
    step_count: number;
  };
  permissions: string[];
  policy: { allowed?: boolean; reason?: string; decisions?: unknown[] };
  risk: number;
  risk_label: string;
  state: KernelState;
  verification: KernelVerification;
  resolutions: KernelResolution[];
  steps: KernelStepRecord[];
  timeline?: KernelTimelineEntry[];
  errors: string[];
  error_code: string | null;
  paused: boolean;
  limits: Record<string, number>;
  timings: Record<string, number>;
  created_at: string;
  updated_at: string;
  finished_at: string;
}

export interface KernelResult {
  execution_id: string;
  status: KernelStatus;
  goal: string;
  steps: KernelStepRecord[];
  duration_ms: number;
  verification: KernelVerification;
  artifacts: Array<{ kind: string; reference: string; description: string }>;
  errors: string[];
  error_code: string | null;
  device: string;
  kind: string;
  skill_id: string;
  workflow_id: string;
  tools: string[];
  telemetry: Record<string, number>;
  state: KernelState;
  created_at: string;
  finished_at: string;
}

export interface KernelMetrics {
  executions: number;
  latency: Record<string, { samples: number; p50_ms: number; p95_ms: number; max_ms: number }>;
  counts: Record<string, number>;
  rates: Record<string, number>;
}

export interface KernelCapabilityEntry {
  capability: string;
  provider: string;
  category: string;
  risk: number;
  remotable: boolean;
  verification: string;
}
