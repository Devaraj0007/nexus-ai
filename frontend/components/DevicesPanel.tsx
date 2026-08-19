"use client";

/**
 * Nexus Devices (phase 14, steps 31, 32, 33).
 *
 * Three views in one panel because they are one question: the fleet, one
 * machine, and the work moving between them.
 *
 * Conventions this panel holds to, all of them the same conventions
 * `SkillsPanel` established:
 *
 * **Trust is shown, not buried.** A device that cannot execute says so on its
 * row, in words, with the reason. PENDING and TRUSTED do not look similar.
 *
 * **A control the backend would refuse is not offered.** Trust is disabled with
 * a visible reason on an unpaired device rather than being a button that 409s.
 *
 * **Nothing secret is displayed** (step 32). A device's credential left the
 * process once, at pairing. What is shown here is its fingerprint, which
 * identifies the credential without revealing it — that is the whole reason the
 * fingerprint exists.
 *
 * The pairing dialog shows the six-digit code, and says plainly that it must
 * match the code on the other machine. That comparison is the only thing
 * standing between "pairing with my laptop" and "pairing with whatever
 * answered first", so it is the largest text in the dialog.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Ban,
  CheckCircle2,
  ChevronRight,
  Cpu,
  HardDrive,
  Laptop,
  Loader2,
  MemoryStick,
  Monitor,
  RadioTower,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  XCircle,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type {
  DeviceInfo,
  DeviceStatus,
  DeviceTrust,
  DistributedStatus,
  PairingRequestInfo,
  RemoteTaskInfo,
  RemoteTaskStatus,
} from "@/types";

const TRUST_TONE: Record<DeviceTrust, string> = {
  TRUSTED: "text-signal-ok",
  PENDING: "text-signal-warn",
  REVOKED: "text-slate-500",
  BLOCKED: "text-signal-risk",
};

const STATUS_TONE: Record<DeviceStatus, string> = {
  ONLINE: "bg-signal-ok shadow-[0_0_8px_#3ddc97]",
  CONNECTING: "bg-signal-warn animate-pulse",
  UNAVAILABLE: "bg-signal-warn",
  OFFLINE: "bg-slate-600",
  BLOCKED: "bg-signal-risk",
};

const TASK_TONE: Record<RemoteTaskStatus, string> = {
  QUEUED: "text-slate-400",
  DISPATCHING: "text-cortex",
  RUNNING: "text-cortex",
  WAITING: "text-signal-warn",
  WAITING_FOR_DEVICE: "text-signal-warn",
  VERIFYING: "text-cortex",
  COMPLETED: "text-signal-ok",
  FAILED: "text-signal-risk",
  CANCELLED: "text-slate-500",
  TIMEOUT: "text-signal-risk",
};

/** Why a device cannot be handed work, in words rather than an enum. */
function trustExplanation(device: DeviceInfo): string {
  switch (device.trust_state) {
    case "TRUSTED":
      return device.status === "ONLINE"
        ? "Trusted and answering. It can run approved work."
        : `Trusted, but ${device.status.toLowerCase()} — nothing will be dispatched to it.`;
    case "PENDING":
      return "Paired but not yet trusted. It executes nothing until you trust it.";
    case "REVOKED":
      return "Access withdrawn. Its credential was destroyed; it must pair again.";
    case "BLOCKED":
      return "Refused outright. It cannot pair again until you unblock it.";
    default:
      return "";
  }
}

function relative(iso: string): string {
  if (!iso) return "never";
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return `${Math.round(seconds)}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return `${Math.round(seconds / 86400)}d ago`;
}

function Verdict({ value }: { value: string }) {
  if (value === "PASS")
    return <CheckCircle2 className="h-3 w-3 text-signal-ok" aria-label="verified" />;
  if (value === "FAIL")
    return <XCircle className="h-3 w-3 text-signal-risk" aria-label="failed verification" />;
  return (
    <span className="text-[9px] uppercase text-slate-500" title="Nothing could confirm this">
      {value.toLowerCase()}
    </span>
  );
}

/** The pairing approval dialog (step 6). */
function PairingDialog({
  pairing,
  onClose,
  onAnswer,
}: {
  pairing: PairingRequestInfo;
  onClose: () => void;
  onAnswer: (approve: boolean) => void;
}) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="pairing-title"
    >
      <motion.div
        initial={{ scale: 0.96, y: 8 }}
        animate={{ scale: 1, y: 0 }}
        className="w-[440px] max-w-[92vw] rounded-xl border border-white/10 bg-void-900 p-5 shadow-2xl"
      >
        <div className="mb-3 flex items-center gap-2">
          <RadioTower className="h-4 w-4 text-signal-warn" aria-hidden />
          <h2 id="pairing-title" className="text-sm font-semibold text-slate-200">
            A device wants to pair
          </h2>
        </div>

        <dl className="mb-4 space-y-1.5 text-[11px]">
          {[
            ["Device", pairing.name || pairing.device_id],
            ["Platform", `${pairing.platform || "unknown"} ${pairing.architecture}`.trim()],
            ["Nexus", pairing.nexus_version || "unknown"],
            ["Address", pairing.address || "not stated"],
          ].map(([label, value]) => (
            <div key={label} className="flex gap-2">
              <dt className="w-20 shrink-0 text-slate-500">{label}</dt>
              <dd className="min-w-0 flex-1 truncate text-slate-300">{value}</dd>
            </div>
          ))}
        </dl>

        <div className="mb-4 rounded-lg border border-signal-warn/30 bg-signal-warn/5 p-3 text-center">
          <p className="text-[10px] uppercase tracking-wider text-slate-500">
            Verification code
          </p>
          <p className="font-mono text-2xl tracking-[0.35em] text-signal-warn">
            {pairing.verification_code}
          </p>
          <p className="mt-1 text-[10px] text-slate-500">
            This must match the code shown on that computer. If it does not, deny.
          </p>
        </div>

        <p className="mb-4 text-[11px] leading-relaxed text-slate-400">
          Approving registers this device, gives it a credential and trusts it. It will
          then be able to run work this computer sends — always subject to its own policy
          and to your approval for anything risky.
        </p>

        <div className="flex items-center justify-end gap-2">
          <button
            onClick={onClose}
            className="focus-ring rounded px-3 py-1.5 text-[11px] text-slate-500 hover:text-slate-300"
          >
            Later
          </button>
          <button
            onClick={() => onAnswer(false)}
            className="focus-ring rounded border border-white/10 px-3 py-1.5 text-[11px] text-signal-risk hover:bg-white/5"
          >
            Deny
          </button>
          <button
            onClick={() => onAnswer(true)}
            className="focus-ring rounded bg-signal-ok/20 px-3 py-1.5 text-[11px] text-signal-ok hover:bg-signal-ok/30"
          >
            Approve &amp; trust
          </button>
        </div>
      </motion.div>
    </motion.div>
  );
}

/** One-time display of a minted credential. It is never recoverable after this. */
function CredentialDialog({
  deviceId,
  credential,
  onClose,
}: {
  deviceId: string;
  credential: string;
  onClose: () => void;
}) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
    >
      <motion.div
        initial={{ scale: 0.96 }}
        animate={{ scale: 1 }}
        className="w-[520px] max-w-[92vw] rounded-xl border border-white/10 bg-void-900 p-5 shadow-2xl"
      >
        <h2 className="mb-2 text-sm font-semibold text-slate-200">
          Credential for {deviceId}
        </h2>
        <p className="mb-3 text-[11px] leading-relaxed text-slate-400">
          Enter this on that computer to finish pairing. It is shown once and cannot be
          recovered — if it is lost, revoke the device and pair it again.
        </p>
        <pre className="mb-4 max-h-32 overflow-auto rounded border border-white/10 bg-void-950 p-2.5 font-mono text-[10px] leading-relaxed text-slate-300">
          {credential}
        </pre>
        <div className="flex justify-end">
          <button
            onClick={onClose}
            className="focus-ring rounded bg-cortex/20 px-3 py-1.5 text-[11px] text-cortex hover:bg-cortex/30"
          >
            I have copied it
          </button>
        </div>
      </motion.div>
    </motion.div>
  );
}

/** Device detail (step 32). */
function DeviceDetail({
  device,
  onAction,
  busy,
}: {
  device: DeviceInfo;
  onAction: (run: () => Promise<unknown>) => void;
  busy: boolean;
}) {
  const resources = device.resource_summary;
  const available = device.capabilities.filter((c) => c.available);
  const unavailable = device.capabilities.filter((c) => !c.available);

  return (
    <div className="space-y-3 border-t border-white/[0.05] p-3">
      <p className="text-[11px] leading-relaxed text-slate-400">{trustExplanation(device)}</p>

      {/* ---- identity ---- */}
      <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[10px] sm:grid-cols-3">
        {[
          ["Device id", device.device_id],
          ["Platform", `${device.platform} ${device.architecture}`.trim() || "unknown"],
          ["OS", device.os_version || "unknown"],
          ["Nexus", device.nexus_version || "unknown"],
          ["Last heartbeat", relative(device.last_seen)],
          [
            "Credential",
            device.has_credential
              ? `held (${device.credential_fingerprint ?? "…"})`
              : "none — pair it",
          ],
        ].map(([label, value]) => (
          <div key={label} className="min-w-0">
            <p className="text-slate-600">{label}</p>
            <p className="truncate font-mono text-slate-300" title={String(value)}>
              {value}
            </p>
          </div>
        ))}
      </div>

      {/* ---- resources (step 9) ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Resources</p>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {[
            {
              icon: Cpu,
              label: "CPU",
              value: resources.cpu_cores ? `${resources.cpu_cores} cores` : "unknown",
              sub: `${Math.round(resources.cpu_percent)}% busy`,
            },
            {
              icon: MemoryStick,
              label: "RAM",
              value: resources.memory_total_gb ? `${resources.memory_total_gb} GB` : "unknown",
              sub: `${resources.memory_available_gb} GB free`,
            },
            {
              icon: HardDrive,
              label: "Disk",
              value: resources.disk_total_gb ? `${resources.disk_total_gb} GB` : "unknown",
              sub: `${resources.disk_free_gb} GB free`,
            },
            {
              icon: Zap,
              label: resources.gpu_vendor || "GPU",
              value: resources.gpu_available ? resources.gpu_model || "present" : "none",
              sub: resources.vram_total_mb
                ? `${Math.round(resources.vram_total_mb)} MB VRAM${
                    resources.cuda_available ? " · CUDA" : ""
                  }`
                : "",
            },
          ].map(({ icon: Icon, label, value, sub }) => (
            <div
              key={label}
              className="rounded border border-white/[0.04] bg-void-850/30 px-2 py-1.5"
            >
              <p className="flex items-center gap-1 text-[9px] uppercase tracking-wider text-slate-500">
                <Icon className="h-3 w-3" aria-hidden /> {label}
              </p>
              <p className="truncate text-[11px] text-slate-300" title={value}>
                {value}
              </p>
              {sub && <p className="truncate text-[9px] text-slate-600">{sub}</p>}
            </div>
          ))}
        </div>
      </div>

      {/* ---- capabilities (step 8) ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
          Capabilities ({available.length} available)
        </p>
        <div className="flex flex-wrap gap-1">
          {available.map((capability) => (
            <span
              key={capability.capability_id}
              className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[9px] text-slate-400"
              title={capability.permissions.join(", ")}
            >
              {capability.capability_id}
            </span>
          ))}
          {unavailable.map((capability) => (
            <span
              key={capability.capability_id}
              className="rounded bg-white/[0.02] px-1.5 py-0.5 font-mono text-[9px] text-slate-700 line-through"
              title="Advertised but not currently available"
            >
              {capability.capability_id}
            </span>
          ))}
        </div>
      </div>

      {/* ---- applications (step 22) ---- */}
      {resources.applications.length > 0 && (
        <div>
          <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
            Applications ({resources.applications.length})
          </p>
          <div className="flex flex-wrap gap-1">
            {resources.applications.map((app) => (
              <span
                key={app}
                className="rounded bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-400"
              >
                {app}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* ---- active work and history ---- */}
      {(device.active_tasks?.length ?? 0) > 0 && (
        <div>
          <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
            Active tasks ({device.active_tasks!.length})
          </p>
          <ul className="space-y-1">
            {device.active_tasks!.map((task) => (
              <li
                key={task.task_id}
                className="flex items-center gap-2 rounded border border-white/[0.04] bg-void-850/30 px-2 py-1"
              >
                <span className={`text-[9px] uppercase ${TASK_TONE[task.status]}`}>
                  {task.status.replace(/_/g, " ")}
                </span>
                <span className="truncate font-mono text-[10px] text-slate-300">
                  {task.action}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {(device.task_history?.length ?? 0) > 0 && (
        <div>
          <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
            Recent remote tasks
          </p>
          <ul className="space-y-0.5">
            {device.task_history!.slice(-6).reverse().map((row, i) => (
              <li key={i} className="flex items-center gap-2 text-[10px]">
                <span
                  className={
                    TASK_TONE[(row.status as RemoteTaskStatus) ?? "QUEUED"] ?? "text-slate-500"
                  }
                >
                  {String(row.status ?? "")}
                </span>
                <span className="truncate font-mono text-slate-400">
                  {String(row.action ?? "")}
                </span>
                <span className="ml-auto shrink-0 text-slate-600">
                  {relative(String(row.completed_at ?? row.created_at ?? ""))}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {device.last_error && (
        <p className="rounded border border-signal-risk/20 bg-signal-risk/5 px-2 py-1 text-[10px] text-signal-risk">
          {device.last_error}
        </p>
      )}

      {/* ---- controls (step 31) ---- */}
      {!device.is_local && (
        <div className="flex flex-wrap items-center gap-1.5 border-t border-white/[0.05] pt-2">
          <button
            onClick={() => onAction(() => api.probeDevice(device.device_id))}
            disabled={busy}
            className="focus-ring flex items-center gap-1 rounded bg-cortex/20 px-2.5 py-1 text-[11px] text-cortex hover:bg-cortex/30 disabled:opacity-40"
          >
            <RadioTower className="h-3 w-3" /> Probe
          </button>

          {device.trust_state === "TRUSTED" ? (
            <button
              onClick={() => onAction(() => api.revokeDevice(device.device_id))}
              disabled={busy}
              className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-warn hover:bg-white/5 disabled:opacity-40"
            >
              <ShieldAlert className="h-3 w-3" /> Revoke
            </button>
          ) : (
            <button
              onClick={() => onAction(() => api.trustDevice(device.device_id))}
              disabled={busy || !device.has_credential || device.trust_state === "BLOCKED"}
              title={
                device.has_credential
                  ? undefined
                  : "This device has no credential. Pair it before trusting it."
              }
              className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-ok hover:bg-white/5 disabled:opacity-40"
            >
              <ShieldCheck className="h-3 w-3" /> Trust
            </button>
          )}

          {device.trust_state === "BLOCKED" ? (
            <button
              onClick={() => onAction(() => api.unblockDevice(device.device_id))}
              disabled={busy}
              className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-slate-400 hover:bg-white/5 disabled:opacity-40"
            >
              <Ban className="h-3 w-3" /> Unblock
            </button>
          ) : (
            <button
              onClick={() => onAction(() => api.blockDevice(device.device_id))}
              disabled={busy}
              className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-risk hover:bg-white/5 disabled:opacity-40"
            >
              <Ban className="h-3 w-3" /> Block
            </button>
          )}

          <button
            onClick={() => onAction(() => api.removeDevice(device.device_id))}
            disabled={busy}
            className="focus-ring ml-auto flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-600 hover:text-signal-risk disabled:opacity-40"
          >
            <Trash2 className="h-3 w-3" /> Forget
          </button>
        </div>
      )}
    </div>
  );
}

/** The distributed task view (step 33). */
function DistributedTasks({
  tasks,
  devices,
  onAction,
  busy,
}: {
  tasks: RemoteTaskInfo[];
  devices: DeviceInfo[];
  onAction: (run: () => Promise<unknown>) => void;
  busy: boolean;
}) {
  const nameFor = (id: string) =>
    devices.find((d) => d.device_id === id)?.name ?? id.slice(0, 12);

  if (tasks.length === 0) {
    return (
      <p className="px-3 py-6 text-center text-[11px] text-slate-600">
        No remote tasks yet. Work sent to another device appears here with its source,
        target, verification and result.
      </p>
    );
  }

  return (
    <ul className="divide-y divide-white/[0.04]">
      {tasks.map((task) => (
        <li key={task.task_id} className="px-3 py-2">
          <div className="flex items-center gap-2">
            <span
              className={`w-24 shrink-0 text-[9px] uppercase tracking-wider ${
                TASK_TONE[task.status]
              }`}
            >
              {task.status.replace(/_/g, " ")}
            </span>
            <span className="truncate font-mono text-[11px] text-slate-300">
              {task.action}
            </span>
            <span className="ml-auto flex shrink-0 items-center gap-1.5 text-[10px] text-slate-500">
              {nameFor(task.source_device)}
              <ChevronRight className="h-3 w-3 text-slate-700" aria-hidden />
              {nameFor(task.target_device)}
            </span>
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-2 pl-24 text-[10px] text-slate-600">
            <span className="uppercase">{task.kind}</span>
            <span>risk {task.risk.toLowerCase()}</span>
            {task.workflow_step_id && <span>step {task.workflow_step_id}</span>}
            {task.attempts > 1 && <span>attempt {task.attempts}</span>}
            <span className="flex items-center gap-1">
              verification <Verdict value={task.verification.status} />
            </span>

            {task.status === "WAITING_FOR_DEVICE" && (
              <button
                onClick={() => onAction(() => api.resumeRemoteTask(task.task_id))}
                disabled={busy}
                className="focus-ring rounded bg-signal-warn/15 px-1.5 py-0.5 text-[10px] text-signal-warn hover:bg-signal-warn/25 disabled:opacity-40"
              >
                Resume
              </button>
            )}
            {!["COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"].includes(task.status) && (
              <button
                onClick={() => onAction(() => api.cancelRemoteTask(task.task_id))}
                disabled={busy}
                className="focus-ring rounded px-1.5 py-0.5 text-[10px] text-slate-500 hover:text-signal-risk disabled:opacity-40"
              >
                Cancel
              </button>
            )}
          </div>

          {task.error && (
            <p className="mt-1 pl-24 text-[10px] text-signal-risk">{task.error}</p>
          )}
        </li>
      ))}
    </ul>
  );
}

export default function DevicesPanel() {
  const revision = useNexusStore((s) => s.deviceRevision);
  const bump = useNexusStore((s) => s.bumpDevices);

  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [status, setStatus] = useState<DistributedStatus | null>(null);
  const [pairings, setPairings] = useState<PairingRequestInfo[]>([]);
  const [tasks, setTasks] = useState<RemoteTaskInfo[]>([]);
  const [selected, setSelected] = useState<DeviceInfo | null>(null);
  const [expanded, setExpanded] = useState<string>("");
  const [view, setView] = useState<"devices" | "tasks">("devices");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [pairingDialog, setPairingDialog] = useState<PairingRequestInfo | null>(null);
  const [credential, setCredential] = useState<{ id: string; secret: string } | null>(null);

  const load = useCallback(async () => {
    try {
      const [fleet, waiting, remote] = await Promise.all([
        api.devices(),
        api.pairings(),
        api.remoteTasks(),
      ]);
      setDevices(fleet.devices);
      setStatus(fleet.status);
      setPairings(waiting.pairings);
      setTasks(remote.recent);
      setError("");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "could not load devices");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, revision]);

  // The detail view is fetched separately: it carries the heartbeat history and
  // the task trail, which the list does not need.
  useEffect(() => {
    if (!expanded) {
      setSelected(null);
      return;
    }
    void api
      .device(expanded)
      .then(setSelected)
      .catch(() => setSelected(null));
  }, [expanded, revision]);

  const run = useCallback(
    async (action: () => Promise<unknown>) => {
      setBusy(true);
      setError("");
      try {
        await action();
        bump();
      } catch (exc) {
        setError(exc instanceof Error ? exc.message : "that did not work");
      } finally {
        setBusy(false);
      }
    },
    [bump],
  );

  const answerPairing = useCallback(
    async (request: PairingRequestInfo, approve: boolean) => {
      setPairingDialog(null);
      setBusy(true);
      try {
        if (approve) {
          const result = await api.approvePairing(request.request_id);
          setCredential({ id: result.device_id, secret: result.credential });
        } else {
          await api.denyPairing(request.request_id);
        }
        bump();
      } catch (exc) {
        setError(exc instanceof Error ? exc.message : "the pairing could not be answered");
      } finally {
        setBusy(false);
      }
    },
    [bump],
  );

  return (
    <section
      className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-white/[0.06] bg-void-900/40 backdrop-blur-xl"
      aria-label="Nexus devices"
    >
      {/* ---- header ---- */}
      <header className="flex shrink-0 items-center gap-2 border-b border-white/[0.06] px-3 py-2">
        <Laptop className="h-4 w-4 text-cortex" aria-hidden />
        <h2 className="text-xs font-semibold tracking-wide text-slate-300">Devices</h2>

        {status && (
          <span className="text-[10px] text-slate-600">
            {status.online} online · {status.trusted} trusted · protocol{" "}
            {status.protocol_version}
          </span>
        )}

        <div className="ml-auto flex items-center gap-1">
          {(["devices", "tasks"] as const).map((key) => (
            <button
              key={key}
              onClick={() => setView(key)}
              className={`focus-ring rounded px-2 py-1 text-[10px] uppercase tracking-wider ${
                view === key ? "bg-cortex/15 text-cortex" : "text-slate-500 hover:text-slate-300"
              }`}
            >
              {key === "devices" ? "Fleet" : `Tasks${tasks.length ? ` (${tasks.length})` : ""}`}
            </button>
          ))}
          <button
            onClick={() => run(() => api.pollDevices())}
            disabled={busy}
            className="focus-ring rounded px-2 py-1 text-[10px] text-slate-500 hover:text-slate-300 disabled:opacity-40"
          >
            {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : "Poll"}
          </button>
        </div>
      </header>

      {status && !status.enabled && (
        <p className="shrink-0 border-b border-white/[0.05] bg-void-850/40 px-3 py-1.5 text-[10px] text-slate-500">
          Multi-computer execution is off. Set{" "}
          <code className="text-slate-400">NEXUS_DISTRIBUTED_ENABLED=true</code> to let Nexus
          reach other machines; this computer still appears below.
        </p>
      )}

      {error && (
        <p className="shrink-0 border-b border-signal-risk/20 bg-signal-risk/5 px-3 py-1.5 text-[10px] text-signal-risk">
          {error}
        </p>
      )}

      {/* ---- pending pairings ---- */}
      {pairings.length > 0 && (
        <div className="shrink-0 border-b border-white/[0.05] bg-signal-warn/[0.04] px-3 py-2">
          {pairings.map((pairing) => (
            <div key={pairing.request_id} className="flex items-center gap-2">
              <AlertTriangle className="h-3 w-3 shrink-0 text-signal-warn" aria-hidden />
              <span className="truncate text-[11px] text-slate-300">
                {pairing.name} wants to pair
              </span>
              <span className="shrink-0 font-mono text-[10px] text-signal-warn">
                {pairing.verification_code}
              </span>
              <button
                onClick={() => setPairingDialog(pairing)}
                className="focus-ring ml-auto shrink-0 rounded bg-signal-warn/15 px-2 py-0.5 text-[10px] text-signal-warn hover:bg-signal-warn/25"
              >
                Review
              </button>
            </div>
          ))}
        </div>
      )}

      {/* ---- body ---- */}
      <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
        {view === "tasks" ? (
          <DistributedTasks tasks={tasks} devices={devices} onAction={run} busy={busy} />
        ) : devices.length === 0 ? (
          <p className="px-3 py-6 text-center text-[11px] text-slate-600">
            No devices yet.
          </p>
        ) : (
          <ul className="divide-y divide-white/[0.04]">
            {devices.map((device) => {
              const open = expanded === device.device_id;
              return (
                <li key={device.device_id}>
                  <button
                    onClick={() => setExpanded(open ? "" : device.device_id)}
                    aria-expanded={open}
                    className="focus-ring flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-white/[0.02]"
                  >
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${STATUS_TONE[device.status]}`}
                      aria-label={device.status}
                    />
                    {device.is_local ? (
                      <Monitor className="h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden />
                    ) : (
                      <Laptop className="h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden />
                    )}

                    <span className="min-w-0 flex-1">
                      <span className="flex items-center gap-1.5">
                        <span className="truncate text-[12px] text-slate-200">
                          {device.name}
                        </span>
                        {device.is_local && (
                          <span className="shrink-0 rounded bg-white/5 px-1 text-[9px] text-slate-500">
                            this computer
                          </span>
                        )}
                      </span>
                      <span className="flex items-center gap-1.5 text-[10px] text-slate-600">
                        <span>{device.platform || "unknown"}</span>
                        <span>·</span>
                        <span>v{device.nexus_version || "?"}</span>
                        <span>·</span>
                        <span>seen {relative(device.last_seen)}</span>
                      </span>
                    </span>

                    <span
                      className={`shrink-0 text-[9px] uppercase tracking-wider ${
                        TRUST_TONE[device.trust_state]
                      }`}
                    >
                      {device.trust_state}
                    </span>

                    {device.resource_summary.gpu_available && (
                      <Zap
                        className="h-3 w-3 shrink-0 text-slate-600"
                        aria-label={device.resource_summary.gpu_model || "GPU"}
                      />
                    )}
                    {(device.active_tasks?.length ?? 0) > 0 && (
                      <Activity className="h-3 w-3 shrink-0 text-cortex" aria-label="busy" />
                    )}

                    <ChevronRight
                      className={`h-3 w-3 shrink-0 text-slate-600 transition-transform ${
                        open ? "rotate-90" : ""
                      }`}
                      aria-hidden
                    />
                  </button>

                  <AnimatePresence>
                    {open && selected?.device_id === device.device_id && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: "auto", opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        className="overflow-hidden"
                      >
                        <DeviceDetail device={selected} onAction={run} busy={busy} />
                      </motion.div>
                    )}
                  </AnimatePresence>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <AnimatePresence>
        {pairingDialog && (
          <PairingDialog
            pairing={pairingDialog}
            onClose={() => setPairingDialog(null)}
            onAnswer={(approve) => void answerPairing(pairingDialog, approve)}
          />
        )}
        {credential && (
          <CredentialDialog
            deviceId={credential.id}
            credential={credential.secret}
            onClose={() => setCredential(null)}
          />
        )}
      </AnimatePresence>
    </section>
  );
}
