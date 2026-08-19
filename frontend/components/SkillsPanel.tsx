"use client";

/**
 * Skills (phase 13, step 19).
 *
 * The list, the detail, the lifecycle controls and the permission approval
 * dialog. Everything the spec asks to be displayed: skill, version,
 * description, status, trust, permissions, tools, dependencies.
 *
 * Three conventions this panel holds to.
 *
 * **Trust is shown, not buried.** A skill whose code Nexus has not been told to
 * trust says so on its row, and the reason its Python is not loaded is stated in
 * plain words rather than shown as a failure.
 *
 * **A control the backend would refuse is not offered.** A skill missing a
 * permission shows a Grant button, not an Enable button that 409s. Enable is
 * disabled with the reason visible.
 *
 * **The permission dialog says what, where and why** — the four fields the spec
 * lists — and offers ALLOW ONCE, ALLOW and DENY as three distinct answers rather
 * than a checkbox someone will not read.
 *
 * No hidden chain-of-thought is exposed anywhere: every explanation here is
 * derived from the manifest and the execution record.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Ban,
  Blocks,
  CheckCircle2,
  ChevronRight,
  CircleDashed,
  Loader2,
  Play,
  Power,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type { SkillExecution, SkillInfo, SkillTrust } from "@/types";

const TRUST_TONE: Record<SkillTrust, string> = {
  trusted: "text-signal-ok",
  untrusted: "text-signal-warn",
  unknown: "text-slate-500",
  blocked: "text-signal-risk",
};

const STATUS_TONE: Record<string, string> = {
  enabled: "text-signal-ok",
  installed: "text-slate-400",
  disabled: "text-signal-warn",
  updated: "text-cortex",
  removed: "text-slate-600",
};

/** Plain-language reason a permission is being asked for. */
const PERMISSION_REASON: Record<string, string> = {
  "filesystem.read": "Read files you point it at",
  "filesystem.write": "Create, move or change files",
  "browser.read": "Read pages in the managed browser",
  "browser.write": "Navigate and interact with pages",
  "desktop.control": "Control windows, keyboard and mouse",
  network: "Reach the internet",
  microphone: "Record audio",
  camera: "Use the camera",
  "clipboard.read": "Read the clipboard",
  "clipboard.write": "Write to the clipboard",
};

const SCOPE_CHOICES = ["", "documents", "downloads", "desktop", "sandbox"];

function Verdict({ value }: { value: string }) {
  if (value === "pass")
    return <CheckCircle2 className="h-3 w-3 text-signal-ok" aria-label="verified" />;
  if (value === "fail")
    return <XCircle className="h-3 w-3 text-signal-risk" aria-label="failed" />;
  if (value === "skipped")
    return <CircleDashed className="h-3 w-3 text-slate-600" aria-label="skipped" />;
  return (
    <span className="text-[9px] uppercase text-slate-500" title="Nothing could confirm this">
      {value}
    </span>
  );
}

/** The permission approval dialog the spec describes (step 19). */
function PermissionDialog({
  skill,
  permission,
  onClose,
  onAnswer,
}: {
  skill: SkillInfo;
  permission: string;
  onClose: () => void;
  onAnswer: (decision: "once" | "allow" | "deny", scope: string) => void;
}) {
  const [scope, setScope] = useState("");
  const scoped = permission.startsWith("filesystem.");

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="skill-permission-title"
    >
      <motion.div
        initial={{ scale: 0.96, y: 8 }}
        animate={{ scale: 1, y: 0 }}
        exit={{ scale: 0.96, y: 8 }}
        className="w-[min(28rem,90vw)] rounded-xl border border-signal-warn/30 bg-void-900 p-4 shadow-2xl"
      >
        <div className="mb-3 flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-signal-warn" aria-hidden />
          <h2 id="skill-permission-title" className="text-sm font-semibold text-slate-200">
            Permission request
          </h2>
        </div>

        <dl className="space-y-2 text-xs">
          <div>
            <dt className="text-[10px] uppercase tracking-wider text-slate-500">Skill</dt>
            <dd className="text-slate-300">
              {skill.name} <span className="text-slate-600">v{skill.version}</span>
            </dd>
          </div>
          <div>
            <dt className="text-[10px] uppercase tracking-wider text-slate-500">Permission</dt>
            <dd className="font-mono text-slate-300">{permission}</dd>
          </div>
          <div>
            <dt className="text-[10px] uppercase tracking-wider text-slate-500">Reason</dt>
            <dd className="text-slate-400">
              {PERMISSION_REASON[permission] ?? "Declared in the skill's manifest"}
            </dd>
          </div>
          {scoped && (
            <div>
              <dt className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Scope</dt>
              <dd>
                <select
                  value={scope}
                  onChange={(e) => setScope(e.target.value)}
                  className="focus-ring w-full rounded border border-white/10 bg-void-900 px-2 py-1.5 text-xs text-slate-300"
                >
                  {SCOPE_CHOICES.map((choice) => (
                    <option key={choice} value={choice}>
                      {choice || "Anywhere Nexus already allows"}
                    </option>
                  ))}
                </select>
                <span className="mt-1 block text-[10px] text-slate-600">
                  A scope confines this skill further. Nexus&apos; own workspace limits still
                  apply underneath.
                </span>
              </dd>
            </div>
          )}
        </dl>

        <div className="mt-4 flex gap-2">
          <button
            onClick={() => onAnswer("once", scope)}
            className="focus-ring flex-1 rounded border border-white/10 py-1.5 text-[11px] text-slate-300 hover:bg-white/5"
          >
            Allow once
          </button>
          <button
            onClick={() => onAnswer("allow", scope)}
            className="focus-ring flex-1 rounded bg-signal-ok/20 py-1.5 text-[11px] text-signal-ok hover:bg-signal-ok/30"
          >
            Allow
          </button>
          <button
            onClick={() => onAnswer("deny", scope)}
            className="focus-ring flex-1 rounded bg-signal-risk/20 py-1.5 text-[11px] text-signal-risk hover:bg-signal-risk/30"
          >
            Deny
          </button>
        </div>
        <button
          onClick={onClose}
          className="focus-ring mt-2 w-full text-[10px] text-slate-600 hover:text-slate-400"
        >
          Cancel
        </button>
      </motion.div>
    </motion.div>
  );
}

function Detail({
  skillId,
  onAction,
  onRemoved,
  onAskPermission,
}: {
  skillId: string;
  onAction: (fn: () => Promise<unknown>) => void;
  onRemoved: () => void;
  onAskPermission: (skill: SkillInfo, permission: string) => void;
}) {
  const [skill, setSkill] = useState<SkillInfo | null>(null);
  const [executions, setExecutions] = useState<SkillExecution[]>([]);
  const revision = useNexusStore((s) => s.skillRevision);

  const load = useCallback(async () => {
    try {
      const detail = await api.skill(skillId);
      setSkill(detail);
      setExecutions((detail.executions ?? []).slice().reverse());
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, [skillId]);

  useEffect(() => {
    void load();
  }, [load, revision]);

  if (!skill) return <p className="p-3 text-[11px] text-slate-600">Loading…</p>;

  const outstanding = skill.ungranted_permissions ?? [];
  const invalid = skill.validation && !skill.validation.valid;
  const blocked = skill.trust === "blocked";
  const canEnable = !invalid && outstanding.length === 0 && !blocked;

  return (
    <div className="space-y-3">
      <div>
        <div className="flex items-center gap-2">
          <h3 className="min-w-0 flex-1 truncate text-sm text-slate-200">{skill.name}</h3>
          <span className="shrink-0 text-[10px] text-slate-600">v{skill.version}</span>
          <span className={`shrink-0 text-[10px] uppercase ${TRUST_TONE[skill.trust]}`}>
            {skill.trust}
          </span>
          <span
            className={`shrink-0 rounded border border-white/10 px-1.5 py-0.5 text-[10px] uppercase ${
              STATUS_TONE[skill.status] ?? "text-slate-500"
            }`}
          >
            {skill.status}
          </span>
        </div>
        <p className="mt-1 text-[11px] text-slate-500">{skill.description}</p>
        <p className="mt-0.5 text-[10px] text-slate-600">
          {skill.kind} · {skill.location}
        </p>
      </div>

      {blocked && (
        <div className="rounded-lg border border-signal-risk/30 bg-signal-risk/[0.06] px-2.5 py-2 text-[11px] text-signal-risk">
          This skill is blocked. It will not load and cannot be enabled.
        </div>
      )}

      {skill.kind === "python" && skill.trust !== "trusted" && !blocked && (
        <div className="rounded-lg border border-signal-warn/30 bg-signal-warn/[0.06] px-2.5 py-2">
          <p className="text-[11px] text-signal-warn">Its code is not loaded.</p>
          <p className="mt-0.5 text-[10px] text-slate-500">
            Nexus does not import Python from a skill you have not marked trusted. Review the
            package first — importing it gives it the same access this process has.
          </p>
          <button
            onClick={() => onAction(() => api.setSkillTrust(skill.skill_id, "trusted"))}
            className="focus-ring mt-1.5 rounded bg-signal-warn/20 px-2 py-1 text-[10px] text-signal-warn hover:bg-signal-warn/30"
          >
            I have reviewed it — trust this skill
          </button>
        </div>
      )}

      {invalid && (
        <div className="rounded-lg border border-signal-risk/30 bg-signal-risk/[0.06] px-2.5 py-2">
          <div className="flex items-center gap-1.5">
            <AlertTriangle className="h-3 w-3 text-signal-risk" aria-hidden />
            <span className="text-[11px] text-signal-risk">Cannot be enabled</span>
          </div>
          <ul className="mt-1 space-y-0.5">
            {skill.validation?.errors.map((issue, i) => (
              <li key={i} className="text-[10px] text-slate-400">
                {issue.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* ---- permissions ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
          Permissions ({skill.permissions.length})
        </p>
        {skill.permissions.length === 0 ? (
          <p className="text-[11px] text-slate-600">
            None. It only uses read-only observation tools.
          </p>
        ) : (
          <ul className="space-y-1">
            {skill.permissions.map((permission) => {
              const grant = skill.granted.find((g) => g.permission === permission);
              return (
                <li
                  key={permission}
                  className="flex items-center gap-2 rounded border border-white/[0.04] bg-void-850/30 px-2 py-1.5"
                >
                  {grant ? (
                    <ShieldCheck className="h-3 w-3 shrink-0 text-signal-ok" aria-hidden />
                  ) : (
                    <ShieldAlert className="h-3 w-3 shrink-0 text-signal-warn" aria-hidden />
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-[11px] text-slate-300">{permission}</p>
                    <p className="truncate text-[10px] text-slate-600">
                      {grant
                        ? grant.scope
                          ? `granted, scoped to ${grant.scope}`
                          : "granted"
                        : PERMISSION_REASON[permission] ?? "not granted"}
                    </p>
                  </div>
                  {grant ? (
                    <button
                      onClick={() =>
                        onAction(() => api.revokeSkillPermission(skill.skill_id, permission))
                      }
                      className="focus-ring shrink-0 rounded px-1.5 py-0.5 text-[10px] text-slate-500 hover:text-signal-risk"
                    >
                      Revoke
                    </button>
                  ) : (
                    <button
                      onClick={() => onAskPermission(skill, permission)}
                      className="focus-ring shrink-0 rounded bg-signal-warn/15 px-1.5 py-0.5 text-[10px] text-signal-warn hover:bg-signal-warn/25"
                    >
                      Grant
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* ---- tools and dependencies ---- */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
            Tools ({skill.tools.length})
          </p>
          <div className="flex flex-wrap gap-1">
            {skill.tools.map((tool) => (
              <span
                key={tool}
                className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[9px] text-slate-400"
              >
                {tool}
              </span>
            ))}
          </div>
        </div>
        <div>
          <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Dependencies</p>
          {skill.dependencies.length === 0 ? (
            <p className="text-[10px] text-slate-600">None</p>
          ) : (
            <div className="flex flex-wrap gap-1">
              {skill.dependencies.map((dependency, i) => (
                <span key={i} className="rounded bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-400">
                  {typeof dependency === "string"
                    ? dependency
                    : `${dependency.skill} ${dependency.version}`}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* ---- controls ---- */}
      <div className="flex flex-wrap items-center gap-1.5 border-t border-white/[0.05] pt-2">
        <button
          onClick={() => onAction(() => api.executeSkill(skill.skill_id, {}))}
          disabled={skill.status !== "enabled"}
          className="focus-ring flex items-center gap-1 rounded bg-cortex/20 px-2.5 py-1 text-[11px] text-cortex hover:bg-cortex/30 disabled:opacity-40"
        >
          <Play className="h-3 w-3" /> Run
        </button>
        {skill.status === "enabled" ? (
          <button
            onClick={() => onAction(() => api.disableSkill(skill.skill_id))}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-warn hover:bg-white/5"
          >
            <Power className="h-3 w-3" /> Disable
          </button>
        ) : (
          <button
            onClick={() => onAction(() => api.enableSkill(skill.skill_id))}
            disabled={!canEnable}
            title={canEnable ? undefined : outstanding.join(", ") || "cannot be enabled"}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-signal-ok hover:bg-white/5 disabled:opacity-40"
          >
            <Power className="h-3 w-3" /> Enable
          </button>
        )}
        {(skill.history?.length ?? 0) > 0 && (
          <button
            onClick={() => onAction(() => api.rollbackSkill(skill.skill_id))}
            className="focus-ring flex items-center gap-1 rounded border border-white/10 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-white/5"
          >
            <RotateCcw className="h-3 w-3" /> Rollback
          </button>
        )}
        {!blocked && (
          <button
            onClick={() => onAction(() => api.setSkillTrust(skill.skill_id, "blocked"))}
            className="focus-ring flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:text-signal-risk"
          >
            <Ban className="h-3 w-3" /> Block
          </button>
        )}
        {skill.location !== "builtin" && (
          <button
            onClick={() =>
              onAction(async () => {
                await api.removeSkill(skill.skill_id);
                onRemoved();
              })
            }
            className="focus-ring flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:text-signal-risk"
          >
            <Trash2 className="h-3 w-3" /> Remove
          </button>
        )}
      </div>

      {/* ---- executions ---- */}
      <div>
        <p className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
          Recent runs ({executions.length})
        </p>
        {executions.length === 0 ? (
          <p className="text-[11px] text-slate-600">It has not run yet.</p>
        ) : (
          <ul className="space-y-1">
            {executions.map((execution) => (
              <li
                key={execution.execution_id}
                className="rounded border border-white/[0.04] bg-void-850/30 px-2 py-1.5"
              >
                <div className="flex items-center gap-2">
                  <span
                    className={`text-[10px] uppercase ${
                      execution.status === "success" ? "text-signal-ok" : "text-signal-risk"
                    }`}
                  >
                    {execution.status}
                  </span>
                  <span className="flex-1 truncate text-[10px] text-slate-600">
                    {execution.finished_at?.slice(0, 19).replace("T", " ")} ·{" "}
                    {execution.duration_ms}ms
                  </span>
                </div>
                {execution.error_code && (
                  <p className="mt-0.5 font-mono text-[10px] text-signal-risk">
                    {execution.error_code}
                  </p>
                )}
                {execution.errors.map((error, i) => (
                  <p key={i} className="mt-0.5 text-[10px] text-slate-500">
                    {error}
                  </p>
                ))}
                <ul className="mt-1 space-y-0.5">
                  {execution.tool_calls.map((call, i) => (
                    <li key={i} className="flex items-center gap-1.5">
                      <Verdict value={call.verification} />
                      <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-slate-500">
                        {call.tool}
                      </span>
                      <span className="shrink-0 text-[10px] text-slate-700">
                        {call.duration_ms}ms
                      </span>
                    </li>
                  ))}
                </ul>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

export default function SkillsPanel() {
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [asking, setAsking] = useState<{ skill: SkillInfo; permission: string } | null>(null);
  const revision = useNexusStore((s) => s.skillRevision);
  const bumpSkills = useNexusStore((s) => s.bumpSkills);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  const refresh = useCallback(async () => {
    try {
      setSkills((await api.skills()).skills);
    } catch {
      /* the connection indicator already reports a dead backend */
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh, revision]);

  const onAction = useCallback(
    (fn: () => Promise<unknown>) => {
      setBusy(true);
      void fn()
        .then(() => {
          bumpSkills();
          return refresh();
        })
        .catch((error) =>
          pushNotification({
            tone: "error",
            title: "That did not work",
            body: error instanceof Error ? error.message : String(error),
          }),
        )
        .finally(() => setBusy(false));
    },
    [refresh, bumpSkills, pushNotification],
  );

  const answerPermission = (decision: "once" | "allow" | "deny", scope: string) => {
    const request = asking;
    setAsking(null);
    if (!request || decision === "deny") return;

    onAction(() =>
      api.grantSkillPermission(
        request.skill.skill_id,
        request.permission,
        scope,
        decision === "allow",
      ),
    );
  };

  const awaiting = skills.filter((s) => (s.ungranted_permissions ?? []).length > 0);

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-hidden lg:grid-cols-2">
        {/* ---- list ---- */}
        <section
          aria-label="Skills"
          className="scrollbar-thin flex min-h-0 flex-col overflow-y-auto rounded-xl border border-white/[0.06] bg-void-900/50 p-3"
        >
          <header className="mb-2 flex items-center gap-2">
            <Blocks className="h-4 w-4 text-cortex" aria-hidden />
            <h2 className="flex-1 text-xs font-semibold uppercase tracking-wider text-slate-300">
              Skills
            </h2>
            {busy && <Loader2 className="h-3 w-3 animate-spin text-cortex" aria-hidden />}
            <span className="text-[10px] text-slate-600">
              {skills.filter((s) => s.status === "enabled").length}/{skills.length} enabled
            </span>
          </header>

          {awaiting.length > 0 && (
            <div className="mb-2 rounded-lg border border-signal-warn/30 bg-signal-warn/[0.06] px-2.5 py-2">
              <p className="text-[11px] text-signal-warn">
                {awaiting.length} skill(s) are waiting for a permission decision.
              </p>
              <p className="mt-0.5 text-[10px] text-slate-500">
                They are installed and inert until you decide.
              </p>
            </div>
          )}

          <ul className="space-y-1">
            {skills.map((skill) => (
              <li key={skill.skill_id}>
                <button
                  onClick={() => setSelected(skill.skill_id)}
                  aria-current={selected === skill.skill_id ? "true" : undefined}
                  className={`focus-ring w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                    selected === skill.skill_id
                      ? "border-cortex/40 bg-cortex/[0.06]"
                      : "border-white/[0.05] bg-void-850/40 hover:border-white/10"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span className="min-w-0 flex-1 truncate text-xs text-slate-300">
                      {skill.name}
                    </span>
                    {(skill.ungranted_permissions ?? []).length > 0 && (
                      <ShieldAlert
                        className="h-3 w-3 shrink-0 text-signal-warn"
                        aria-label="needs permission"
                      />
                    )}
                    <span className={`shrink-0 text-[10px] uppercase ${TRUST_TONE[skill.trust]}`}>
                      {skill.trust}
                    </span>
                    <span
                      className={`shrink-0 rounded border border-white/10 px-1 text-[9px] uppercase ${
                        STATUS_TONE[skill.status] ?? "text-slate-500"
                      }`}
                    >
                      {skill.status}
                    </span>
                    <ChevronRight className="h-3 w-3 shrink-0 text-slate-600" aria-hidden />
                  </div>
                  <p className="mt-0.5 truncate text-[10px] text-slate-600">{skill.description}</p>
                </button>
              </li>
            ))}
          </ul>

          {skills.length === 0 && (
            <p className="rounded-lg border border-dashed border-white/[0.06] py-6 text-center text-[11px] text-slate-600">
              No skills are installed.
            </p>
          )}
        </section>

        {/* ---- detail ---- */}
        <section
          aria-label="Skill detail"
          className="scrollbar-thin flex min-h-0 flex-col overflow-y-auto rounded-xl border border-white/[0.06] bg-void-900/50 p-3"
        >
          <AnimatePresence mode="wait">
            <motion.div
              key={selected ?? "none"}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.12 }}
            >
              {selected ? (
                <Detail
                  skillId={selected}
                  onAction={onAction}
                  onRemoved={() => setSelected(null)}
                  onAskPermission={(skill, permission) => setAsking({ skill, permission })}
                />
              ) : (
                <p className="py-8 text-center text-[11px] text-slate-600">
                  Select a skill to see its permissions, tools and runs.
                </p>
              )}
            </motion.div>
          </AnimatePresence>
        </section>
      </div>

      <AnimatePresence>
        {asking && (
          <PermissionDialog
            skill={asking.skill}
            permission={asking.permission}
            onClose={() => setAsking(null)}
            onAnswer={answerPermission}
          />
        )}
      </AnimatePresence>
    </>
  );
}
