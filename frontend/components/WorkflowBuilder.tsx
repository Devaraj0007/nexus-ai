"use client";

/**
 * Workflow Builder (phase 12, steps 33, 34, 35).
 *
 * Not a generic dashboard: this is the trigger → conditions → actions →
 * verification → result pipeline, laid out in that order, editable step by step.
 *
 * Three things this panel is deliberate about.
 *
 * **Nothing here runs anything.** Designing, editing and saving produce a
 * definition. The only buttons that reach the machine are Dry Run — which the
 * backend guarantees executes nothing — and Save, which stores a draft. Enabling
 * and running live in the workflow list, after the user has read what they got.
 *
 * **Risk and permissions are read-only.** They are derived by the backend from
 * the tool registry, so showing them as editable fields would be showing a
 * control that does nothing. What a step will be allowed to do is a fact about
 * the tool it names, not a preference.
 *
 * **The AI builder shows its work before it is kept.** A drafted workflow is
 * rendered in full — every step, its risk, its permissions, and a plain-language
 * explanation — and the user approves it explicitly. That is the review gate the
 * spec asks for, and it is the reason `save` defaults to false.
 */

import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Eye,
  Loader2,
  Plus,
  Save,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useNexusStore } from "@/stores/useNexusStore";
import type {
  ToolInfo,
  WorkflowDef,
  WorkflowDryRun,
  WorkflowStepDef,
  WorkflowTemplate,
} from "@/types";

const RISK_TONE: Record<string, string> = {
  LOW: "text-signal-ok",
  MEDIUM: "text-signal-warn",
  HIGH: "text-signal-risk",
  CRITICAL: "text-signal-risk",
};

const SCHEDULE_KINDS = ["once", "daily", "weekdays", "weekly", "interval"];
const TRIGGER_TYPES = [
  "manual",
  "schedule",
  "file_event",
  "application_event",
  "task_completed",
  "workflow_completed",
  "user_command",
];

function Field({
  label,
  children,
  hint,
}: {
  label: string;
  children: React.ReactNode;
  hint?: string;
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-500">
        {label}
      </span>
      {children}
      {hint && <span className="mt-1 block text-[10px] text-slate-600">{hint}</span>}
    </label>
  );
}

const inputClass =
  "focus-ring w-full rounded border border-white/10 bg-void-900 px-2 py-1.5 text-xs text-slate-300 placeholder:text-slate-600";

function StepEditor({
  step,
  tools,
  allIds,
  onChange,
  onRemove,
  onMove,
}: {
  step: WorkflowStepDef;
  tools: ToolInfo[];
  allIds: string[];
  onChange: (next: WorkflowStepDef) => void;
  onRemove: () => void;
  onMove: (delta: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const tool = tools.find((t) => t.name === step.action);

  return (
    <li className="rounded-lg border border-white/[0.05] bg-void-850/40">
      <div className="flex items-center gap-2 px-3 py-2">
        <button
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          className="focus-ring flex min-w-0 flex-1 items-center gap-2 text-left"
        >
          {open ? (
            <ChevronUp className="h-3 w-3 shrink-0 text-slate-600" aria-hidden />
          ) : (
            <ChevronDown className="h-3 w-3 shrink-0 text-slate-600" aria-hidden />
          )}
          <span className="truncate text-xs text-slate-300">
            {step.description || step.action || "(new step)"}
          </span>
        </button>

        <span className={`shrink-0 text-[10px] uppercase ${RISK_TONE[step.risk] ?? "text-slate-500"}`}>
          {step.risk}
        </span>

        <div className="flex shrink-0 items-center gap-0.5">
          <button
            onClick={() => onMove(-1)}
            aria-label={`Move ${step.step_id} earlier`}
            className="focus-ring rounded p-1 text-slate-600 hover:text-slate-300"
          >
            <ChevronUp className="h-3 w-3" />
          </button>
          <button
            onClick={() => onMove(1)}
            aria-label={`Move ${step.step_id} later`}
            className="focus-ring rounded p-1 text-slate-600 hover:text-slate-300"
          >
            <ChevronDown className="h-3 w-3" />
          </button>
          <button
            onClick={onRemove}
            aria-label={`Remove ${step.step_id}`}
            className="focus-ring rounded p-1 text-slate-600 hover:text-signal-risk"
          >
            <Trash2 className="h-3 w-3" />
          </button>
        </div>
      </div>

      {open && (
        <div className="space-y-2 border-t border-white/[0.04] px-3 py-2">
          <Field label="Step id">
            <input
              className={inputClass}
              value={step.step_id}
              onChange={(e) => onChange({ ...step, step_id: e.target.value })}
            />
          </Field>

          <Field label="Description">
            <input
              className={inputClass}
              value={step.description}
              onChange={(e) => onChange({ ...step, description: e.target.value })}
              placeholder="What this step is for"
            />
          </Field>

          <Field label="Action" hint={tool?.description}>
            <select
              className={inputClass}
              value={step.action}
              onChange={(e) => onChange({ ...step, action: e.target.value })}
            >
              <option value="">Choose a tool…</option>
              {tools.map((t) => (
                <option key={t.name} value={t.name}>
                  {t.name}
                </option>
              ))}
            </select>
          </Field>

          <Field
            label="Parameters (JSON)"
            hint="Validated against the tool's own schema when you save."
          >
            <textarea
              rows={3}
              className={`${inputClass} font-mono`}
              value={JSON.stringify(step.parameters ?? {}, null, 1)}
              onChange={(e) => {
                try {
                  onChange({ ...step, parameters: JSON.parse(e.target.value || "{}") });
                } catch {
                  /* keep the last valid object; the field re-renders on blur */
                }
              }}
            />
          </Field>

          <Field label="Runs after" hint="Leave empty to allow it to run in parallel.">
            <select
              multiple
              className={`${inputClass} h-16`}
              value={step.depends_on}
              onChange={(e) =>
                onChange({
                  ...step,
                  depends_on: Array.from(e.target.selectedOptions, (o) => o.value),
                })
              }
            >
              {allIds
                .filter((id) => id !== step.step_id)
                .map((id) => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
            </select>
          </Field>

          <div className="grid grid-cols-2 gap-2">
            <Field label="Timeout (s)">
              <input
                type="number"
                min={1}
                className={inputClass}
                value={step.timeout}
                onChange={(e) => onChange({ ...step, timeout: Number(e.target.value) || 30 })}
              />
            </Field>
            <Field label="Optional">
              <select
                className={inputClass}
                value={step.optional ? "yes" : "no"}
                onChange={(e) => onChange({ ...step, optional: e.target.value === "yes" })}
              >
                <option value="no">Must succeed</option>
                <option value="yes">May fail</option>
              </select>
            </Field>
          </div>

          {/* Derived, never edited: these are facts about the tool. */}
          <div className="rounded border border-white/[0.05] bg-void-900/60 px-2 py-1.5">
            <p className="text-[10px] uppercase tracking-wider text-slate-600">
              Derived from the tool registry
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Verification: {step.verification?.method ?? "none"}
              {" · "}Permissions:{" "}
              {step.permissions?.length ? step.permissions.join(", ") : "none"}
            </p>
          </div>
        </div>
      )}
    </li>
  );
}

export default function WorkflowBuilder({
  workflowId,
  onSaved,
  onClose,
}: {
  workflowId?: string;
  onSaved?: (id: string) => void;
  onClose?: () => void;
}) {
  const [workflow, setWorkflow] = useState<WorkflowDef | null>(null);
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [templates, setTemplates] = useState<WorkflowTemplate[]>([]);
  const [preview, setPreview] = useState<WorkflowDryRun | null>(null);
  const [prompt, setPrompt] = useState("");
  const [instruction, setInstruction] = useState("");
  const [busy, setBusy] = useState(false);
  const pushNotification = useNexusStore((s) => s.pushNotification);

  useEffect(() => {
    void api.tools().then((d) => setTools(d.tools)).catch(() => undefined);
    void api
      .workflowTemplates()
      .then((d) => setTemplates(d.templates))
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!workflowId) {
      setWorkflow(null);
      return;
    }
    void api.workflow(workflowId).then(setWorkflow).catch(() => undefined);
  }, [workflowId]);

  const report = useCallback(
    (error: unknown, title: string) =>
      pushNotification({
        tone: "error",
        title,
        body: error instanceof Error ? error.message : String(error),
      }),
    [pushNotification],
  );

  const blank = (): WorkflowDef =>
    ({
      workflow_id: "",
      name: "New workflow",
      description: "",
      version: 1,
      status: "draft",
      trigger: {
        type: "manual",
        schedule_kind: null,
        at: "",
        weekday: null,
        interval_seconds: 0,
        event_name: "",
        path_prefix: "",
        extensions: [],
        application: "",
      },
      steps: [],
      risk: "LOW",
      owner: "local",
      created_at: "",
      updated_at: "",
      required_permissions: [],
      approved_permissions: [],
    }) as WorkflowDef;

  const design = async () => {
    if (!prompt.trim()) return;
    setBusy(true);
    try {
      // `save: false` — the user reviews the draft before it is kept.
      const result = await api.designWorkflow(prompt, false);
      setWorkflow(result.workflow);
      setPreview(null);
      pushNotification({
        tone: result.ready ? "success" : "warn",
        title: result.ready ? "Draft ready for review" : "Draft has problems",
        body: result.ready ? result.explanation.summary : result.validation.summary,
      });
    } catch (error) {
      report(error, "Could not design that workflow");
    } finally {
      setBusy(false);
    }
  };

  const applyEdit = async () => {
    if (!workflow?.workflow_id || !instruction.trim()) return;
    setBusy(true);
    try {
      const result = await api.editWorkflow(workflow.workflow_id, instruction, false);
      setWorkflow(result.workflow);
      setInstruction("");
      pushNotification({
        tone: "success",
        title: "Edit drafted",
        body: `${result.explanation.summary} Save to keep it as version ${result.workflow.version}.`,
      });
    } catch (error) {
      report(error, "Could not apply that edit");
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    if (!workflow) return;
    setBusy(true);
    try {
      const saved = workflow.workflow_id
        ? await api.updateWorkflow(workflow.workflow_id, workflow)
        : await api.createWorkflow(workflow);
      setWorkflow(saved.workflow);
      pushNotification({
        tone: "success",
        title: "Saved as a draft",
        body: "Enable it from the workflow list when you are ready.",
      });
      onSaved?.(saved.workflow.workflow_id);
    } catch (error) {
      report(error, "Could not save");
    } finally {
      setBusy(false);
    }
  };

  const dryRun = async () => {
    if (!workflow?.workflow_id) {
      pushNotification({
        tone: "warn",
        title: "Save first",
        body: "A dry run reads the saved definition.",
      });
      return;
    }
    setBusy(true);
    try {
      setPreview(await api.dryRunWorkflow(workflow.workflow_id));
    } catch (error) {
      report(error, "Dry run failed");
    } finally {
      setBusy(false);
    }
  };

  const fromTemplate = async (key: string) => {
    setBusy(true);
    try {
      const created = await api.createFromTemplate(key);
      setWorkflow(created.workflow);
      onSaved?.(created.workflow.workflow_id);
    } catch (error) {
      report(error, "Could not create from template");
    } finally {
      setBusy(false);
    }
  };

  const patchStep = (index: number, next: WorkflowStepDef) => {
    if (!workflow) return;
    const steps = [...workflow.steps];
    steps[index] = next;
    setWorkflow({ ...workflow, steps });
  };

  const moveStep = (index: number, delta: number) => {
    if (!workflow) return;
    const target = index + delta;
    if (target < 0 || target >= workflow.steps.length) return;
    const steps = [...workflow.steps];
    [steps[index], steps[target]] = [steps[target], steps[index]];
    setWorkflow({ ...workflow, steps });
  };

  const addStep = () => {
    if (!workflow) return;
    setWorkflow({
      ...workflow,
      steps: [
        ...workflow.steps,
        {
          step_id: `step_${workflow.steps.length + 1}`,
          kind: "action",
          action: "",
          parameters: {},
          description: "",
          depends_on: [],
          timeout: 30,
          risk: "LOW",
          permissions: [],
          optional: false,
          verification: { method: "none", expected_state: "", timeout: 10 },
          approval_prompt: "",
        },
      ],
    });
  };

  const addApproval = () => {
    if (!workflow) return;
    setWorkflow({
      ...workflow,
      steps: [
        ...workflow.steps,
        {
          step_id: `approve_${workflow.steps.length + 1}`,
          kind: "approval",
          action: "",
          parameters: {},
          description: "Wait for the user",
          depends_on: [],
          timeout: 30,
          risk: "LOW",
          permissions: [],
          optional: false,
          verification: { method: "none", expected_state: "", timeout: 10 },
          approval_prompt: "Continue?",
        },
      ],
    });
  };

  const trigger = workflow?.trigger;
  const stepIds = workflow?.steps.map((s) => s.step_id) ?? [];

  return (
    <section
      aria-label="Workflow builder"
      className="scrollbar-thin flex min-h-0 flex-1 flex-col overflow-y-auto rounded-xl border border-white/[0.06] bg-void-900/50 p-3"
    >
      <header className="mb-3 flex items-center gap-2">
        <Wand2 className="h-4 w-4 text-cortex" aria-hidden />
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Workflow builder
        </h2>
        {busy && <Loader2 className="h-3 w-3 animate-spin text-cortex" aria-hidden />}
        <div className="flex-1" />
        {onClose && (
          <button onClick={onClose} className="focus-ring text-[11px] text-slate-500 hover:text-slate-300">
            Close
          </button>
        )}
      </header>

      {/* ---- AI builder (step 34) ---- */}
      <div className="mb-3 rounded-lg border border-cortex/20 bg-cortex/[0.04] p-2.5">
        <div className="mb-1.5 flex items-center gap-1.5">
          <Sparkles className="h-3 w-3 text-cortex" aria-hidden />
          <span className="text-[11px] font-medium text-slate-300">Describe it instead</span>
        </div>
        <textarea
          rows={2}
          className={inputClass}
          placeholder="Every weekday morning open Chrome, VS Code and Slack"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
        />
        <div className="mt-1.5 flex items-center gap-2">
          <button
            onClick={design}
            disabled={busy || !prompt.trim()}
            className="focus-ring rounded bg-cortex/20 px-2.5 py-1 text-[11px] text-cortex hover:bg-cortex/30 disabled:opacity-40"
          >
            Draft it
          </button>
          <span className="text-[10px] text-slate-600">
            Creates a definition for you to review. Nothing runs.
          </span>
        </div>
      </div>

      {!workflow && (
        <div className="space-y-2">
          <button
            onClick={() => setWorkflow(blank())}
            className="focus-ring w-full rounded-lg border border-white/10 py-2 text-xs text-slate-400 hover:text-slate-200"
          >
            Start from an empty workflow
          </button>

          <p className="pt-1 text-[10px] uppercase tracking-wider text-slate-600">
            Or start from a template
          </p>
          <ul className="space-y-1">
            {templates.map((t) => (
              <li key={t.key}>
                <button
                  onClick={() => fromTemplate(t.key)}
                  className="focus-ring w-full rounded-lg border border-white/[0.05] bg-void-850/40 px-3 py-2 text-left hover:border-cortex/30"
                >
                  <div className="flex items-center gap-2">
                    <span className="flex-1 truncate text-xs text-slate-300">{t.name}</span>
                    <span className={`text-[10px] uppercase ${RISK_TONE[t.risk] ?? "text-slate-500"}`}>
                      {t.risk}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[10px] text-slate-500">{t.description}</p>
                  <p className="mt-0.5 text-[10px] text-slate-600">
                    {t.steps} steps
                    {t.required_permissions.length
                      ? ` · needs ${t.required_permissions.join(", ")}`
                      : " · no permissions"}
                  </p>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {workflow && (
        <div className="space-y-3">
          {/* ---- identity ---- */}
          <div className="grid grid-cols-1 gap-2">
            <Field label="Name">
              <input
                className={inputClass}
                value={workflow.name}
                onChange={(e) => setWorkflow({ ...workflow, name: e.target.value })}
              />
            </Field>
            <Field label="Description">
              <input
                className={inputClass}
                value={workflow.description}
                onChange={(e) => setWorkflow({ ...workflow, description: e.target.value })}
              />
            </Field>
          </div>

          {/* ---- trigger (steps 5, 6) ---- */}
          <div className="rounded-lg border border-white/[0.05] p-2.5">
            <p className="mb-2 text-[10px] uppercase tracking-wider text-slate-500">Trigger</p>
            <div className="grid grid-cols-2 gap-2">
              <Field label="Type">
                <select
                  className={inputClass}
                  value={trigger?.type}
                  onChange={(e) =>
                    setWorkflow({
                      ...workflow,
                      trigger: { ...workflow.trigger, type: e.target.value as never },
                    })
                  }
                >
                  {TRIGGER_TYPES.map((t) => (
                    <option key={t} value={t}>
                      {t.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </Field>

              {trigger?.type === "schedule" && (
                <>
                  <Field label="Repeats">
                    <select
                      className={inputClass}
                      value={trigger.schedule_kind ?? "daily"}
                      onChange={(e) =>
                        setWorkflow({
                          ...workflow,
                          trigger: { ...workflow.trigger, schedule_kind: e.target.value },
                        })
                      }
                    >
                      {SCHEDULE_KINDS.map((k) => (
                        <option key={k} value={k}>
                          {k}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="At" hint="24-hour, local time">
                    <input
                      type="time"
                      className={inputClass}
                      value={trigger.at}
                      onChange={(e) =>
                        setWorkflow({
                          ...workflow,
                          trigger: { ...workflow.trigger, at: e.target.value },
                        })
                      }
                    />
                  </Field>
                </>
              )}

              {trigger?.type === "file_event" && (
                <>
                  <Field label="Watch" hint="downloads, documents, desktop">
                    <input
                      className={inputClass}
                      value={trigger.path_prefix}
                      onChange={(e) =>
                        setWorkflow({
                          ...workflow,
                          trigger: { ...workflow.trigger, path_prefix: e.target.value },
                        })
                      }
                    />
                  </Field>
                  <Field label="Extensions" hint="comma separated, e.g. csv,xlsx">
                    <input
                      className={inputClass}
                      value={trigger.extensions.join(",")}
                      onChange={(e) =>
                        setWorkflow({
                          ...workflow,
                          trigger: {
                            ...workflow.trigger,
                            extensions: e.target.value
                              .split(",")
                              .map((x) => x.trim().replace(/^\./, ""))
                              .filter(Boolean),
                          },
                        })
                      }
                    />
                  </Field>
                </>
              )}

              {trigger?.type === "application_event" && (
                <Field label="Application">
                  <input
                    className={inputClass}
                    value={trigger.application}
                    onChange={(e) =>
                      setWorkflow({
                        ...workflow,
                        trigger: { ...workflow.trigger, application: e.target.value },
                      })
                    }
                  />
                </Field>
              )}
            </div>
          </div>

          {/* ---- steps ---- */}
          <div>
            <div className="mb-1.5 flex items-center gap-2">
              <p className="flex-1 text-[10px] uppercase tracking-wider text-slate-500">
                Steps ({workflow.steps.length})
              </p>
              <button
                onClick={addStep}
                className="focus-ring flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-cortex"
              >
                <Plus className="h-3 w-3" /> Action
              </button>
              <button
                onClick={addApproval}
                className="focus-ring flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-cortex"
              >
                <Plus className="h-3 w-3" /> Approval
              </button>
            </div>

            <ul className="space-y-1">
              {workflow.steps.map((step, index) => (
                <StepEditor
                  key={`${step.step_id}-${index}`}
                  step={step}
                  tools={tools}
                  allIds={stepIds}
                  onChange={(next) => patchStep(index, next)}
                  onMove={(delta) => moveStep(index, delta)}
                  onRemove={() =>
                    setWorkflow({
                      ...workflow,
                      steps: workflow.steps.filter((_, i) => i !== index),
                    })
                  }
                />
              ))}
            </ul>
            {workflow.steps.length === 0 && (
              <p className="rounded border border-dashed border-white/[0.06] py-3 text-center text-[11px] text-slate-600">
                No steps yet.
              </p>
            )}
          </div>

          {/* ---- natural-language editing (step 35) ---- */}
          {workflow.workflow_id && (
            <div className="rounded-lg border border-white/[0.05] p-2.5">
              <p className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-500">
                Change it in words
              </p>
              <div className="flex gap-1.5">
                <input
                  className={inputClass}
                  placeholder="Add Slack to this workflow"
                  value={instruction}
                  onChange={(e) => setInstruction(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && applyEdit()}
                />
                <button
                  onClick={applyEdit}
                  disabled={busy || !instruction.trim()}
                  className="focus-ring shrink-0 rounded bg-white/5 px-2 text-[11px] text-slate-300 hover:bg-white/10 disabled:opacity-40"
                >
                  Apply
                </button>
              </div>
            </div>
          )}

          {/* ---- validation ---- */}
          {workflow.validation && !workflow.validation.valid && (
            <div className="rounded-lg border border-signal-risk/30 bg-signal-risk/[0.06] p-2.5">
              <div className="mb-1 flex items-center gap-1.5">
                <AlertTriangle className="h-3 w-3 text-signal-risk" aria-hidden />
                <span className="text-[11px] text-signal-risk">
                  This workflow cannot be enabled yet
                </span>
              </div>
              <ul className="space-y-0.5">
                {workflow.validation.errors.map((issue, i) => (
                  <li key={i} className="text-[10px] text-slate-400">
                    {issue.message}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* ---- dry run (step 12) ---- */}
          {preview && (
            <div className="rounded-lg border border-white/[0.05] bg-void-850/40 p-2.5">
              <p className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-500">
                Dry run — nothing was executed
              </p>
              <ol className="space-y-1">
                {preview.steps.map((s, i) => (
                  <li key={s.step_id} className="flex items-center gap-2 text-[11px]">
                    <span className="w-4 shrink-0 text-slate-600">{i + 1}</span>
                    <span className="min-w-0 flex-1 truncate text-slate-300">{s.description}</span>
                    <span className={`shrink-0 text-[10px] uppercase ${RISK_TONE[s.risk]}`}>
                      {s.risk}
                    </span>
                  </li>
                ))}
              </ol>
              <p className="mt-2 text-[10px] text-slate-600">
                {preview.parallel_batches.length} execution batch(es); overall risk {preview.risk}.
              </p>
            </div>
          )}

          {/* ---- actions ---- */}
          <div className="flex items-center gap-2 border-t border-white/[0.05] pt-2">
            <button
              onClick={save}
              disabled={busy}
              className="focus-ring flex items-center gap-1.5 rounded bg-cortex/20 px-3 py-1.5 text-[11px] text-cortex hover:bg-cortex/30 disabled:opacity-40"
            >
              <Save className="h-3 w-3" /> Save draft
            </button>
            <button
              onClick={dryRun}
              disabled={busy}
              className="focus-ring flex items-center gap-1.5 rounded border border-white/10 px-3 py-1.5 text-[11px] text-slate-300 hover:bg-white/5 disabled:opacity-40"
            >
              <Eye className="h-3 w-3" /> Dry run
            </button>
            <span className="text-[10px] text-slate-600">
              Enabling happens in the list, after you have read it.
            </span>
          </div>
        </div>
      )}
    </section>
  );
}
