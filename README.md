# Nexus

**An AI desktop operating environment for Windows.** Speak or type a request;
Nexus reasons about it, plans a sequence of tool calls, checks every one of them
against a zero-trust policy engine, executes them on your real desktop, observes
what actually happened, verifies the result, recovers from failures, and reports
back in text and speech.

It is not a chatbot with a desktop theme. Every action goes through a registered
tool with a typed schema and a risk level. There is no `run_shell` tool, and the
model can never produce one.

---

## What it actually does

```
  you ──► text / voice
            │
            ▼
      sanitise input ──────────────► injection patterns flagged
            │
            ▼
      intent + planning ───────────► fast path (no AI) or NVIDIA planner
            │
            ▼
      policy engine ───────────────► risk classified, path checked, plan validated
            │                        BLOCK, or ASK YOU, or allow
            ▼
      tool registry ───────────────► only registered tools, typed parameters
            │
            ▼
   ┌────────┴────────┬──────────────┐
   ▼                 ▼              ▼
 desktop          browser        system
 (UI Automation)  (Playwright)   (read-only)
   │                 │              │
   └────────┬────────┴──────────────┘
            ▼
      observe ─────────────────────► UIA tree + window state + screenshot
            ▼
      verify ──────────────────────► did the folder appear? is the app running?
            ▼
   pass ──► next step        fail ──► recover: retry / alternate / replan / ask
            ▼
      report ──────────────────────► written answer + spoken reply
```

---

## Quick start

```bat
start_nexus.bat
```

First run creates the virtual environment, installs everything, downloads the
browser engine, builds the interface and opens <http://localhost:3000>. After
that it just starts.

To stop: `stop_nexus.bat`.

**Requirements:** Windows 10/11, Python 3.11+, Node.js 18+.

### The API key

Nexus reads `NVIDIA_API_KEY` from `.env`. Get one from
[build.nvidia.com](https://build.nvidia.com), then:

```ini
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_MODEL=meta/llama-3.1-8b-instruct
```

**Without a key Nexus still runs.** The deterministic fast path handles common
commands with no model call at all — opening apps, creating folders, searching
the web, reading system state, describing the screen. What you lose is
open-ended planning, AI verification reasoning, and natural-language summaries.
Check the connection any time from **Settings → NVIDIA AI → Test connection**.

The key is read server-side only and never reaches the browser. `/api/settings`
is explicitly tested to prove it.

---

## Test mode vs production mode

Nexus starts in **test mode**. This is deliberate.

|                        | test (default)                         | production                    |
| ---------------------- | -------------------------------------- | ----------------------------- |
| Destructive tools      | blocked                                | allowed, with confirmation    |
| Network / browser      | blocked                                | allowed                       |
| `desktop`, `documents` | redirected into `data/sandbox/`        | your real folders             |
| Everything else        | works normally                         | works normally                |

Switch in `.env` when you are ready:

```ini
NEXUS_AUTOMATION_MODE=production
```

Two things never change with the mode: protected locations (`C:\Windows`,
`Program Files`, `.ssh`, `.env`, `id_rsa`, …) are always refused, and Nexus
never elevates privileges, bypasses UAC, or disables security software.

---

## Permission levels

| Level | Meaning   | Examples                                    | Behaviour                          |
| ----- | --------- | ------------------------------------------- | ---------------------------------- |
| **0** | Safe      | screenshot, read CPU, open Notepad          | runs automatically                 |
| **1** | Moderate  | create a file or folder, click, type, search | runs automatically\*               |
| **2** | Sensitive | delete, force-close an app                  | asks you first                     |
| **3** | High risk | anything touching a protected location      | blocked, or explicit confirmation  |

\* `NEXUS_SECURITY_LEVEL=paranoid` moves the confirmation line down to level 1;
`permissive` moves it up to level 3. Default is `balanced`.

A tool declares a *floor*. The classifier inspects the real parameters and can
only push the level **up** — never down.

---

## Try it

```
open notepad
create a folder called Reports on my desktop
what is on my screen
search google for python interview questions
show me cpu and memory
close chrome
```

Press `/` to focus the command bar, `Escape` to stop a running task, or click
the microphone and speak (Chrome/Edge — recognition runs in the browser).

---

## Voice

| Direction | Default          | Notes                                                     |
| --------- | ---------------- | --------------------------------------------------------- |
| Listening | Web Speech API   | runs in the browser, nothing to install                    |
| Listening | `faster-whisper` | fully local; used automatically if you `pip install` it    |
| Speaking  | Windows SAPI     | offline, via COM; falls back to pyttsx3, then to silence   |

Both sit behind provider interfaces (`voice/speech_to_text.py`,
`voice/text_to_speech.py`) — adding a cloud provider is one class.

Say `"Nexus, open calculator"` or just `"open calculator"`. The wake word is
configurable and optional.

---

## Seeing the screen

Nexus reads the screen structurally before it reads it as pixels. `analyse_screen`
returns the application, the window and its addressable elements straight from UI
Automation — a button is a button because the application says so, not because a
model guessed from a rectangle. `find_text`, `find_button` and `find_input` locate
a target by its visible label and report a confidence; below 0.45 they refuse
rather than click something plausible.

OCR is the fallback for applications that expose no accessibility tree at all.
It needs Tesseract, is marked `source: "ocr"` with reduced confidence, and its
output is always untrusted data. Without Tesseract you lose pixel reading, not
screen understanding.

---

## Memory

Five separate stores, because they are not equally trustworthy:

| Store            | Holds                                          | Lifetime          |
| ---------------- | ---------------------------------------------- | ----------------- |
| short-term       | the running task's goal, steps and observations | one task          |
| conversation     | recent turns and what they produced             | rolling window    |
| task history     | signed summaries of finished tasks              | on disk           |
| preferences      | your settings                                   | on disk           |
| knowledge        | documents you indexed, chunked and embedded     | on disk           |

Everything carries a **trust level** — `system`, `trusted`, `user_approved`,
`untrusted`, `external` — and two rules are enforced in code, not by convention:
a model can never write above `untrusted`, so its own output cannot return next
turn wearing the runtime's authority; and anything below `user_approved` is
fenced as data before the planner sees it.

### Retrieval

Add a document from **Settings**, or:

```bat
curl -X POST http://127.0.0.1:8000/api/memory/knowledge ^
     -H "Content-Type: application/json" ^
     -d "{\"text\": \"...\", \"title\": \"My notes\"}"
```

Retrieval is *gated*, not merely ranked. "Open notepad" gets no context at all —
no embedding call, no padding. A question gets the conversation, any past plan
that solved a similar request, and the documents that clear the relevance floor.
Nothing clears it, nothing is added. See exactly what the planner would receive:

```
GET /api/memory/context?request=how does verification work
```

With an API key, embeddings come from NVIDIA and match on meaning. Without one,
a local lexical embedder matches on shared vocabulary — blunter, but the feature
works offline, like the planner's fast path.

A stored chunk that turns out to contain instruction-shaped text is dropped at
read time and reported, not merely fenced. Retrieved memory is the classic
poisoning route into a planner.

---

## Security model

Nexus assumes the model can be wrong or manipulated, and is built so that being
wrong is not dangerous.

- **No arbitrary execution.** No shell tool, no `eval`, no model-authored
  command lines. Application launching resolves a *name* to an executable via
  the registry, Start Menu and PATH — the model's string never reaches a shell.
- **Structural injection defence.** Everything read from a page, file or the
  screen is fenced as `UNTRUSTED_EXTERNAL_DATA` with explicit instructions that
  it is data. Hostile content is additionally flagged and reported.
- **Path confinement.** Every path-shaped parameter is checked by the policy
  engine, then re-checked inside the executor immediately before touching disk.
- **Hijack protection.** Focus-sensitive actions snapshot the foreground window
  first. If the desktop changes underneath the agent, it halts and tells you
  rather than typing into whatever appeared.
- **Bounded loops.** Max steps per plan, max recovery attempts per step, and a
  hard cap on total graph iterations.
- **Recovery can't route around security.** A policy refusal always resolves to
  *ask the user* or *abort*, never to a workaround.
- **Signed memory.** Task history and preferences carry HMAC integrity stamps;
  a tampered record is ignored rather than trusted as the agent's own past.
- **Redacted audit log.** Every decision is recorded to `data/audit/`; anything
  resembling a credential is redacted before it is written.

---

## Diagnostics, benchmarks and packaging

```bat
:: check the machine — every check does real work, nothing is assumed
.venv\Scripts\python.exe scripts\doctor.py
.venv\Scripts\python.exe scripts\doctor.py --json

:: measure real task latency and success rate
.venv\Scripts\python.exe scripts\benchmark.py --safe     # observation only
.venv\Scripts\python.exe scripts\benchmark.py --json report.json

:: 17 attack and failure-injection cases, each with a required outcome
.venv\Scripts\python.exe scripts\security_benchmark.py

:: the full gate: imports, tests, diagnostics, security, frontend build
.venv\Scripts\python.exe scripts\build.py --release

:: build a portable Windows distribution with an installer
.venv\Scripts\python.exe scripts\package.py
```

`package.py` produces `dist/Nexus-<version>/`, containing the code, an
`install.bat` that creates the environment and shortcuts, and an
`uninstall.bat` that removes them and leaves your data alone. It refuses to
build if a `.env` or an integrity key would end up inside.

### If Nexus is interrupted

A task that was running when the process died leaves a checkpoint. On the next
start those tasks are reported as interrupted — never replayed. Resuming is
your decision (`GET /api/tasks/interrupted`), and a resumed task re-plans from
scratch rather than continuing into a desktop that has moved on.

---

## Testing

```bat
:: unit and integration tests
.venv\Scripts\python.exe -m pytest -q                    # from backend/

:: the seven acceptance scenarios, against your real desktop
.venv\Scripts\python.exe scripts\acceptance.py           # from the project root
.venv\Scripts\python.exe scripts\acceptance.py --safe    # skip Desktop + network
```

The acceptance suite covers: opening Notepad and verifying it, creating a
Desktop folder and verifying it, a full browser search with result extraction, a
voice command end to end, a blocked system-file deletion, hostile page content
being treated as inert data, and automation halting on an unexpected window
change.

Workflow performance is measured separately, and writes to a temporary data
directory rather than your real history:

```bat
.venv\Scripts\python.exe scripts\benchmark_workflows.py
.venv\Scripts\python.exe scripts\benchmark_workflows.py --real   :: touches the desktop
```

Engine figures from that script use a null executor and are **engine overhead**,
not step latency — opening Chrome is dominated by Chrome. `--real` gives the
honest end-to-end number.

Kernel performance is measured the same way, and with the same caveat:

```bat
.venv\Scripts\python.exe scriptsenchmark_kernel.py
.venv\Scripts\python.exe scriptsenchmark_kernel.py --repeat 30 --json report.json
```

It reports resolution, the policy gate, plan pre-flight, one state transition,
one signed checkpoint, and a whole execution with the Windows call stubbed out.
That last figure is kernel overhead, not what a real action costs.

---

## Workflows

A task runs once. A **workflow** is a saved, versioned, verified sequence that
can run again — on a schedule, when a file appears, or when you press Run.

```
  you ──► "every weekday morning open Chrome, VS Code and Slack"
            │
            ▼
      workflow planner ────────────► deterministic parse, or the NVIDIA planner
            │                        produces a DEFINITION. Nothing executes.
            ▼
      validator ───────────────────► real tools? bounded loops? verified steps?
            │
            ▼
      you review it ───────────────► steps, risk, permissions, plain-English summary
            │
            ▼
      you grant permissions ───────► per workflow, per permission
            │
            ▼
      enable ──────────────────────► scheduled, or listening for its trigger
            │
            ▼
      run ─────────────────────────► same executor, policy engine and verifier
            │                        as any other task. No extra authority.
            ▼
      checkpoint after every step ─► resumable; never replayed blindly
            │
            ▼
      history + artifacts + telemetry
```

### What makes it safe

**No field in a workflow can carry code.** A step names a registered tool and
supplies typed parameters; a condition picks from a closed set of checks. There
is nowhere for an AI — or a hand-edited JSON file — to put something that gets
evaluated.

**A workflow cannot under-declare itself.** Risk, permissions and verification
method are derived from the tool registry every time a definition is saved, so a
step naming `delete_file` is HIGH risk and needs `filesystem.write` whatever the
definition claimed.

**A refusal is never retried.** Unattended retrying against the policy engine is
a machine grinding on a locked door all night, so a policy block or a denied
permission ends the step regardless of the retry budget.

**A missed schedule is skipped, not fired late.** Opening your laptop at noon
does not start the six workflows that came due overnight; they are reported so
you can run them yourself.

**Definitions are signed.** A workflow runs unattended, so a tampered definition
is refused rather than executed.

### Using them

Open the **Flows** panel. Start from one of seven working templates, build one
step by step, or describe it in a sentence and review what you get. Then:

```bat
:: dry run — reports every step and its risk, executes nothing
POST /api/workflows/{id}/dry-run
```

Editing in words works too: *"Add Slack to this workflow"*, *"Run it at 8 AM
instead"*, *"Remove Chrome"*. Each edit produces a new version, so a run already
in flight keeps the definition it started with.

---

## Several computers

Nexus can run approved work on other computers you own. Off by default —
`NEXUS_DISTRIBUTED_ENABLED=true` turns it on. This machine appears in the
**Devices** panel either way.

```
  this computer ──► device registry ──► capability check
                                             │
                                    trust ──►│◄── permission
                                             ▼
                                   signed, encrypted message
                                             ▼
                                     the other computer
                                             │
                          re-checks trust, capability, permission,
                          and its own policy — and its answer wins
                                             ▼
                                    execute ──► observe ──► verify
                                             ▼
                                    structured result home
```

The property everything else hangs off:

> **The target device is the authority on what happens to the target device.**

A controller can ask. It cannot grant itself trust, capability or permission on
hardware it does not own. Every check made before dispatch is made again by the
receiving machine against *its* registries, *its* granted permissions and *its*
workspace roots, and the receiving machine's answer is the one that happens.

### Joining a computer

1. On the joining machine, Nexus asks to pair.
2. Both screens show the same six-digit code. If they differ, deny — that is the
   only thing separating "my laptop" from "whatever answered first".
3. Approving registers the device, mints its credential and trusts it. The
   credential is shown **once** and is never recoverable; afterwards the UI shows
   a fingerprint, which identifies it without revealing it.
4. Unapproved requests expire after five minutes.

Nothing on the network is trusted for being on the network. A device that
announces itself creates a request, and a request is inert until a person
approves it. Revoking destroys the credential, so access ends at the next
message rather than the next reconnection.

### What travels, and what does not

| Travels                                   | Never travels                          |
| ----------------------------------------- | -------------------------------------- |
| a tool or skill name the target already has | code of any kind                     |
| typed parameters                          | passwords, tokens, API keys — refused, not redacted |
| named locations (`documents/Reports`)     | absolute paths from this computer      |
| structured output and verification        | large artifacts — those stay put and travel as references |

Paths are the sharp one. `C:\Projects\Nexus` here and `D:\AI\Nexus` there are
different machines' business, so a remote task names a *location* and the target
resolves it through its own filesystem confinement.

Six tools are marked local-only and are never dispatched: `mouse_move`,
`mouse_drag`, `mouse_scroll`, `get_pointer_state`, `key_down` and `key_up`. Their
parameters are this screen's coordinates, or they hold a key down between calls —
and a `key_down` whose `key_up` is lost to a dropped link leaves a key held on
somebody else's keyboard.

### Workflows across machines

A workflow step can name a `target_device`, and the Phase 12 engine runs it —
same wave ordering, same checkpointing, same recovery:

```
STEP 1  research      this computer
   ↓
STEP 2  GPU work      the workstation
   ↓  verify
STEP 3  report        this computer
```

Resources are scoped per machine, so two steps driving two different desktops
run at the same time instead of queueing behind each other.

### When a device disappears

The task becomes `WAITING_FOR_DEVICE`, not `FAILED` — because we do not know
whether the work happened. Nothing is re-dispatched on its own; resume, cancel
or fail is your call. Nexus does not move the task to a different computer:
automatic rerouting is a later phase, and guessing here would mean running a
side effect twice.

---

## The intelligence kernel

Everything Nexus can be asked to do — a typed command, a spoken one, a named
tool, a skill, a workflow, a task on another computer — goes through one
pipeline:

```
INPUT → CONTEXT → INTENT → PLAN → CAPABILITY → RISK → POLICY → PERMISSION
      → EXECUTE → OBSERVE → VERIFY → RECOVER (if needed) → RESULT → TELEMETRY
```

The kernel does not replace the subsystems it coordinates. Planning is still
`ai/planner.py`, the decision is still `security/policy_engine.py`, the prompt
is still the permission broker, the action still runs through `agent/executor.py`
or the skill runner or the workflow engine or the dispatcher. There is still
exactly one path into the operating system.

What the kernel owns is the **order**, and it owns it structurally rather than
by convention. The execution state machine has one edge into `EXECUTING`, from
`READY`, and `READY` is reachable only from `POLICY_CHECK` or the permission
wait that follows one. An illegal transition raises. So "the AI cannot reach the
operating system" is not a rule somebody has to remember to check — the only
thing a model produces is a list of capability *names*, and there is no path
from a name to an action that does not pass the gate.

### Watching it happen

The **Kernel** panel shows one execution: what was asked, which state it is in,
how far through the plan, which capability is active, which device, what risk,
whether it is waiting on you, what the verification said, any recovery, and the
final result — with a timeline of the pipeline in the order it actually ran.

Verification is displayed as it was judged. An action that finished but could
not be confirmed says `UNKNOWN`; it is never rounded up to a tick. And nothing
in the kernel — not the context, not the events, not the timeline — carries the
model's own narration, so there is no chain of thought to leak into the UI.

### Controls

`RUN`, `PAUSE`, `RESUME`, `CANCEL`.

Pause holds at a step boundary. If there is no boundary left, the answer is
`PAUSE_UNSUPPORTED` rather than a button that silently does nothing — stopping a
keystroke halfway through is not a pause, and saying otherwise would be a lie
the UI then shows you.

Cancel propagates to the remote task or workflow run a step actually started,
not just to the kernel's own loop. After it, no new action begins.

### Using it

```bash
# a request, planned and executed through the kernel
curl -X POST localhost:8000/api/kernel/execute   -H "Content-Type: application/json"   -d '{"request": "Open Chrome.", "wait": true}'

# the same thing through the existing command endpoint
curl -X POST localhost:8000/api/command   -d '{"text": "Open Chrome.", "engine": "kernel", "wait": true}'

# what happened, stage by stage
curl localhost:8000/api/kernel/executions/<id>/timeline

# latency per stage, and the six rates
curl localhost:8000/api/kernel/metrics
```

`/api/command` still defaults to the Phase 7 graph runtime so existing clients
see the response shape they always did; `engine="kernel"` opts into the unified
pipeline. Voice always uses the kernel — there is no separate voice engine.

---

## Layout

```
nexus/
├── backend/
│   ├── app/          FastAPI, WebSocket, config, routers
│   ├── ai/           NVIDIA client, prompts, schemas, planner, reasoning
│   ├── agent/        LangGraph runtime, nodes, executor, recovery, events
│   ├── agents/       specialist agents over one executor
│   ├── automation/   tool registry, apps, filesystem, input, screen, browser, verifier
│   ├── intelligence/ model contracts, confidence, app profiles, telemetry
│   ├── workflows/    definitions, validator, engine, scheduler, triggers, templates
│   ├── skills/       manifest, registry, lifecycle, runner, built-in packages
│   ├── distributed/  device registry, pairing, identity, protocol, dispatch, worker
│   ├── kernel/       the intelligence kernel: state machine, planner, capability
│   │                 resolution, policy gate, execution, verification, recovery
│   ├── vision/       OCR, element detection, screen analysis
│   ├── security/     policy engine, risk classifier, permissions, sanitiser, audit
│   ├── memory/       task history, conversation, preferences, knowledge, trust
│   └── tests/
├── frontend/         Next.js 15, TypeScript, Tailwind, Zustand, Framer Motion
├── scripts/          acceptance.py, doctor.py, benchmark.py, benchmark_workflows.py,
│                     security_benchmark.py, build.py, package.py
├── data/             screenshots, audit logs, memory, workflows, sandbox  (git-ignored)
├── .env.example
├── requirements.txt
├── start_nexus.bat
└── stop_nexus.bat
```

---

## Configuration reference

| Variable                   | Default                        | Purpose                                    |
| -------------------------- | ------------------------------ | ------------------------------------------ |
| `NVIDIA_API_KEY`           | —                              | enables AI planning and reasoning          |
| `NVIDIA_MODEL`             | `meta/llama-3.1-8b-instruct`   | planning model — fastest measured (~1.3s)  |
| `NEXUS_AUTOMATION_MODE`    | `test`                         | `test` or `production`                     |
| `NEXUS_SECURITY_LEVEL`     | `balanced`                     | `paranoid`, `balanced`, `permissive`       |
| `NEXUS_APPROVED_WORKSPACE` | —                              | extra writable folders, `;` separated      |
| `NEXUS_MAX_STEPS`          | `25`                           | plan length limit                          |
| `NEXUS_MAX_RECOVERY`       | `3`                            | recovery attempts per step                 |
| `NEXUS_WAKE_WORD`          | `nexus`                        | spoken wake word                           |
| `NEXUS_TTS_PROVIDER`       | `sapi`                         | `sapi`, `pyttsx3`, `none`                  |
| `NEXUS_STT_PROVIDER`       | `auto`                         | `auto`, `browser`, `faster-whisper`        |
| `NEXUS_OCR_ENABLED`        | `true`                         | pixel reading, needs Tesseract             |
| `NVIDIA_EMBED_MODEL`       | `nvidia/nv-embedqa-e5-v5`      | retrieval embeddings                       |
| `NEXUS_RAG_ENABLED`        | `true`                         | document retrieval during planning         |
| `NEXUS_RAG_REMOTE_EMBEDDINGS` | `true`                      | off = local lexical embedder, no network   |
| `NEXUS_RAG_TOP_K`          | `4`                            | documents retrieved per request            |
| `NEXUS_RAG_MIN_SCORE`      | `0`                            | relevance floor; 0 = the provider's own    |
| `NEXUS_DISTRIBUTED_ENABLED` | `false`                       | multi-computer execution                   |
| `NEXUS_DEVICE_HEARTBEAT_INTERVAL` | `30`                    | seconds between device probes              |
| `NEXUS_DEVICE_HEARTBEAT_TIMEOUT` | `90`                     | seconds before a heartbeat is late         |
| `NEXUS_DEVICE_MISSED_HEARTBEATS` | `3`                      | late beats before OFFLINE; minimum 2       |

---

## Known limits

- **Windows only.** The observation and automation layers use Win32 and UI
  Automation directly. The architecture separates them behind interfaces, but no
  macOS or Linux implementation exists yet.
- **OCR is optional and off unless Tesseract is installed.** UI Automation
  covers most of what OCR would be used for, and is far more reliable.
- **Vision fallback needs an API key.** Without one, screen understanding is UIA
  and window metadata only.
- **One task at a time.** Concurrent desktop automation would fight over focus,
  so a second submission is refused while a task is running.
- **Remote execution is tested at the protocol level, not across a real
  network.** The automated suite stands up two device identities in one process
  connected by a loopback transport: real signing, real replay checking, a real
  second worker, real execution and verification — but not TLS, not packet loss,
  and not two divergent policy configurations. Those are the manual half.
- **No automatic rerouting.** If a device goes away mid-task, Nexus parks the
  task and asks you. It will not move the work to another machine, because it
  cannot know whether the first one already did it.
- **Pairing is symmetric.** The shared secret means both paired machines can
  mint messages for that pair, so pairing is a mutual trust decision rather than
  a one-way grant. That is why it needs a person at both ends.
- **UI Automation coverage varies by application.** Electron and custom-drawn
  apps expose less of a tree than native Win32 ones; coordinates remain a
  fallback, never the first choice.
