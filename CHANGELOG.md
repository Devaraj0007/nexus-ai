# Changelog

All notable changes to Nexus. Semantic versioning: `MAJOR.MINOR.PATCH`.

## [1.9.0] — 2026-08-18

Phase 19: routing. What runs where — which model, which machine, which
processor — decided once, explicitly, and auditable afterwards.

### Policy filters, objectives order

The load-bearing distinction of the whole phase. Candidates refused on privacy,
trust or capability grounds are **removed from the pool before any scoring
happens**, so no objective, budget or latency target can outbid them. A weight
is a number someone can tune; a filter is not. Five objectives — low latency,
low cost, privacy first, quality first, balanced — order what remains, and
`PRIVACY_FIRST` is a constraint rather than a preference: it excludes remote
destinations outright whenever a local one can do the work.

### Three routers

- **Model** (`routing.models`): local model versus hosted provider, privacy
  checked first, availability second, preference last. No routing module reads
  the API key — a test enumerates the package to prove it.
- **Device** (`routing.devices`): capability, trust, availability, privacy and
  policy gate a device *before* its resources are compared, and health beats
  horsepower. A busy workstation missing heartbeats loses to a quiet modest
  machine, which is the spec's "do not select a device merely because it has
  the most GPU power" made mechanical. It remains a courtesy check: the target
  device re-decides, as phase 14 requires.
- **Compute** (`routing.compute`): this machine's CPU and GPU from real
  measurements, with VRAM from phase 16 detection and RAM headroom reserved for
  the operator. No workload migration — an absence, explained.

### Honest inputs

`routing.health` reads what was measured: provider latency and failure rate
from phase 11 usage tracking, device state and heartbeats from phase 14, GPU
and VRAM from phase 16. **Unmeasured is reported as unknown, never as healthy** —
an untested destination scores neutrally and carries less confidence than a
measured one. An unpriced provider call is treated as *unknown cost*, worse
than free and better than known-expensive, rather than as free.

### Decisions that own their failure

Every decision carries its fallback chain, computed at decision time from the
same permitted pool. `manager.next_route` walks that list rather than
re-deciding, so a failover cannot land somewhere the original decision refused
— tested by walking the chain and asserting the excluded destination never
appears. An exhausted chain fails safely and asks for a person.

Where scoring cannot separate the top two candidates, or confidence falls below
the configured floor, the engine stops choosing and applies a fixed order,
marking the decision `deterministic` and saying so.

### Surfaces

`/api/routing/decide`, `/preview` (the same request under all five objectives),
`/health`, `/objectives`. Three settings: `NEXUS_ROUTING_OBJECTIVE`,
`NEXUS_PROVIDER_COST_PER_CALL`, `NEXUS_ROUTING_MIN_CONFIDENCE`.

### Tests

74 new tests (`test_phase19.py`, `test_phase19_security.py`): local versus
provider, GPU present and absent, VRAM shortage with the numbers, device
offline, untrusted device, provider failure and degradation, privacy-sensitive
work under every objective, high-latency provider, cost and quality
preferences, no valid route, credential absence, and the fallback walk.

## [1.8.0] — 2026-08-18

Phase 18: personal and application intelligence. Nexus becomes context-aware
without becoming invasive — and the line between the two is consent.

### Typed memory with rules

- Five memory types (task, workflow, application, project, user-approved), each
  record carrying source, timestamp, scope, retention and permission. The
  fields are enforced, not decorative: trust follows the source and cannot be
  raised, a scoped record must name its scope, and `SENSITIVE` records are
  stored and listed but never read into a prompt.
- Retention is enforced **on read** as well as by sweep. A retention policy
  that depends on a background job is a policy that quietly does not exist.
- Session records never touch the disk, which is the only way "dropped on
  restart" can be true rather than intended.
- Credential-shaped keys and values are refused outright — including the
  record's own key, which is exactly how `api_key` arrives — and sensitive
  personal attributes are never stored as *derived* facts.

### Consent has one entry point

`knowledge.personal` writes only `USER`-sourced records, and there is no
function anywhere that turns an observation into a preference. Nexus can
measure that an application is used constantly (phase 17 does) and still not
treat that as a stated preference. Tests assert the absence in both
directions: `knowledge.applications` never writes `USER_APPROVED`, and the
whole `learning` package never imports `knowledge.personal`.

### Application intelligence

A *view*, not a fifth store: profiles (phase 11), measured strategy performance
(phase 17), the application resolver and the tool registry, assembled per
application with the verification method each tool actually uses. Observations
Nexus makes itself — a version string, say — are stored `OBSERVATION`-sourced
and application-scoped.

### Retrieval that leaves things out

`knowledge.retrieval` selects rather than dumps: preferences relevant to the
request, the one project it belongs to, a brief for the application in play,
and knowledge delegated to `memory.retrieval` — which already owns RAG, trust
fencing and the refusal to pass hostile chunks to a planner. No second RAG
architecture; a test forbids one. Everything is bounded by a character budget,
and what was excluded is reported with the reason.

### Context-aware automation

"Start my usual development environment" resolves from approved context only —
an explicit definition, or preferences plus an approved project — and refuses
with instructions when nothing is approved, rather than scanning the machine
for likely-looking editors. Starting it is one `open_application` kernel
execution per entry, each gated, prompted and verified; a blocked step stops
the rest.

### User control

`/api/knowledge/*`: overview, records, edit, delete, disable, export, forget
everything, preferences, folders, projects, applications, environments, plan,
start, context. Two read-only tools (`recall_context`, `resolve_environment`).
The kernel now assembles approved context in its context stage, with knowledge
retrieval deliberately off that path.

### Tests

83 new tests (`test_phase18.py`, `test_phase18_security.py`), covering memory
rules, retention, privacy refusals, application profiles, selective retrieval,
environments, prompt injection through retrieved documents, and the consent
boundary.

## [1.9.0] — 2026-08-19

Phase 19: intelligent model, device and compute routing. What capability, which
model, where it runs, at what cost, with what latency, under what privacy
requirement — one decision, made in an order that is itself the security
property.

### The order is the guarantee

`routing.engine.route` runs in four steps, and step 1 is what makes the rest
safe:

1. **Hard constraints eliminate.** Device-only data classes, an unavailable
   capability, insufficient VRAM, an unhealthy provider, an untrusted device.
2. **Scoring orders what survived** — latency, cost, privacy, quality, weighted
   by the objective, renormalised over the axes that were actually measured.
3. **Confidence, and a deterministic fallback.** Too close to call, or too low
   to claim, and the documented local-first order decides instead.
4. **A fallback chain** of alternatives, each of which also passed step 1.

Because elimination precedes scoring, no objective can be the lever that sends
a screenshot off the machine. A test asserts the ordering by reading the source,
and every objective is exercised against every device-only data class.

### Objectives that mean what they say

`LOW_LATENCY`, `LOW_COST`, `PRIVACY_FIRST`, `QUALITY_FIRST`, `BALANCED`, each
with published weights. `PRIVACY_FIRST` is implemented as a **hard constraint**
rather than a heavier weight: an objective by that name that still routed
remotely when the remote scored better would be a setting that does not do what
it says. When nothing local can serve it, the answer is a refusal with a
reason.

### Cost is a class, not an invented number

Nexus does not know what a call costs on your account, so it does not print a
figure. `FREE` for this machine's own resources, `METERED` for a paid remote
call, `UNKNOWN` when it cannot be determined — and the objective ranks on that.

### Health, measured or absent

`routing.health` assembles provider condition from the call latencies phase 11
has been recording, device condition from the phase 14 registry, and hardware
from phase 16's GPU detection. **Unmeasured is not healthy**: a provider with
no recorded calls has `latency_ms: None` and is scored as unmeasured, not as
fast. A measured error rate above 0.5 removes a destination while an
alternative exists.

### Device routing, and the anti-pattern it refuses

Capability, trust and availability are hard filters; resources are one of four
scored axes afterwards. A 48 GB workstation that does not advertise the
capability is not a candidate, and a machine with three missed heartbeats loses
to a steady one with a quarter of the cores. Whether a device may run something
remains phase 14's decision, re-made on the target; routing only chooses among
those already allowed.

### Compute routing

`routing.compute` answers whether a workload fits here — CPU, RAM, GPU, VRAM,
current load — with the numbers in the refusal. No workload migration (shipping
live process state across a trust boundary is not a routing decision), and no
assumed capacity: when psutil is missing, load is `None` and `busy` is `None`,
never `False`.

### Credentials never reach it

The routing package reads whether a provider is configured — a boolean — and
never the key. A test scans every module in the package for `api_key`,
`Authorization` and `Bearer`, and another asserts no decision payload can carry
a secret. Two of those scans caught prose in module docstrings during
development, and the docstrings were reworded rather than the scans weakened.

### Surfaces

`/api/routing/*`: status, health, compute, compute/fits, decide, devices,
objectives. `decide` returns the whole decision — chosen destination,
confidence, fallback chain, every rejected candidate with its reason. The
kernel records the routing decision for each execution's reasoning, as context;
there is no path from it to a policy decision.

### Tests

68 new tests (`test_phase19.py`, `test_phase19_security.py`). A pre-existing
circular import between `vision.element_detector` and `automation` was found
and fixed while wiring this phase — it only bit when `routing` was imported
before `automation`.

## [1.8.0] — 2026-08-19

Phase 18: personal and application intelligence. Nexus becomes context-aware
without becoming presumptuous — everything personal here was declared, and
everything about an application says whether it was measured or assumed.

### Typed memory with rules

- `knowledge.models`: five memory types (task, workflow, application, project,
  user-approved), each record carrying source, timestamp, scope, retention and
  permission — enforced, not merely recorded. Trust follows the source and
  cannot be set: external content stays `EXTERNAL` however it phrases itself.
- Retention is a real expiry computed from the record itself, so it holds on
  the read path even if the sweep never runs. `SESSION` records do not survive
  a restart.
- Credentials are refused at the type level, by key name *and* by value shape
  (`sk-`, `nvapi-`, `ghp_`, AWS ids, PEM headers), nested included. A refused
  write stores nothing — a partially-cleaned secret is still a secret.
- Sensitive personal attributes are refused as *derived* facts. The operator
  may still record anything about themselves; Nexus may not infer it.

### The operator controls it

- `knowledge.store` offers view, edit, disable, enable, delete, bulk delete and
  export. Disabling and deleting are both there deliberately: offering only
  deletion forces someone to destroy what they wanted to pause.
- Export includes disabled and expired records, because an export that quietly
  omits rows is a summary, not an export.
- `/api/knowledge/*` exposes every one of those verbs. There is no endpoint,
  and no tool, that lets a model store a belief about the person using Nexus.

### Declared, not inferred

- `knowledge.personal`: preferred applications by role, approved folders,
  projects, automation preferences — all validated against fixed vocabularies.
- Telemetry can *suggest* a preferred application from observed counts;
  suggestions are returned for the operator to accept and are never stored on
  their own.
- An approved folder is a recorded preference, not a grant:
  `automation.filesystem` remains the authority and does not consult it, so a
  malicious write there widens nothing. A test asserts the workspace is
  unchanged.

### Application intelligence, assembled not duplicated

`knowledge.applications` combines the phase 11 profile, the phase 17
measurement and this machine's own observations into one view where each part
keeps its provenance — `seeded` for an assumption, a measured rate for
evidence, an observation for what was noticed here. Nothing is stored twice and
nothing blends the three into one confident-looking number.

### Selective retrieval

`knowledge.retrieval` answers *intent → relevant context → application context
→ project context → plan*, and the load-bearing word is relevant. Records are
selected by token overlap with the request and the active application, each
section has a character budget, the whole block has one, and what does not fit
is reported as dropped rather than truncated mid-sentence. A 200-record store
still yields at most 2400 characters.

Knowledge from documents goes through `memory.retrieval` — the existing RAG,
extended rather than replaced. It arrives fenced, and a chunk that reads like
an instruction is withheld from planning entirely.

### Context-aware automation

`knowledge.environments`: "start my usual development environment" is a
declared list of applications, opened **one kernel execution at a time**
through `open_application`. There is no environment engine and no special path
— each launch passes capability resolution, policy, permission and
verification. A single-application execution that comes back `PARTIAL_SUCCESS`
or verifies `FAIL` is reported as not opened, because the loop finishing is not
success.

### Surfaces

Three tools — `recall_context`, `application_intelligence`, `start_environment`
— plus `/api/knowledge/*` (status, everything, export, records CRUD, personal,
suggestions, projects, applications, environments, context). The kernel's
context stage now retrieves phase 18 context alongside conversation history.

### Tests

96 new tests (`test_phase18.py`, `test_phase18_security.py`).

## [1.7.0] — 2026-08-18

Phase 17: adaptive machine learning. Nexus learns from its own execution
history — and the honest result of that learning is reported, including where
there is nothing to report.

### The dataset

- `learning.dataset` turns phase 11-16 telemetry into versioned training
  examples: task, intent, application, device, environment, available
  strategies, selected strategy, actions, duration, success, failure,
  verification, recovery. The version is a content hash, so a model can name
  the data it was fitted on and two identical datasets are provably identical.
- Available strategies are *reconstructed* per application from the corpus, so
  training and serving rank over the same universe.
- Forbidden fields are checked again here, not merely trusted to telemetry: a
  row carrying one is rejected with a counted reason, never cleaned up and
  used.

### The models

- `learning.algorithms` implements logistic and softmax regression in numpy:
  real gradient descent, L2, inverse-frequency class weighting, and reported
  convergence. scikit-learn is not a dependency and 60 MB of one is not worth
  a thirty-line fit.
- `learning.models` fills the three slots phase 11 declared. With no trained
  artefact they still return `MODEL_NOT_AVAILABLE` — availability is checked
  before the feature schema, because "there is no model" answers a malformed
  request too.
- Confidence is **not** the predicted probability. It is measured held-out lift
  over the majority-class baseline, discounted for every part of the context
  the model has never seen. A model 90% sure of predictions it makes badly is
  not 90% confident.

### The leak that was caught

`duration_ms`, `recovery_attempts`, `ai_calls` and `failed_count` are in every
telemetry row and are enormously predictive of the outcome — because they are
partly the outcome. Fitted on them, the success model scored 0.9624 held-out;
fitted only on what exists *before* execution, it scores the same 0.9624
against a 0.8421 baseline. The features are now restricted to the
pre-execution set, and a test asserts no post-execution field can re-enter it.

### Evaluation, and not claiming what was not measured

- Accuracy, precision, recall, F1, Brier, and full confusion counts, every one
  carrying its support. An undefined precision is `None`, never 0.0.
- Baseline-versus-ML strategy selection by direct matching on held-out rows.
  On the current 531-row corpus the comparison is `comparable: true` with a
  difference of **0.0** — the ML policy and the best-observed-rate baseline
  choose equally well. That is the measured result and it is reported as
  `improvement_claimed: false`.
- The failure model does **not** train: the corpus holds 2 labelled failures
  with a derivable mode against the 30 required, so the report says so instead
  of fitting a classifier to two rows.

### Versioning and deployment

- `learning.store`: candidate → validated → active → superseded/rolled back.
  Validation is computed from the recorded metrics by a gate that asks three
  questions — enough held-out support, beats the majority baseline, and
  actually predicts the minority class. There is no argument that makes a bad
  model validate, and `activate` raises on anything not validated.
- Rollback restores the previously active version, and deactivates rather than
  keeping the current one when there is nothing to restore.

### Application learning

- `learning.applications` measures per-application, per-strategy success,
  verification and latency, and writes measured orderings back into the phase
  11 profiles with `seeded=False` — the flag that distinguishes evidence from
  the documented starting assumption. Two guards: a minimum sample, and a
  minimum margin before anything is reordered. On the current corpus nothing
  clears them, and each application says which guard it failed.

### Safety

ML advises; it never authorises. `learning.loop.advise` returns an ordering and
a confidence, with `grants_permissions: false` stated in the payload. The
package imports no policy engine, no permission broker and no verifier — tests
assert those absences by scanning the source. Training produces candidates;
only a person activates one. A poisoned corpus can therefore reorder a list and
nothing more, since every option in it is independently gated.

### Surfaces

`/api/learning/*`: status, dataset, train, models, validate, activate,
rollback, advise, predict/success, predict/failure, applications. The kernel
records advice on the execution context, and the timeline shows it — with no
path from there to a policy decision.

### Tests

82 new tests (`test_phase17.py`, `test_phase17_security.py`).

## [1.6.0] — 2026-08-18

Phase 16: multimodal perception. Nexus perceives through one interface, and
what it perceives is data.

### One envelope

- `perception.contracts` gives every modality — vision, OCR, speech, audio,
  documents, accessibility, computer state, fusion — the same result:
  modality, source, confidence, timestamp, content, metadata. An `OK` result
  cannot be constructed empty, an unmeasured confidence is `None`, and the only
  way to say "no engine" is `unavailable()` with a reason. An OCR engine that
  is not installed must never return `""` and let a caller read it as "the
  screen is blank".
- `untrusted` is `True` on every result and no constructor clears it.
  `fenced()` is the one path perceived text takes to a model, through
  `security.input_sanitizer`.

### Screen understanding

- `perception.screen` answers "what is on this screen, as things I could act
  on": windows, buttons, text, inputs, menus, dialogs, tabs, icons, tables and
  application regions. Four sources in a fixed order — accessibility, computer
  state, OCR where the tree is thin, pixels only where there is no tree. The
  spec's *do not rely only on screenshots* is enforced by the merge order, not
  by convention: a UIA element beats an OCR span at the same place, an OCR span
  beats a bare rectangle, and every element carries the source that produced it.
- `ElementKind` gained `TAB`, `TABLE`, `DIALOG` and `ICON`, with the UIA
  control types that map onto them. "Click the second tab" and "read the table"
  are different actions against different controls, so they get different names.

### Targeting, and refusing to target

- `perception.targets` resolves "the blue Login button" against text, measured
  colour, bounds, control type and application context. Colour is sampled from
  the candidate's own pixels in HSV; when it cannot be measured the constraint
  is recorded as *unverified* and the candidate is not credited for it.
- Four outcomes, one of which is a target. `AMBIGUOUS` is returned when two
  candidates match within a margin, and it is not resolved by picking the
  first, the topmost or the largest — those are all ways of guessing while
  looking decisive.
- `perception.fusion` adds the rule that makes targeting safe against a hostile
  page: **pixels alone never verify a target.** A structural source must name
  it, or two independent modalities must agree on the same place. Where the
  accessibility tree and OCR disagree about what is at a spot, the disagreement
  is the finding and nothing is actionable.

### Visual verification, in the kernel

- `perception.visual_state` normalises a screen state and classifies the change
  between two of them: `NO_CHANGE`, `EXPECTED_CHANGE`, `UNEXPECTED_CHANGE`,
  `SIGNIFICANT_CHANGE`, `UNKNOWN`. It reuses the phase 11 capture rather than
  rebuilding it.
- `kernel.verification.screen_changed` was a verification method with nothing
  behind it. It now has something: the kernel captures a visual state around
  every input-category step and `corroborate` folds the result in. A click that
  ran cleanly and moved nothing is `FAIL` — the classic silent failure. An
  unexplained repaint stays `UNKNOWN`, because "the screen is different" is not
  evidence that it is different in the way that was asked for. A conclusive
  provider verdict is never overridden.

### Voice that holds the thread

- `perception.voice_context` carries the previous turn's application forward as
  a labelled hint, expands "do that again" to the previous command, and
  **refuses** a dangling "close it" that has no antecedent rather than passing
  the pronoun through and hoping. Turns are recorded by the kernel, so a spoken
  follow-up can refer to a typed command.
- `kernel.execute(..., context_hint=...)` is how that reaches the planner —
  prefixed with its provenance, never blended into the user's own words.

### Documents, images, GPU

- `perception.documents` reads text files, PDF text layers, scanned PDFs via
  OCR, and images via OCR, then indexes through the *existing* RAG store at
  `EXTERNAL` trust. The operator approved indexing the file, not the truth of
  its contents.
- `perception.gpu` reports what this machine actually has, via NVML,
  `nvidia-smi` or `torch.cuda`, and says which answered. Local inference
  latency is timed from a real pass and labelled `cpu`, because OpenCV on the
  CPU is not GPU inference. Remote latency comes from calls that actually
  happened. Nothing unmeasured is given a number.

### Privacy

- `perception.privacy` is the perception-shaped face of the phase 11
  local-first policy. Screen pixels are device-only, so **the remote vision
  model is never given the screen** — that is refused with a reason, not
  silently downgraded, and screen questions are answered locally from the
  accessibility tree and OCR. Microphone audio is classed as input, like
  keystrokes.

### Surfaces

- Six tools — `understand_screen`, `locate_target`, `read_document`,
  `ask_document`, `index_document`, `perception_status` — registered through
  the one registry with the same risk floors and the same policy gate. None of
  them act.
- `/api/perception/*`: providers, gpu, gpu/vram, screen, ocr, target, document,
  document/index, context, context/resolve.

### Tests

111 new tests (`test_phase16.py`, `test_phase16_security.py`); 1481 pass in
total. Covered: screen understanding, OCR and its absence, target detection and
ambiguity, visual verification, contextual voice, screenshot Q&A, document
understanding, multimodal fusion, prompt injection through images and
documents, NVIDIA unavailable, GPU unavailable, and low VRAM.

## [1.5.0] — 2026-08-18

Phase 15: the unified intelligence kernel. One orchestration layer that every
execution goes through, whatever asked for it.

The claim the phase rests on is one sentence: **the kernel is the enforcement
boundary, not a coordinator that happens to call things in a sensible order.** A
coordinator refuses because its code path checks; a boundary refuses because
there is no path that does not. `KernelState` has exactly one edge into
`EXECUTING`, from `READY`, and `READY` is reachable only from `POLICY_CHECK` or
the permission wait that follows one. An illegal transition raises rather than
proceeding, so a code path that tries to skip the gate fails loudly.

### The kernel

- `KernelExecutionContext` carries one execution end to end: ids, devices,
  intent, context, plan, permissions, policy, risk, state, observations,
  verification, artifacts, timings and limits. Tool *parameters* are held off it
  deliberately — the context is written to disk and broadcast over the socket,
  and a parameter is where a path or a pasted credential would be. Omitted, not
  redacted: redaction is a filter that can be wrong.
- The fifteen states the spec names, with an explicit transition table. Every
  move is recorded on the execution's timeline, so the state machine and the
  audit trail are the same object.
- The canonical pipeline runs identically for a typed command, a spoken one, a
  named tool, a skill, a workflow and a remote task: context → intent → plan →
  capability → risk → policy → permission → execute → observe → verify →
  recover → result → telemetry.

### What it coordinates, and does not replace

- Planning goes to `ai.planner` (NVIDIA through the existing provider
  abstraction). Only structured decisions cross the boundary: `reasoning` is
  dropped at `kernel.planner`, so no model narration enters the context, the
  events, the timeline or the UI.
- Capability resolution reads the four registries that already exist — tools,
  skills, workflows, devices — plus application profiles for how a named
  application is best driven. An unresolvable capability returns
  `CAPABILITY_UNAVAILABLE`; "we know of no such thing" never reads as "it needs
  nothing".
- The decision is `security.policy_engine`'s, as it has been since Phase 2. The
  kernel calls it in `POLICY_CHECK` and the executor calls it again at the
  moment of the call — two answers about two instants, because the desktop moves
  in between.
- The prompt is raised once, by the layer that owns the action. The kernel
  records that one is coming so the UI can show it, and does not ask twice.
- Execution routes to `agent.executor`, `skills.runner`, `workflows.manager` or
  `distributed.dispatch`. The kernel calls no tool executor itself; there is
  still exactly one path into the operating system.

### Verification, recovery, control

- Four verification states, and `UNKNOWN` is not a synonym for `TIMEOUT`. An
  action the plan marked important is not successful while unverified — "it
  probably worked" is refused precisely where it matters.
- Failures are classified before anything is retried. A policy block, a denied
  permission and a cancellation are answers, not obstacles: they never reach the
  recovery engine. A destructive or SENSITIVE action is never retried blindly,
  and a remote action is never re-dispatched automatically — it may already have
  run over there.
- Cancellation propagates to the remote task or workflow run a step actually
  started, rather than the kernel merely ceasing to watch. After it, no new
  action begins.
- Pause holds at a step boundary and returns `PAUSE_UNSUPPORTED` when there is
  no boundary left. A pause that silently does nothing would be worse than one
  that says no.
- Runtime, step, retry, tool-call and parallelism limits, with ceilings a caller
  cannot raise.

### Surfaces

- `/api/kernel/*`: execute, executions, state, result, timeline, cancel, pause,
  resume, capabilities, metrics, interrupted. `/api/command` is *extended* with
  `engine="kernel"` rather than duplicated, so there is one command endpoint.
- Voice runs through the kernel. There is no voice execution engine: a spoken
  command and a typed one produce the same states, the same gates and the same
  cancellation, because it is the same pipeline.
- Fifteen `KERNEL_*` events on the existing bus, beside the subsystems they
  describe — a kernel action cannot reach the desktop unobserved by the UI or
  the audit log.
- A unified execution view and pipeline timeline in the frontend, showing task,
  state, plan, capability, device, risk, permission, action, verification,
  recovery and result. Verification is displayed as judged; `UNKNOWN` is never
  rounded up to a tick.
- Executions persist as integrity-stamped JSON under `data/kernel/`, reusing the
  storage pattern the other subsystems use. One left active at startup is
  reported, never resumed.

### Also

- `scripts/benchmark_kernel.py` measures resolution, the gate, plan pre-flight,
  one transition, one signed checkpoint and a whole execution with the Windows
  call stubbed. The last is kernel overhead, not what a real action costs.
- `doctor` gained a kernel check that asserts the two structural guarantees
  rather than assuming them: no path into `EXECUTING` that skips the gate, and
  every capability alias still resolving to a registered tool.
- `scripts/lint.py` had fallen four packages behind and was reporting "clean"
  over code it never read. Its list is now the whole backend, and the whole
  backend passes.

### Known limitations

- `/api/command` still defaults to the Phase 7 graph runtime, so an existing
  client's response shape does not change under it. Both paths enforce the same
  policy engine, permission broker and verifier; the kernel is the path that
  additionally enforces the *order*.
- Steps within one execution run sequentially. `max_parallel` bounds concurrent
  kernel executions, not parallel steps inside one.
- No learned capability routing, no strategy learning, no adaptive behaviour.
  Resolution is deterministic and reads only what is registered.

## [1.4.0] — 2026-08-17

Phase 14: distributed execution. Nexus can discover, authorise, communicate with
and execute approved work across several trusted computers.

The claim the whole phase rests on is one sentence: **the target device is the
authority on what happens to the target device.** Every check the controller
runs before dispatching — trust, capability, permission, policy — is run again by
the receiving machine against its own state, and the receiving machine's answer
is the one that decides. A compromised controller gains nothing on a device that
its own user did not already allow.

### Devices

- First-class device model with status (ONLINE / OFFLINE / CONNECTING /
  UNAVAILABLE / BLOCKED) and trust (PENDING / TRUSTED / REVOKED / BLOCKED), and
  one authoritative registry that does not duplicate the tool or skill registry.
- **An unknown device is never trusted.** `register` has no argument that
  produces a trusted device; promotion happens only through `trust`, which is a
  separate audited call the user makes. Re-registering cannot reset a REVOKED
  state, so a machine cannot clear its own revocation by rebooting.
- **Revocation destroys the credential.** A revoked device holds a key that no
  longer verifies, so access ends at the next message rather than the next
  reconnection.
- User-approved pairing with a six-digit code shown on both machines and a
  five-minute expiry. Discovery is not admission: a device that announces itself
  creates a request, and a request grants nothing until a person approves it.
- Heartbeats with a configurable timeout, and a missed-beat counter above one —
  a dropped packet is not an outage.
- Capability and resource discovery: a closed dotted vocabulary
  (`desktop.control`, `gpu.nvidia`, `application.chrome`, …), coarse hardware
  totals, and approved application keys. No process lists, no window titles, no
  paths, no API keys.

### Remote execution

- `RemoteTask` with the full status ladder including WAITING_FOR_DEVICE, and a
  transition table that refuses shortcuts — QUEUED cannot become COMPLETED, and
  a parked task resumes through DISPATCHING so it re-authenticates.
- Remote tool execution reuses `agent.executor`; remote skill execution reuses
  `skills.runner`. No second tool architecture, no second workflow engine, and a
  skill is never installed remotely on a device's behalf.
- Workflow steps may name a `target_device`, so a workflow spans machines using
  the Phase 12 engine's own wave ordering, checkpointing and recovery.
- Effective permission is controller AND device AND skill AND workflow. Any deny
  blocks.
- High-risk remote actions require user approval through the existing permission
  broker, keyed by action *and* device — approving one machine does not approve
  another.

### Protocol and transport

- One signed envelope for every message, with `message_id`, `nonce` and a
  replay guard on both ends. The signature covers the timestamp, so a captured
  message cannot be re-dated. A replayed *result* is refused too: it would
  otherwise settle a task that is still running.
- HMAC-SHA256 per-device credentials, filed under the peer's id on both sides,
  minted at pairing and returned exactly once. Nothing afterwards emits one —
  the UI and the API show a fingerprint instead.
- HTTPS/WSS enforced in code. Plain HTTP is refused outright in production mode,
  and permitted only for a loopback address in test mode, where it is logged as
  insecure every time.

### Safety across machines

- A task payload carrying anything credential-shaped is **refused**, not
  redacted — both when sending and again when receiving.
- Remote tasks address locations by name, resolved by the target through its own
  filesystem confinement, so a controller path never becomes a path on a machine
  that keeps its work elsewhere. Absolute controller paths are refused before
  dispatch.
- Tools declare an `ExecutionScope`. Six carry LOCAL — the ones whose parameters
  are this screen's coordinates or which hold state between calls on this
  keyboard — and are never dispatched.
- A device lost mid-flight parks its task as WAITING_FOR_DEVICE rather than
  failing it, because we do not know whether the work happened. Nothing is
  re-dispatched automatically; a resume is a user action, and automatic
  rerouting to another device is deliberately not in this phase.
- Conflicting remote tasks on one device are refused with the reason. Resources
  are scoped per machine, so two runs driving two different desktops do not
  serialise against each other.

### Interface and API

- A Devices panel: the fleet, one machine's detail (identity, capabilities,
  applications, CPU/RAM/GPU/VRAM, active tasks, history, heartbeat) and a
  distributed task view showing source, target, status and verification.
- Secure APIs under `/api/devices` for pairing, trust, capabilities, status,
  remote task send/cancel/pause/resume and history, plus `/api/devices/messages`
  — the one route another computer is expected to reach, authenticated by
  signature before anything in the payload is read.

### Observability

- Dispatch, network, execution and total latency per task, device availability
  and failure rate. The timing record has no field that can hold a parameter, an
  output or a message body, so there is nowhere for one to be put.

### Tests

- 158 new tests: the eleven security refusals of the spec driven through the
  real worker and dispatcher, a two-device lifecycle that creates real files on
  the "other" device, a three-step workflow across two machines, and
  disconnect/recovery. 1248 pass in total.

## [1.3.0] — 2026-08-17

Phase 13: skills. New capabilities can be added as packages without changing
Nexus core logic for each one.

### Skills

- Skill system with a versioned manifest, a persisted lifecycle
  (DISCOVERED → INSTALLED → ENABLED → DISABLED → UPDATED → REMOVED) and one
  authoritative registry that does not duplicate the tool registry.
- **No manifest field can carry code.** Declarative skills are a manifest plus
  an ordered list of registered tool calls; a field named `code`, `script`,
  `shell` or `eval` is a validation error rather than something ignored.
- **Untrusted Python is never imported.** Importing a module is arbitrary code
  execution, so the boundary sits at import time where refusal still means
  something. Built-ins ship in-tree and are trusted; external Python stays
  unimportable until the user marks it trusted explicitly.
- `SkillContext` is the only Nexus API a running skill gets — one method,
  `call_tool`, landing on the existing `agent.executor`. It additionally
  enforces the skill's own contract: manifest-declared tools only, granted
  permissions only, granted path scopes only, within its resource limits.
- Scoped permissions (`filesystem.write` limited to `documents/Reports`) with
  ALLOW ONCE / ALLOW / DENY. A one-run grant is never persisted.
- Manifest validation covering schema, permissions, tools, versions,
  dependencies and compatibility — including that the declared tool list and
  the declared permission list agree, so what the user is shown is what will
  happen.
- Update and rollback keeping the previous record for restore. A failed update
  rolls back automatically, and **new permissions introduced by an update are
  never inherited**.
- Capability discovery for planners: only enabled, granted, runnable skills are
  offered, and a model naming a skill that does not exist gets
  `CAPABILITY_UNAVAILABLE` plus the real alternatives — never an execution.
- Skill composition: a chain of skill names with a declared output-to-input
  mapping. One skill never calls another; every hop re-runs the full pre-flight.
- Workflow integration through the existing Phase 12 engine via a `SKILL` step
  kind. Disabling a skill invalidates every workflow that calls it.
- Six working built-in skills: Browser Research, Developer Assistant, File
  Organizer, System Monitor, Document Generator, Job Research. The Developer
  Assistant runs no shell (Nexus registers no shell tool), File Organizer
  defaults to a dry run, and Job Research cannot submit an application because
  the submitting tools are absent from its manifest.
- Developer mode: validate, inspect, reload and test a local package. Validation
  and inspection import nothing; reload and test require trust.
- 23 API endpoints, signed persistence, and one telemetry row per execution
  recording tool names and durations — never inputs or outputs.

### Fixed

- **`write_file` could not write to a named location.** Its siblings
  (`create_folder`, `open_folder`, `list_directory`) all accept
  `documents/report.md`; `write_file` required an absolute path, so that form
  resolved against the backend's working directory and was refused. It now
  accepts the same convention plus an explicit `location`.
- **The policy engine and the filesystem tools disagreed about what a path
  meant.** `policy_engine._check_path` resolved relative paths against the
  process working directory, so `documents/report.md` was blocked *before* the
  tool that understood it ever ran. Both now resolve through one shared
  `resolve_workspace_path`. Found by running the Document Generator against the
  real machine; it also affected three Phase 12 templates.
- **A missing dependency reported the generic `SKILL_INVALID`.** General
  validation ran before the dependency check, hiding the specific
  `DEPENDENCY_MISSING` code that tells a caller what to install.

## [1.2.0] — 2026-08-17

Phase 12: repeatable, verified workflows. Nexus stops being a system that does
one thing when asked and becomes one that can be *given a routine* — on a
schedule, on a file appearing, or on demand — without ever gaining authority it
did not already have.

### Workflows

- Domain model where **no field can carry code**: a step names a registered tool
  and supplies typed parameters, a condition picks from a closed enum. "Never
  execute arbitrary AI-generated code" is a property of the schema rather than a
  rule to remember (`workflows/models.py`).
- Risk, permissions and verification are **derived from the tool registry** on
  every save, so a definition cannot under-declare what it will do. A step
  naming `delete_file` is HIGH risk whatever the JSON claimed
  (`workflows/toolmap.py`).
- Validation before enabling: unknown tools, bad parameters, dependency cycles,
  unbounded loops, limits above the ceiling, high-risk steps with no
  verification, external side effects with no approval gate
  (`workflows/validator.py`).
- Execution engine running one step at a time through the *existing*
  `agent.executor`, so the policy engine, permission broker, verifier and audit
  log see a workflow step identically to any other (`workflows/engine.py`).
- Dry run that reports every step, its risk and the execution batches, and
  executes nothing. The check sits immediately before the executor call, so no
  code path reaches execution without passing it.
- Deterministic failure classification. An unattended run must not need a model
  to decide whether a retry is safe (`workflows/recovery.py`).
- Parallelism earned rather than assumed: dependency waves say what *may* run
  together, the resource model says what is *safe* to. Two application launches
  have no dependency edge and still cannot share the foreground.
- Bounded loops over a named location or a context list, with the item assigned
  into a named parameter — never interpolated into a template.
- Natural-language creation and editing that produce a definition and run
  nothing. The flagship request parses with no model call at all
  (`workflows/planner.py`).
- Persistent scheduler. Schedules survive a restart, and an occurrence missed
  while the process was down is skipped and reported rather than fired late
  (`workflows/scheduler.py`).
- File and application triggers where **only explicitly enabled workflows
  respond**, watching only directories the filesystem layer would allow
  (`workflows/triggers.py`).
- Conflict detection between runs from declared resources: one foreground, one
  cursor, no overlapping writes (`workflows/concurrency.py`).
- Seven working templates, validated against the live registry by the test suite
  rather than against a copy of it (`workflows/templates.py`).
- Signed definitions and integrity-checked execution checkpoints. A definition
  that runs unattended and cannot be verified is refused (`workflows/store.py`).
- 20 API endpoints, all over the manager so the conflict, permission and
  concurrency gates cannot be bypassed (`app/api/workflows.py`).
- Workflow builder, list, detail, history and approval dialog in the UI, with
  derived risk and permissions shown read-only because they are facts, not
  preferences (`WorkflowPanel.tsx`, `WorkflowBuilder.tsx`).
- Workflow outcomes recorded to the Phase 11 learning dataset — tool names,
  counts and durations, never parameters. Confidence stays null because nothing
  measured it.

### Fixed

- **`javascript:` and `data:` URLs were not rejected, only rewritten.**
  `validate_url` prepended `https://` to anything without `://`, turning
  `javascript:alert(1)` into a bogus host that failed DNS. Nothing executed, but
  a hostile input produced a confusing resolution error instead of a refusal.
  Dangerous schemes are now named and refused.
- **A paused workflow ran to completion.** The engine checked its cancellation
  callback between steps but never the execution state, so `manager.pause()`
  moved the run to PAUSED and every remaining step executed anyway.
- **`move_item` and `rename_item` declared no verification method.** They are
  absent from the Phase 11 per-tool map, so any MEDIUM-risk step using them was
  refused by the validator. Verification now falls back to the tool's category.
- **API tests wrote to the real data directory.** Startup now restores workflow
  schedules and sweeps interrupted runs, which reads and writes `data/`; the
  test client repoints `DATA_DIR` before its lifespan runs.

## [1.0.0] — 2026-08-16

First versioned release. Phases 1–10 of the build plan.

### Intelligence

- Goal state projected from the plan and the steps that actually settled, so
  progress cannot drift from what happened (`agent/goal_manager.py`).
- Five complexity tiers with reasoning budgets. Trivial requests never reach a
  model (`agent/task_decomposer.py`).
- Structural plan validation — unknown tools, bad parameters, contradictions,
  loops, missing dependencies — separate from the security decision
  (`agent/plan_validator.py`).
- Cached desktop world state with explicit invalidation, so "is Chrome open" is
  asked once per action rather than once per step (`agent/world_state.py`).
- State-aware execution: a step whose goal is already true is skipped rather
  than repeated (`agent/conditions.py`).
- Strategy ladder — DOM, then accessibility tree, then pixels — reporting what
  it rejected and why (`agent/strategy.py`).
- Post-task self-critique, marked advisory and never fed back as instruction
  (`agent/evaluator.py`).
- Task queue with priorities, replacing the flat refusal of a second task. One
  task still drives the desktop at a time (`agent/queue.py`).
- Clarification engine with phrasing rules enforced in code (`agent/clarify.py`).

### Memory

- Semantic knowledge store: chunking, embeddings behind a provider interface
  (NVIDIA, with a local lexical fallback that needs no network), integrity-
  stamped on disk (`memory/semantic_memory.py`).
- Five trust levels with a write policy. A model can never write above
  `untrusted`; anything below `user_approved` is fenced before a planner sees
  it (`memory/trust.py`).
- Gated retrieval: a plain command pays nothing, a question gets conversation,
  past strategies and relevant documents (`memory/retrieval.py`).

### Agents

- Specialist agents over one executor — the policy engine, permission broker
  and audit log see identical traffic whichever agent acted (`agents/`).
- A refusal is never retried, so no agent can grind against the security layer.
- Research agent fences every source; a hostile one is dropped and reported.
- Verification agent checks the finished task against what was asked, which is
  a different question from whether each step succeeded.

### Interface

- Design tokens as CSS variables; accessibility pass (skip link, reduced
  motion, global focus ring, ARIA roles on live regions and progress).
- Command palette on Ctrl+Space, distinguishing navigation from actions that
  touch the real desktop.
- Agent overlay driven by real goal state; task center wired to the queue.

### Production

- `nexus doctor`: fourteen diagnostics that each do real work
  (`scripts/doctor.py`).
- Error catalog with stable codes and an explicit `recoverable` flag; a policy
  refusal is never recoverable (`app/errors.py`).
- Benchmark suite reporting measured latency and success rates, never targets
  (`scripts/benchmark.py`).
- Security benchmark: 17 attack and failure-injection cases, each with a
  required outcome (`scripts/security_benchmark.py`).
- Task checkpointing and crash recovery. An interrupted task is reported, never
  replayed — resuming is the user's decision (`agent/checkpoint.py`).
- Build gate and CI covering backend, frontend and a committed-secret scan.

### Fixed

- **Memory integrity keys were read back with `.strip()`.** A random key
  beginning or ending with an ASCII whitespace byte — roughly one install in
  twenty — came back different from the key that signed the records, so every
  persisted memory failed verification after a restart and was silently
  discarded as tampered.
- **The final AI summary dominated task latency.** The phase-7 reasoning budget
  gated planning but not summarisation, so a trivial task spent under a second
  working and ~20s waiting for a 49B model to write one sentence. Median
  deterministic task latency went from 10,855 ms to 334 ms.
- A clarification request was re-diagnosed downstream as an empty plan, which
  replaced the question with a failure.
