# `view_image` for cloud models

**Status:** SHIPPED. Build green; 13 new tests + 151 existing cloud/vision/plan-mode tests pass.

## Goal

A cloud conversation can call `view_image` and the provider actually sees the
picture on the next step — the same way a local vision model does.

## What already exists

Cloud turns already carry images, but only from USER attachments:

- `ChatMessage.attachments: [ImageAttachmentRef]?` on a user turn.
- `CloudMessageAssembler.assemble` turns those into `CloudChatMessage.imageParts`
  (data URLs) via `attachmentCarryingContent`, gated on `imagesSupported`
  (`visionSupport(forProvider:providerModelId:)`) and on `CloudImageDelivery`
  (`.all` vs `.newestUserTurnOnly`).
- `CloudChatMessage.encode` emits `content` as a parts array
  (`[{"type":"text"},{"type":"image_url","image_url":{"url":…}}]`) when
  `imageParts` is non-empty, and a bare string otherwise.
- A provider that rejects an image part is detected by
  `CloudTurnFailure.indicatesImageRejection` and the model is un-marked
  vision-capable for the rest of the run.

**The gap:** a TOOL result is text only. `CloudMessageAssembler.toolExchange`
builds `role: "tool"` messages with `content: toolResultContent(for:)` — a
string. There is no image part, and `ToolCallRecord.attachments` (added with the
local `view_image` slice) is not read by the cloud assembler at all.

## The two things that make this different from the local slice

1. **No placeholder, no tower.** A local turn expands a placeholder token into
   a span of `image_token_id` and binds the vision tower's rows to it. A cloud
   provider owns its own templating: the picture is an `image_url` content part
   on the message, and there is nothing to expand.
2. **A `role: "tool"` message with a parts array is not universally accepted.**
   OpenAI's Chat Completions accepts `content` as an array on a `tool` message
   only for some models; several providers accept it on `user` messages only.
   So the delivery shape has to be chosen per provider, and a refusal has to
   degrade to a notice rather than fail the run.

## Design

### 1. The tool: one change, not a second tool

`ViewImageTool` already does the work (resolve, refuse, prepare, store, return
the ref). What changes is its **availability gate**:

- Today `toolUnavailableReason("view_image")` requires
  `ModelConfig.supportsVision(modelPath: CompletionEngine.shared.loadedModelPath)`
  — a LOCAL tower. A cloud conversation has no local tower, so the tool is not
  offered at all.
- New rule: available when EITHER a local vision tower is loaded OR the
  conversation's cloud model is marked vision-capable.

The gate is a static function with no conversation context, so it needs one
piece of plumbing: the cloud send path already knows `visionCapable` for the
turn. Bind it as a task-local (`AgentHarness.executingCloudVisionCapable`)
around `executeTool`, the same way `executingSessionId` / `executingTurnMode`
are bound, and have `toolUnavailableReason` read it. A local turn leaves it
false and falls back to the loaded-model check.

### 2. The record: already carries the image

`ToolCallRecord.attachments` exists. The cloud tool loop
(`ContentView.executeCloudToolCalls`) must copy it onto the record the way the
local loop does — **this is a bug in the shipped slice**: the cloud path's
`updateRecord` copies status/output/error/duration and drops `attachments`, so
a `view_image` call in a cloud conversation would persist a record with no
image. Fixed here, first.

### 3. The wire: an image part on the tool message

`CloudMessageAssembler.toolExchange` gains the record's attachments:

- Resolve each ref to a data URL (the same `buildImageDataURLs` path the user
  attachments use — one encoder, one cost bound).
- Attach them to the `role: "tool"` message as `imageParts`, so
  `CloudChatMessage.encode` emits the parts array.

Two delivery shapes, chosen per provider (a `CloudToolImageDelivery` enum):

- **`.toolMessageParts`** (default): the parts array on the `tool` message.
  What OpenAI's own docs show for vision + tools.
- **`.followUpUserMessage`**: the tool message stays text-only and the pictures
  ride a `user` message immediately after it. For providers that reject a parts
  array on a `tool` message.

Which shape a provider gets is a registration fact like `supportsVision`
(`CloudModelRegistry`), defaulting to `.toolMessageParts` and flipping to
`.followUpUserMessage` when a provider refuses.

### 4. The refusal path: degrade, do not fail

The existing image-rejection retry (`didRetryWithoutImages`) is the model for
this. Extend it:

- A 400/422 whose body matches `indicatesImageRejection` on a step whose
  pictures came from a TOOL result → retry the step with the tool images
  replaced by the metadata notice, and remember the provider needs
  `.followUpUserMessage` (or, if that also fails, that this model cannot take
  tool images at all).
- Do NOT un-mark `supportsVision` for the model: the model may still take user
  attachments. A separate flag records "tool images unsupported".

### 5. Pricing and the odometer

`CloudMessageAssembler.approximatePromptTokens` already counts
`message.imageParts?.count * estimatedTokensPerImage`. A tool message with
parts is counted by the same line — no change needed, but a test should pin it
so a future refactor cannot drop it.

### 6. The `view_image` budget

`AgentRunGuardState.viewImageCount` is per operator turn and already covers the
cloud loop (`executeCloudToolCalls` carries the same guard state). No change.

### 7. Out of scope

- The Anthropic flavor: `AnthropicCloudChatService` is a placeholder that
  throws `unsupportedFlavor`. Nothing to carry images through until it exists.
- Subagents: unchanged from the local slice — `runScopedForbiddenToolNames`
  still refuses `view_image`.

## Files

**Modified**
- `DynaMoE/DynaMoE/AgentHarness.swift` — `toolUnavailableReason` cloud branch,
  `executingCloudVisionCapable` task-local
- `DynaMoE/DynaMoE/ContentView.swift` — cloud loop copies `attachments` onto the
  record; binds the task-local; passes `visionCapable` into the assembler
- `DynaMoE/DynaMoE/CloudChatTypes.swift` — `toolExchange` image parts,
  `CloudToolImageDelivery`, `approximatePromptTokens` test hook
- `DynaMoE/DynaMoE/CloudProvider.swift` — per-model tool-image delivery flag
- `DynaMoE/DynaMoE/CloudChatClient.swift` — nothing if the wire shape is already
  the parts array; the refusal detection is in `CloudChatTypes`

**New**
- `DynaMoETests/CloudViewImageTests.swift`

## Test plan (pure logic, no network)

- `toolExchange` with a record carrying attachments emits a `tool` message with
  `imageParts`, and `encode` produces the parts array.
- A record with no attachments is byte-identical to today's output.
- `.followUpUserMessage` emits a text-only tool message plus a trailing user
  message carrying the pictures.
- `toolUnavailableReason("view_image")` is nil when the cloud vision task-local
  is true, and non-nil when neither a local tower nor the cloud flag is set.
- The cloud loop copies `attachments` onto the record (the bug fix).
- `approximatePromptTokens` counts a tool message's image parts.
- The refusal path: a 400 naming `image_url` on a tool-image step retries with
  the notice and does not un-mark `supportsVision`.

## Decisions I need from you

1. **Default delivery shape** — `.toolMessageParts` (proposed) or
   `.followUpUserMessage`? I recommend `.toolMessageParts` with the refusal
   fallback, because it is the shape OpenAI documents.
2. **Per-provider flag** — a new `CloudModelRegistry` flag (proposed), or reuse
   the existing `supportsVision` mark and let the refusal path decide?
3. **Should a cloud conversation's `view_image` be gated on the model being
   marked vision-capable at all** (proposed), or offered always and left to the
   provider to refuse?


---

## What shipped (as built)

| Piece | File |
|---|---|
| Wire shape + delivery enum | `CloudChatTypes.swift` — `CloudToolImageDelivery`, `toolExchange(toolImageDataURLs:toolImageDelivery:)`, `carriesToolImages` |
| Per-model registry flag | `CloudProvider.swift` — `toolImageFollowUpDefaultsKey`, `modelIdsNeedingToolImageFollowUp`, `setToolImageFollowUp`, `toolImageDelivery(forModel:provider:)` |
| Gate + task-local | `AgentHarness.swift` — `executingCloudVisionCapable`, `toolUnavailableReason("view_image")` |
| Cloud loop | `ContentView.swift` — copies `attachments` onto the record (the shipped-slice bug), binds the task-local, arms `view_image` into the turn's set, builds `toolImageDataURLs`, threads delivery through all three assembler call sites, two-stage refusal retry |
| Tests | `DynaMoETests/CloudViewImageTests.swift` — 13 |

### Decisions, as resolved

1. **`.toolMessageParts` default** — the parts array on the `tool` message; the
   follow-up shape is the registered exception, not the default.
2. **New registry flag** — `dynamoe_cloud_<provider>_tool_image_followup`, a
   per-model list of models that need the follow-up shape. Separate from the
   vision mark on purpose: a vision model can still refuse a parts array on a
   tool message, and the two facts take different recoveries.
3. **Gated** — `view_image` is offered on a cloud turn only when the model is
   marked vision-capable.

### Two things found while building

1. **The cloud tool loop dropped `attachments`.** `executeCloudToolCalls`'s
   `updateRecord` copied status/output/error/duration and not the attachments,
   so a `view_image` call in a cloud conversation persisted a record with no
   image. Fixed first.
2. **The gate is a static function with no conversation context.** The cloud
   answer had to be bound as a task-local (`executingCloudVisionCapable`) at
   two places: around `executeTool` (so a call is not refused) and around
   `availableToolDefinitions` (so the tool is not filtered out of the `tools`
   array). Both are the same value, `visionCapable` / `imagesAllowed`.

### Refusal path

Two-stage, and deliberately ordered:

1. A 400/422 matching `indicatesImageRejection` on a step whose pictures came
   from a TOOL result → retry the same step with `.followUpUserMessage` and
   record the model in the follow-up list. This is a SHAPE problem, not a
   vision problem.
2. Only if that also fails does the existing `imagesAllowed` block run, which
   un-marks the model vision-capable.

`carriesToolImages` counts only a parts array on a `role: "tool"` message, so
the follow-up shape cannot re-trigger the first stage.

### Test results

- `CloudViewImageTests` — 13 pass
- `CloudMessageAssemblerTests`, `CloudVisionAssemblerTests`,
  `CloudVisionRegistrationTests`, `CloudVisionWireFormatTests`,
  `CloudModelRegistryTests`, `CloudImageDeliveryPolicyTests`,
  `CloudChatRequestTests`, `CloudAgentStepPlanTests`, `CloudStepPromptTests` — 65 pass
- `CloudContextOdometerTests`, `CloudPrefixStabilityTests`, `CloudTurnFailureTests`,
  `CloudAgentLoopPolicyTests`, `CloudCompactionBoundaryTests`, `CloudSubagentRelayTests`,
  `ViewImageToolTests`, `ToolResultImagePromptTests`, `PlanModeTests` — 86 pass
