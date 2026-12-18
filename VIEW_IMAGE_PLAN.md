# `view_image` — letting an agent see an image it reads itself

**Status:** SHIPPED. Build green, 29 new tests + 106 existing vision/prompt/plan-mode tests pass.

## Goal

An agent running in DynaMoE can call a tool (`view_image`) with a path to an image
file and the model actually *sees* the pixels on its next step — the same way it
already sees an image the user attached.

## What already exists (and what does not)

Images reach a turn through exactly one channel today:

- `CompletionTurnRequest.images: [TurnImage]` (row-major RGB) plus one **family
  placeholder** per image in the prompt text:
`DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder`
  - Inkling 2: `Inkling2PromptMarkers.familyDefault.imagePlaceholder`
- The engine expands each placeholder into a span of `image_token_id`, runs the
  vision tower, and binds the residual rows to those positions
  (`DeepSeekV41TurnImages.bind`, `Inkling2ImagePrompt.expand`).
- A continuation splices the previous prompt's token ids forward and carries
  `imageSpans: [TurnImageSpan]` so the already-expanded layout survives
  (`place` / `priceCarried`).

**The gap:** a tool result is text only. `AgentTool.execute` returns a JSON
string; `renderToolResultForModel` renders it to text; `framedToolResponses`
wraps it in the family's tool-response turn. There is no image channel, and the
continuation path *refuses* a new placeholder — `DeepSeekV41TurnImages.validateCarried`
and `Inkling2ImagePrompt.place` both require every image token in the prompt to be
covered by the carried spans.

So the work is two halves: (1) a tool that turns a file into a `TurnImage` and
records it on the tool call, and (2) an engine change that lets a continuation
carry *new* image spans after the already-expanded ones.

## Design

### 1. The tool

New file `DynaMoE/DynaMoE/ViewImageTool.swift`.

```
view_image(path: string) -> { path, width, height, bytes, note }
```

- Resolve `path` with `AgentHarness.resolvePath` (relative to the working dir).
- Refuse: missing file, directory, non-image UTType, > `ImageAttachmentPreparer.maxSourceBytes`
  (32 MB), undecodable.
- Prepare with `ImageAttachmentPreparer.prepare(data:fileName:)` — the same policy
  the composer uses (<=1024 px long edge, PNG for screenshots / JPEG otherwise,
  EXIF orientation baked in, metadata stripped, <=4 MB). One policy, one cost bound.
- Persist with `ImageAttachmentStore.shared.write(_:sessionId:)` so the image is
  durable and re-renders identically on a later history rebuild.
- Decode the prepared bytes to `TurnImage` with the family decoder
  (`DeepSeekV41ImagePixels.decode` / `Inkling2ImagePixels.decode`), matching what
  `ContentView.attachmentFragment` already does for user attachments.
- Return the ref + the `TurnImage` to the harness; the harness attaches the ref to
  the `ToolCallRecord`.

**The tool never writes a placeholder into its result text.** The placeholder is
structural and is inserted by the renderer that knows the family, *after*
sanitization. That keeps the sanitizer free to neutralize a literal
`DeepSeekV41VisionMarkers.familyDefault.imagePlaceholder`

### 2. The record carries the image

`ToolCallRecord` (`ChatModels.swift`) gains `attachments: [ImageAttachmentRef]?`
(optional, `decodeIfPresent` / `encodeIfPresent` — old sessions decode unchanged).

This is the whole persistence story: the image lives in the asset store, the
record holds metadata, and the existing orphan prune keeps it alive once
`ContentView.attachmentRelativePaths(in:)` also walks `message.toolCalls`.

### 3. Rendering: one placeholder per image, in prompt order

New file `DynaMoE/DynaMoE/ToolResultImages.swift` — the single owner of "which
family placeholder, how many, in what order".

- `placeholder(for family:) -> String?` (nil for a family with no tower).
- `turnImages(for refs:, family:) -> [TurnImage]` — decode in ref order.
- `inklingGrids(for refs:) -> [Inkling2ImageGrid]` — `ceil(h/40) x ceil(w/40)`.

Two render paths must agree byte-for-byte (the existing
`testTheLiveContinuationSuffixMatchesTheHistoryRender` gate):

**Live continuation** (`ContentView.framedToolResponses`):
- `responseSlots` becomes `[ToolResponseSlot?]` = `{ json, imageRefs }` so the
  record's attachments travel with the result string.
- DeepSeek: `formatDeepSeekV41ToolResponseTurn` gains an image count per response
  and emits `toolOutputBegin + placeholder x n + escaped(payload) + toolOutputEnd`.
- Inkling: the tool turn is built from parts —
  `Inkling2Prompt().render(parts: [.image(grid)..., .text(payload)], role: "tool", toolName: name)`.
- Every other family: no placeholder; emit the existing metadata notice.

**History rebuild** (`ContentView`'s prompt-building walk):
- For each `call` in `msg.toolCalls` with attachments, append the images to
  `turnImages` in the same order and pass the count (DeepSeek) / grids (Inkling)
  on the `ConversationTurn`.
- `ChatPromptFormatter.ConversationTurn` gains a family-neutral `imageCount`
  (Inkling keeps `imageGrids`); the DeepSeek `.toolResult` branch emits
  `imageCount` placeholders; the Inkling branch already renders `imageGrids`.

### 4. Engine: a continuation may add new spans

Invariant today: `imageSpans.count == images.count` and every image token is
covered. New invariant: **`imageSpans.count <= images.count`** — `images` is
always the full list in prompt order, `imageSpans` is the already-expanded prefix.

`CompletionTurnRequest` keeps its shape; only the documented invariant changes.

**DeepSeek** (`DeepSeekV41TurnImages`):
- `priceMixed(tokenIds:images:carriedRanges:spec:)` — validate the carried ranges
  as `validateCarried` does; count placeholders *after* the last carried range and
  require `== images.count - carriedRanges.count`; price the new images.
- `bindMixed(tokenIds:images:carriedRanges:spec:rowWidth:encode:)` — fill rows for
  the carried ranges, then expand each remaining placeholder with the next new
  span. Returns `(tokenIds, rows, spans)` where `spans = carried + new`.
- A placeholder *before* the last carried range, or inside one, is refused by
  name — it would shift every row after it.

**Inkling** (`Inkling2ImagePrompt`):
- `placeAndExpand(tokenIds:spans:at:imageTokenID:rowWidth:)` — same walk; final
  check becomes `markersInPrompt == covered + expanded`.

**`CompletionEngine`** (both branches) picks one of three shapes:
```
carried == 0 && images.isEmpty   -> no images
carried == 0                     -> price / bind          (unchanged)
images.count == carried.count    -> priceCarried / place (unchanged)
otherwise                        -> priceMixed / bindMixed (new)
```
`TurnResult.imageSpans` returns the full list, so the next continuation carries
all of them and falls back to the `place` path.

**Cost note (important).** An image turn always re-prefills from position 0 —
`runnerReused = boundRows.isEmpty ? reusablePrefix : 0` (DeepSeek) and
`reusablePrefix = 0` when `inklingImageRows` is non-empty (Inkling). So once an
agent views an image, **every later step of that run re-prefills the whole
conversation**. That is already true of a user attachment; `view_image` makes it
reachable mid-run. Mitigation in v1: a per-run cap on `view_image` calls (section 6).
A digest-keyed resume for image turns is a separate slice and is not proposed here.

### 5. Hardening (found while reading)

`PromptMarkers.substitutions` neutralizes Inkling's image placeholder but **not**
DeepSeek's, and `DeepSeekV41PromptDialect.escaped` does not list it either. A
`file_read` of a file containing the DeepSeek image placeholder therefore injects
a live image token and breaks the placeholder count. Add it to both, in the same
change (the placeholder we emit is inserted after sanitization, so it is unaffected).

### 6. Guard rails

- `AgentHarness.toolUnavailableReason("view_image")` returns a reason when
  `ModelConfig.supportsVision(modelPath: CompletionEngine.shared.loadedModelPath)`
  is false — so it is not advertised, not loadable, and a call is refused by name.
- Seeded like `subq_decide`: registered always, loaded in `registerDefaultTools`
  and `coreLoadedTools()` only while available, plus
  `syncViewImageAvailability()` called from the model load/switch/unload sites in
  `ContentView` (the four `CompletionEngine.shared.configure` calls).
- `runScopedForbiddenToolNames` += `view_image` — subagent runs are out of scope
  (their backends have no image channel), so a run-scoped harness refuses it.
- `pathReadToolNames` += `view_image` — the containment read rule applies.
- `requiredValueArgumentKeys["view_image"] = ["path"]`.
- `PlanModePolicy.allowedToolNames` += `view_image` (read-only).
- Per-run cap: `AgentRunGuardState.viewImageCount`, enforced in `runToolInTurn`
  the way `applyWebSearchLoopGuard` is (default 4). Past the cap the tool returns
  an error telling the model to work with what it has.
- Cloud turns: refused in `execute` with a clear message ("view_image needs a
  local vision model; this conversation is using a cloud provider"). Providers do
  not uniformly accept images in a `role: "tool"` message, so cloud delivery is a
  separate slice.

### 7. UI / docs

- `ToolCallCardView` and `ToolExecutionTimelineView`: icon (`photo`) and
  `primarySummary` (last path component). Optional polish: a thumbnail in the
  expanded card from `ImageAttachmentStore.shared.absoluteURL(for:)`.
- `SettingsSheetView.toolSummaryCard` and `HelpAndSettingsGuideView` tool list.

## Files

**New**
- `DynaMoE/DynaMoE/ViewImageTool.swift`
- `DynaMoE/DynaMoE/ToolResultImages.swift`
- `DynaMoETests/ViewImageToolTests.swift`
- `DynaMoETests/ToolResultImagePromptTests.swift`

**Modified**
- `AgentHarness.swift` — register, availability, seeding, guard, render entry points
- `ChatModels.swift` — `ToolCallRecord.attachments`
- `ChatPromptFormatter.swift` — `ConversationTurn.imageCount`, DeepSeek/Inkling tool-result render
- `ContentView.swift` — history walk, `framedToolResponses`, `allImages` threading,
  `attachmentRelativePaths`, availability sync
- `CompletionEngine.swift` — three-way price/bind dispatch (both families)
- `DeepSeekV41/DeepSeekV41TurnImages.swift` — `priceMixed` / `bindMixed`
- `DeepSeekV41/DeepSeekV41Prompt.swift` — `Turn.imageCount`, `escaped` hardening
- `Inkling2/Inkling2ImagePrompt.swift` — `placeAndExpand`
- `PromptMarkers.swift` — DeepSeek image placeholder substitution
- `AgentPlanMode.swift`, `AgentRunGuardState.swift`
- `ChatDetailView.swift`, `ToolExecutionTimelineView.swift`, `SettingsSheetView.swift`,
  `HelpAndSettingsGuideView.swift`

## Test plan (pure logic, no model required)

- `ViewImageToolTests`: path resolution, missing/dir/non-image/oversized/undecodable
  refusals, success writes a ref and returns metadata, unavailable without a tower,
  refused in run scope, allowed in plan mode, per-run cap.
- `ToolResultImagePromptTests`:
  - `priceMixed` / `bindMixed`: carried + new placeholder; count mismatch refused;
    placeholder before/inside a carried range refused; digest mismatch refused.
  - `placeAndExpand`: same cases for Inkling.
  - Rendering parity: live continuation suffix == history rebuild for a tool result
    carrying an image, both families (extend the existing parity gate).
  - `ToolCallRecord` Codable round-trip with attachments; `attachmentRelativePaths`
    includes tool-call attachments.
  - `PromptMarkers` neutralizes the DeepSeek image placeholder in a tool payload.

## Decisions (resolved)

1. **Tool name** — `view_image`.
2. **Auto-load** — loaded automatically whenever the loaded model has a vision
   tower; `syncViewImageAvailability()` keeps it in step with load/switch/unload.
3. **Cloud** — out of scope for v1 (refused with a clear message).
4. **Subagents** — out of scope for v1 (`runScopedForbiddenToolNames`).
5. **Cap** — 8 `view_image` calls per OPERATOR TURN (one send plus all its agent
   steps), i.e. the `AgentRunGuardState` scope, not per step and not per session.
   A new user message starts from zero. Two refinements:
   - a repeat view of a `sha256` already attached in this turn returns an
     "already visible in this conversation" note and adds no new span (the
     encode is cached, but the prompt positions would not be);
   - past the cap the call is refused with an error telling the model to work
     with what it has (same shape as the search-budget guardrail).


---

## What shipped (as built)

| Piece | File |
|---|---|
| The tool | `DynaMoE/DynaMoE/ViewImageTool.swift` — `ViewImageTool` + `ImageProducingTool` protocol |
| Family placeholder / decode / grid | `DynaMoE/DynaMoE/ToolResultImages.swift` |
| Record carries the image | `ChatModels.swift` — `ToolCallRecord.attachments` |
| Budget + repeat-view dedupe | `AgentRunGuardState.swift` — `viewImageCount`, `viewedImageDigests`, `ViewImageVerdict` |
| Availability / seeding / guard | `AgentHarness.swift` — `toolUnavailableReason`, `syncViewImageAvailability`, `viewImageBudgetPerTurn` |
| DeepSeek mixed price/bind | `DeepSeekV41TurnImages.swift` — `priceMixed`, `bindMixed`, `validateCarried(claimAll:)` |
| Inkling mixed place/expand | `Inkling2ImagePrompt.swift` — `placeAndExpand` |
| Engine dispatch | `CompletionEngine.swift` — three-way price/bind in both family branches |
| Prompt rendering | `DeepSeekV41Prompt.swift` (`Turn.imageCount`), `Inkling2ToolDialect.swift` (`resultTurn(grids:)`), `ChatPromptFormatter.swift` (`ConversationTurn.imageCount`) |
| Live + history wiring | `ContentView.swift` — `responseImages`, `framedToolResponses(decodedImages:)`, `nextTurnImages`, prune walk, availability sync |
| Marker hardening | `PromptMarkers.swift` — DeepSeek placeholder in BOTH the broad and the narrow table |
| UI / docs | `ChatDetailView`, `ToolExecutionTimelineView`, `SettingsSheetView`, `HelpAndSettingsGuideView` |

### Two things found while building (not in the original plan)

1. **`validateCarried` had to learn `claimAll`.** Its rule "every image token in the
   prompt is claimed by a carried span" is exactly what a mixed continuation
   violates. It now takes `claimAll: Bool = true`; only the mixed path passes
   `false`. Every other caller keeps the strict rule.
2. **The DeepSeek placeholder belongs in the NARROW sanitizer too.** The literal
   appears in zero tracked files, so neutralizing it in `file_read` output cannot
   break a `file_edit` anchor (unlike Inkling's, which appears in five files and
   stays in the broad table only, closed at the render layer by
   `Inkling2Prompt.escaped`).

### Test results

- `ViewImageToolTests` — 15 pass
- `ToolResultImagePromptTests` — 14 pass
- `ChatPromptFormatterConversationTests`, `DeepSeekV41ImagePromptTests`,
  `DeepSeekV41TurnImagesTests`, `DeepSeekV41ToolDialectTests`, `PlanModeTests`,
  `SubagentEnablementTests` — 106 pass
- `ModelDogfoodAndPrefixCacheTests` system-prompt cases — 2 pass
- `DynaMoETests` + Inkling vision + attachment suites — 1 pre-existing failure
  (`testQwen38FlashNextForward`, a 121 GB Metal forward producing zeros; unrelated)
