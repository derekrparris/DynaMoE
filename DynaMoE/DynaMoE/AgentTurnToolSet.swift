//
//  AgentTurnToolSet.swift
//  DynaMoE
//
//  ONE agent turn's loaded tool set.
//
//  `loadedTools` was a single stored dictionary on `AgentHarness.shared`, which
//  was correct while one agent turn could run at a time. Slice 4b made cloud agent
//  turns concurrent and slice 5a let a local turn stream beside them, and a single
//  set is destructive in two ways once two turns are live:
//
//   * One turn's search guard tripping calls `unloadTool("web_search")`, which
//     removed it for the neighbour too. The neighbour kept sending `tools` that no
//     longer included it while its own `webSearchDisabled` still said false — the
//     two turns disagreed about the surface, and the guard believed it had only
//     escalated one of them.
//   * A `tools_load` from either turn rewrote the set the other re-reads on every
//     step, so a turn's advertised surface changed under it mid-run.
//
//  So a turn carries its own set, seeded from the process default at step 0 and
//  mutated by that turn's `tools_load`, `tools_unload` and search guard. The set's
//  lifetime is the turn's: a finished turn leaves nothing behind, which is the
//  third invariant (a turn that ended with search disabled must not leave the NEXT
//  turn starting without the tool).
//
//  Three deliberate properties:
//
//  1. **A reference box, not a value.** The loops mutate it between steps and it
//     has to be visible to a tool executing in another task; a value would have to
//     be threaded back through the return of every call, and the guard's unload is
//     decided inside `applyWebSearchLoopGuard`, which does not return the set.
//  2. **Locked, not actor-isolated.** A turn's tool calls can overlap (a cloud step
//     dispatches several concurrently) and the type is read from `nonisolated`
//     helpers. Same reasoning as `AgentRunGuardState`'s lock in `AgentRunContext`.
//  3. **It never mutates the catalog.** `tools` (everything installed) stays
//     process-wide; this is the subset one turn advertises, and a name is only
//     ever resolved against the catalog at load time.
//

import Foundation

/// One agent turn's loaded tools, and the lock that keeps them consistent.
///
/// `@unchecked Sendable` because every access goes through `lock`; the dictionary
/// itself is never handed out, only copies.
nonisolated public final class AgentTurnToolSet: @unchecked Sendable {
    private let lock = NSLock()
    private var tools: [String: AgentTool]
    /// Plan mode's armed read core, per turn for the same reason the set is:
    /// `setActiveMode` adds these on the way into plan mode and removes them on
    /// the way out, and a process-wide record of "what plan mode armed" would let
    /// one turn's exit disarm a neighbour's tools.
    private var armedByPlanMode: Set<String> = []
    /// Which conversation owns this set, for the diagnostics that name a holder.
    /// A run-scoped harness has no conversation; nil is fine and simply means no
    /// name to report.
    public let sessionId: UUID?

    public init(sessionId: UUID?, tools: [String: AgentTool]) {
        self.sessionId = sessionId
        self.tools = tools
    }

    /// A snapshot, for the callers that build a prompt or a `tools` array. A copy
    /// rather than the live dictionary so a reader cannot hold the lock across a
    /// generation.
    public var snapshot: [String: AgentTool] {
        lock.lock()
        defer { lock.unlock() }
        return tools
    }

    public var loadedNames: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return Set(tools.keys)
    }

    public var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return tools.count
    }

    public func tool(named name: String) -> AgentTool? {
        lock.lock()
        defer { lock.unlock() }
        return tools[name]
    }

    public func isLoaded(_ name: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return tools[name] != nil
    }

    /// Removes, and reports whether anything was there.
    @discardableResult
    public func remove(_ name: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return tools.removeValue(forKey: name) != nil
    }

    /// Applies a mutation under the lock, so a read-modify-write cannot
    /// interleave with a concurrent step's and lose one of the two changes.
    ///
    /// Plan mode's armed names are deliberately NOT cleared: this is the path
    /// every `tools_load`/`tools_unload`/search-guard unload takes, and clearing
    /// them there silently disarmed the read core the mode had added. A true
    /// reset uses `replaceAll`.
    @discardableResult
    public func mutate<T>(_ body: (inout [String: AgentTool]) -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body(&tools)
    }

    /// Replaces the whole set and clears plan mode's record, for a true reset to
    /// the core surface.
    public func replaceAll(with replacement: [String: AgentTool]) {
        lock.lock()
        defer { lock.unlock() }
        tools = replacement
        armedByPlanMode.removeAll()
    }

    // MARK: - Plan mode's armed core

    /// Arms `name` and records that PLAN MODE put it there, so leaving the mode can
    /// take it away again without removing a tool the operator loaded.
    ///
    /// REACHABILITY, stated because the invariant below is weaker than it reads.
    /// `setActiveMode` is the only caller, and it only arms on a mode FLIP. The
    /// one `setActiveMode` call made with a set bound is a continuation's
    /// re-assertion (`ContentView` asserts the mode before `turns.begin` mints a
    /// set, so a FRESH turn binds nil and arms the process default instead), and
    /// a re-assertion skips the flip block. So in production this record is
    /// never populated, and `disarmPlanMode` would remove nothing.
    ///
    /// That is not a defect today: a fresh plan turn's set is SEEDED from the
    /// process default, which the unbound assertion already armed, so the turn
    /// advertises the read core it needs; and a turn's set dies with the turn, so
    /// there is nothing to disarm. What it means is that "one turn cannot disarm
    /// a neighbour" holds because nobody disarms, not because this record stops
    /// them. Making it real means asserting the mode after the set exists, which
    /// is a different change: the assertion has to precede the slot claim (see
    /// the comment at that call site) and `begin` follows it.
    public func armForPlanMode(_ tool: AgentTool, named name: String) {
        lock.lock()
        defer { lock.unlock() }
        tools[name] = tool
        armedByPlanMode.insert(name)
    }

    /// Removes everything plan mode armed, and only that. Returns the names it
    /// removed so the caller can decide whether the grammar needs rebuilding.
    @discardableResult
    public func disarmPlanMode() -> Set<String> {
        lock.lock()
        defer { lock.unlock() }
        let removed = armedByPlanMode.filter { tools[$0] != nil }
        for name in armedByPlanMode { tools.removeValue(forKey: name) }
        armedByPlanMode.removeAll()
        return Set(removed)
    }

    public var planModeArmedNames: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return armedByPlanMode
    }
}
