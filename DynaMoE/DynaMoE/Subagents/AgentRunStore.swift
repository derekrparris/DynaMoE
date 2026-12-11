//
//  AgentRunStore.swift
//  DynaMoE
//
//  Durable record of every subagent run. See SUBAGENTS.md §10 and §11.
//
//  One JSON file per run under
//  `~/Library/Application Support/DynaMoE/agent-runs/<sessionId>/<runId>.json`.
//  Application Support rather than Caches for the same reason the chat session
//  store lives there: a run's transcript and report are the only record of work
//  that already happened, and regenerating them is impossible.
//

import CryptoKit
import Foundation

/// Persists `AgentRunRecord`s and answers what survived the last launch.
///
/// Writes are serialized off the main actor and skipped when the bytes have not
/// changed, so a caller can persist on every tool boundary without paying for a
/// re-encode of an unchanged run. Reads are synchronous because they run when a
/// view appears or the app launches, never in a generation loop.
nonisolated final class AgentRunStore: @unchecked Sendable {
    static let shared = AgentRunStore(rootURL: AgentRunStore.processRootURL)

    /// The app writes under Application Support. A test run must not: a case
    /// that finishes a run would otherwise leave a record in the operator's
    /// real history, which is the same class of leak the request-log recorder
    /// guards against.
    ///
    /// One directory per PROCESS: `shared` is process-wide and cases run in
    /// parallel, so a fixed shared path let them see each other's records (and
    /// kept every earlier launch's files forever), which made `loadAll`,
    /// `prune` and the retention counts order-dependent. The pid is enough to
    /// separate concurrent test processes, and the files stay in the temp
    /// directory where the system can reap them.
    static var processRootURL: URL {
        if ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
            || ProcessInfo.processInfo.environment["XCTestBundlePath"] != nil {
            return FileManager.default.temporaryDirectory
                .appendingPathComponent("dynamoe-agent-runs-tests-\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
        }
        return defaultRootURL
    }

    /// A run with no parent session still needs a bucket. The directory name is
    /// deliberate rather than a UUID so it reads as "not part of a conversation"
    /// when someone opens the folder.
    static let unscopedSessionDirectory = "unscoped"

    /// Per-entry budgets applied before writing. A run's transcript is unbounded
    /// by design (a model may read a large file), and a store that writes it
    /// verbatim makes one run the size of the repository it inspected.
    nonisolated enum TranscriptBudget {
        static let toolOutput = 16_384
        static let assistantText = 32_768
        static let thinking = 16_384
        static let status = 2_048
        static let task = 16_384
        /// One tool argument (a `file_write` body is the usual offender). The
        /// record is a summary of what happened, not a second copy of the file:
        /// the arguments and `rawArguments` together used to store a written
        /// file twice in a 0644 JSON file.
        static let argumentValue = 2_048
        static let rawArguments = 8_192
        /// A coordinator message or the spawn's conversation excerpt.
        static let message = 8_192
        static let contextSummary = 16_384
        /// A worktree diff is the report's most useful artifact, so it gets a
        /// larger budget than a single tool output. Applying never reads this
        /// copy: the live worktree supplies the full patch.
        static let reportDiff = 65_536
    }

    /// What retention keeps: the newest `keepNewest` runs, plus anything younger
    /// than `keepDays`, and never a run younger than `minimumAgeHours`.
    nonisolated struct RetentionPolicy: Sendable {
        var keepNewest: Int = 200
        var keepDays: Double = 30
        var minimumAgeHours: Double = 24

        static let standard = RetentionPolicy()
    }

    /// The retention the app runs with, from the operator's Settings. A
    /// non-positive or malformed value keeps the default rather than disabling
    /// the only bound on the store.
    ///
    /// The upper bounds are enforced HERE and not only in the Stepper: a
    /// defaults value written outside the UI (a script, a restored backup)
    /// otherwise made "keep 30 days" mean "keep forever", which is the one
    /// direction the bound exists to prevent.
    static func configuredPolicy(defaults: UserDefaults = .standard) -> RetentionPolicy {
        var policy = RetentionPolicy.standard
        if let days = defaults.object(forKey: "dynamoe_subagent_retention_days") as? NSNumber,
           days.doubleValue > 0 {
            policy.keepDays = min(max(days.doubleValue, 1), 365)
        }
        if let runs = defaults.object(forKey: "dynamoe_subagent_retention_runs") as? NSNumber,
           runs.intValue > 0 {
            policy.keepNewest = min(max(runs.intValue, 20), 2_000)
        }
        return policy
    }

    let rootURL: URL
    private let fileManager: FileManager
    private let ioQueue = DispatchQueue(label: "dynamoe.agent-run-store", qos: .utility)
    /// Marks the store's own queue so a synchronous entry point reached from
    /// code already running on it can execute inline. A same-queue
    /// `ioQueue.sync` is a libdispatch abort, not a deadlock: `deleteSession`
    /// re-scoped its survivors from inside `ioQueue.async` and called
    /// `saveImmediately`, which took the process down with
    /// "dispatch_sync called on queue already owned by current thread".
    private let ioQueueMarker = DispatchSpecificKey<UInt8>()
    private static let ioQueueMarkerValue: UInt8 = 1
    private let signatureLock = NSLock()
    private var writtenSignatures: [String: SHA256Digest] = [:]
    /// Runs and sessions a caller deleted. Writes are queued, so a save that
    /// was captured before its delete can land after it and bring the file
    /// back; the tombstone is what makes the delete final. Bounded because only
    /// the most recent deletions can still have an in-flight save behind them.
    private var deletedRunIds: Set<UUID> = []
    private var deletedRunOrder: [UUID] = []
    private var deletedSessionIds: Set<UUID> = []
    private var deletedSessionOrder: [UUID] = []
    /// Bounded because only the most recent deletions can still have an
    /// in-flight save behind them. Sized so one bulk clear (a conversation's
    /// whole run history) cannot evict its OWN earliest tombstones while the
    /// saves captured before it are still queued; a UUID apiece is cheap.
    private let maximumTombstones = 10_000
    /// Terminal records whose report has not been relayed, keyed by session
    /// bucket and carrying the text the relay will inject. Built once from
    /// disk (off the main actor at launch) and kept current by
    /// `writeNow`/`delete`. The report relay asks this instead of decoding
    /// every record in a conversation on each send.
    ///
    /// It carries the PAYLOAD, not just the id, because the send path is
    /// synchronous by contract: with ids alone it had to `ioQueue.sync` and
    /// JSON-decode each owed record on the main actor before the first frame
    /// of the turn could draw. Everything here was already decoded once — by
    /// the launch scan or by the write that produced the record — so keeping
    /// the few fields the relay line needs makes that read free.
    private var unrelayedBySession: [String: [UUID: RelayOwed]] = [:]
    private var relayIndexBuilt = false
    /// Runs that became relayed while the initial off-lock scan was reading
    /// them. Publishing the scan cannot resurrect one: `markRelayed` lands
    /// from the relay path, which is not on the store's IO queue.
    private var relaySettledDuringBuild: Set<UUID> = []

    /// Posted on the main queue after a record is written or deleted.
    ///
    /// The inspector reloads on `SubagentManager` changes, and a store-only
    /// mutation has none: a coordinator-path apply on a restored run, a relay
    /// flag, retention, a conversation delete. The pane then kept drawing the
    /// pre-apply record (stale APPLY / UNREAD markers) until something else
    /// published. One name, posted at the two places a record lands or leaves.
    static let recordsDidChangeNotification = Notification.Name("dynamoe.agentRunStoreDidChange")

    init(
        rootURL: URL = AgentRunStore.defaultRootURL,
        fileManager: FileManager = .default
    ) {
        self.rootURL = rootURL
        self.fileManager = fileManager
        ioQueue.setSpecific(key: ioQueueMarker, value: Self.ioQueueMarkerValue)
    }

    /// Serializes `work` on the store's IO queue, or runs it inline when the
    /// caller is ALREADY on that queue. Every synchronous entry point goes
    /// through this: libdispatch aborts the process when a serial queue is
    /// `sync`-ed from within itself, and one such re-entrant call shipped.
    private func onQueue<T>(_ work: () -> T) -> T {
        if DispatchQueue.getSpecific(key: ioQueueMarker) != nil {
            return work()
        }
        return ioQueue.sync(execute: work)
    }

    static var defaultRootURL: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support", isDirectory: true)
        return base
            .appendingPathComponent("DynaMoE", isDirectory: true)
            .appendingPathComponent("agent-runs", isDirectory: true)
    }

    // MARK: - Paths

    func directory(for sessionId: UUID?) -> URL {
        rootURL.appendingPathComponent(
            sessionId?.uuidString ?? Self.unscopedSessionDirectory,
            isDirectory: true
        )
    }

    func fileURL(runId: UUID, sessionId: UUID?) -> URL {
        directory(for: sessionId).appendingPathComponent("\(runId.uuidString).json", isDirectory: false)
    }

    // MARK: - Writing

    /// Queues a write. The caller never waits: a run's bookkeeping must not
    /// stall the execution that produced it.
    func save(_ record: AgentRunRecord) {
        let url = fileURL(runId: record.id, sessionId: record.parentSessionId)
        // Bound on the store's queue, not the caller's. `snapshotRecord` runs
        // on the main actor, and truncating a transcript (string slicing and
        // allocation over every entry) there charged the UI for work that is
        // only needed at write time.
        ioQueue.async { [self] in
            _ = writeNow(Self.bounded(record), to: url)
        }
    }

    /// Durable async write: suspends until the bounded record has been fsynced
    /// and atomically renamed on `ioQueue` without blocking the caller's actor.
    @discardableResult
    func saveAsync(_ record: AgentRunRecord) async -> Bool {
        let url = fileURL(runId: record.id, sessionId: record.parentSessionId)
        return await withCheckedContinuation { continuation in
            ioQueue.async { [self] in
                let ok = writeNow(Self.bounded(record), to: url) != nil
                continuation.resume(returning: ok)
            }
        }
    }

    /// Synchronous write, used by tests and by the app's termination path where
    /// losing the last run is the one outcome worth pausing for. Safe to call
    /// from the store's own queue: it runs inline there instead of
    /// `ioQueue.sync`-ing the queue it is already executing on.
    @discardableResult
    func saveImmediately(_ record: AgentRunRecord) -> Bool {
        let url = fileURL(runId: record.id, sessionId: record.parentSessionId)
        let bounded = Self.bounded(record)
        return onQueue { [self] in
            writeNow(bounded, to: url) != nil
        }
    }

    /// Blocks until every queued write has landed. Tests use it; so does the
    /// terminate handler before it gives the process back.
    func flush() {
        onQueue {}
    }

    /// Reads the CURRENT record from disk, applies the mutation and writes it
    /// back — all on the store's IO queue, so a caller that loaded a record
    /// seconds ago cannot revert fields other writers changed in between. The
    /// apply path used to restore its stale copy and clobber a
    /// `summaryRelayed` write landing mid-apply, which re-injected an already
    /// relayed report at the next send.
    ///
    /// Returns the record as it stands after the mutation, or nil when no
    /// decodable record exists OR the write was refused (a tombstoned session,
    /// a full disk). Reporting success for a refused write let callers treat
    /// the change as landed when it never reached disk.
    ///
    /// The file is located by id, not assumed to be under `sessionId`: a
    /// conversation delete RE-SCOPES an unapplied isolated run to the unscoped
    /// bucket, and a caller still holding the old session id used to mutate a
    /// path the tombstone refused — losing the apply's `appliedAt` forever.
    @discardableResult
    func mutate(runId: UUID, sessionId: UUID?, _ change: (inout AgentRunRecord) -> Void) -> AgentRunRecord? {
        return onQueue { [self] in
            mutateOnQueue(runId: runId, sessionId: sessionId, change)
        }
    }

    /// The same mutation without blocking the caller's actor.
    ///
    /// The apply path runs on the main actor and needs the written record back
    /// before it can continue. `mutate` reaches that answer through
    /// `ioQueue.sync`, which parks the UI for a decode, a full encode, an
    /// fsync and a rename. Awaiting the same work keeps the ordering (the IO
    /// queue is serial) without holding the main thread.
    @discardableResult
    func mutateAsync(
        runId: UUID,
        sessionId: UUID?,
        _ change: @escaping @Sendable (inout AgentRunRecord) -> Void
    ) async -> AgentRunRecord? {
        await withCheckedContinuation { continuation in
            ioQueue.async { [self] in
                continuation.resume(
                    returning: mutateOnQueue(runId: runId, sessionId: sessionId, change)
                )
            }
        }
    }

    /// Caller is on the IO queue. Locates the record the way `mutate` documents
    /// and answers the bounded record it wrote, or nil when it could not.
    private func mutateOnQueue(
        runId: UUID,
        sessionId: UUID?,
        _ change: (inout AgentRunRecord) -> Void
    ) -> AgentRunRecord? {
        let preferred = fileURL(runId: runId, sessionId: sessionId)
        let url = existingRecordURL(runId: runId, preferredSession: sessionId) ?? preferred
        guard var current = decodeRecord(at: url) else { return nil }
        change(&current)
        let bounded = Self.bounded(current)
        // `writeNow` may have redirected a tombstoned session's write to the
        // unscoped survivor, rewriting `parentSessionId` and `summaryRelayed`
        // on the way. Answer what was WRITTEN, not what was asked for, or a
        // caller's next persistRecord puts the stale fields back -- and read
        // it from the URL the write reports, never from a path re-derived
        // here: a stale twin left by a crash between write-new and remove-old
        // would decode as the survivor and clobber the real copy.
        guard let writtenURL = writeNow(bounded, to: url) else { return nil }
        return decodeRecord(at: writtenURL) ?? bounded
    }

    /// Marks a report delivered: the relay index learns it NOW, the durable
    /// write lands behind the queue.
    ///
    /// The fast path of `unrelayedRunIds` answers from the index without
    /// waiting for the IO queue, so a `mutateLater` that only wrote the field
    /// left one send's worth of window in which the same run was still listed
    /// as owed and its report was injected twice.
    func markRelayed(runId: UUID, sessionId: UUID?) {
        signatureLock.lock()
        removeRelayEverywhereLocked(runId: runId)
        if !relayIndexBuilt {
            // The initial scan runs without the lock. Remember the settled id
            // so publishing its (stale) disk snapshot cannot re-offer it.
            relaySettledDuringBuild.insert(runId)
        }
        signatureLock.unlock()
        mutateLater(runId: runId, sessionId: sessionId) { current in
            current.summaryRelayed = true
        }
    }

    /// Applies a mutation on the store's IO queue WITHOUT waiting for it.
    ///
    /// For a caller that updates a field nobody reads back synchronously.
    /// Marking a report delivered is the case: the blocking `mutate` was an
    /// `ioQueue.sync` plus a durable `fsync` per record on the main actor,
    /// paid before the next frame could draw.
    func mutateLater(
        runId: UUID,
        sessionId: UUID?,
        _ change: @escaping @Sendable (inout AgentRunRecord) -> Void
    ) {
        ioQueue.async { [self] in
            let preferred = fileURL(runId: runId, sessionId: sessionId)
            let url = existingRecordURL(runId: runId, preferredSession: sessionId) ?? preferred
            guard var current = decodeRecord(at: url) else { return }
            change(&current)
            let bounded = Self.bounded(current)
            _ = writeNow(bounded, to: url)
        }
    }

    /// Whether ANY bucket still holds a file for this run, decodable or not.
    ///
    /// The launch sweep needs this distinction: `loadAny` returns nil for a
    /// corrupt or newer-schema record, and the record is the only thing that
    /// says a worktree belongs to unapplied work. Treating "cannot decode" as
    /// "no record" handed the tree to the 14-day clock.
    func hasRecordFile(runId: UUID) -> Bool {
        onQueue {
            let name = "\(runId.uuidString).json"
            guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
                return false
            }
            for directory in directories {
                let candidate = rootURL
                    .appendingPathComponent(directory, isDirectory: true)
                    .appendingPathComponent(name, isDirectory: false)
                if fileManager.fileExists(atPath: candidate.path) { return true }
            }
            return false
        }
    }

    /// The record's actual file when the preferred bucket no longer holds it.
    ///
    /// A conversation delete re-scopes a run by writing the new copy BEFORE
    /// removing the old one, so a crash between the two leaves both. Choosing
    /// the preferred bucket here while `loadAny` chose the NEWEST made the two
    /// disagree: the next save wrote the stale copy, `prune`/`delete` removed
    /// the other, and the tombstone then refused the survivor — a record no
    /// read could repair. A write must land on the copy a read returns, so this
    /// picks the newest too, with the preferred bucket winning a tie.
    private func existingRecordURL(runId: UUID, preferredSession: UUID?) -> URL? {
        let preferred = fileURL(runId: runId, sessionId: preferredSession)
        let name = "\(runId.uuidString).json"
        guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
            return fileManager.fileExists(atPath: preferred.path) ? preferred : nil
        }
        var best: (date: Date, url: URL)?
        for directory in directories {
            let candidate = rootURL
                .appendingPathComponent(directory, isDirectory: true)
                .appendingPathComponent(name, isDirectory: false)
            guard fileManager.fileExists(atPath: candidate.path) else { continue }
            let modified = (try? candidate.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate ?? .distantPast
            let isPreferred = candidate.path == preferred.path
            if let current = best {
                if modified > current.date || (modified == current.date && isPreferred) {
                    best = (modified, candidate)
                }
            } else {
                best = (modified, candidate)
            }
        }
        return best?.url
    }

    private func writeNow(_ record: AgentRunRecord, to url: URL) -> URL? {
        signatureLock.lock()
        let runDeleted = deletedRunIds.contains(record.id)
        let sessionDeleted = record.parentSessionId.map { deletedSessionIds.contains($0) } ?? false
        signatureLock.unlock()
        if runDeleted { return nil }

        var record = record
        var url = url
        if sessionDeleted {
            // A conversation delete rescues worktree-holding runs into the
            // unscoped bucket, while the live `SubagentInstance` still carries
            // its immutable `parentSessionId`. If the run was rescued, redirect
            // its post-Stop partial report/spend write to the unscoped survivor
            // instead of dropping it.
            let unscopedURL = fileURL(runId: record.id, sessionId: nil)
            guard fileManager.fileExists(atPath: unscopedURL.path) else {
                return nil
            }
            record.parentSessionId = nil
            record.summaryRelayed = true
            url = unscopedURL
        }

        let directory = url.deletingLastPathComponent()
        do {
            try fileManager.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch {
            DiagLog.warning("subagent.store", "could not create \(directory.lastPathComponent): \(error.localizedDescription)")
            return nil
        }
        let data: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            // A non-finite Double (NaN/inf cost or elapsed time) is not valid
            // JSON and the default strategy THROWS on it, which would make this
            // run's record permanently unwritable: every later save of the same
            // run fails the same way, and the run vanishes from the inspector.
            // Encoding it as a string keeps the record readable and the loss
            // visible rather than silent.
            encoder.nonConformingFloatEncodingStrategy = .convertToString(
                positiveInfinity: "Infinity",
                negativeInfinity: "-Infinity",
                nan: "NaN"
            )
            data = try encoder.encode(record)
        } catch {
            DiagLog.warning("subagent.store", "failed to encode run \(record.id): \(error.localizedDescription)")
            return nil
        }
        let signature = SHA256.hash(data: data)
        let key = url.path
        signatureLock.lock()
        let previous = writtenSignatures[key]
        signatureLock.unlock()
        var isDirectory: ObjCBool = false
        if previous == signature,
           fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory),
           !isDirectory.boolValue {
            // Re-assert owner-only permissions even when bytes are unchanged so
            // a 0644 record from an older build is still repaired.
            try? fileManager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            try? fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
            noteRelayMembership(record)
            return url
        }
        do {
            // A run's record carries the task, the conversation excerpt,
            // thinking and tool output. Application Support is user-readable by
            // default, which is the wrong floor for that content: the helper
            // creates the file 0600 from its first byte (a plain `.atomic`
            // write creates it 0644 and chmods afterwards, a window in which
            // the record is world-readable) and fsyncs before the rename, so a
            // crash cannot leave a truncated record either.
            try Self.writeOwnerOnlyAtomically(data, to: url, fault: currentWriteFault())
            try? fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
            signatureLock.lock()
            writtenSignatures[key] = signature
            signatureLock.unlock()
            noteRelayMembership(record)
            postRecordsDidChange()
            return url
        } catch {
            DiagLog.warning("subagent.store", "failed to write run \(record.id): \(error.localizedDescription)")
            return nil
        }
    }

    /// A failure a test can inject into the durable write, so the recovery
    /// paths (a prior record surviving, a retry succeeding, the digest cache
    /// refusing to skip) can be exercised without a full disk.
    ///
    /// Only the SEAM below is DEBUG-only: a shipped build has no caller for it,
    /// and a mutable process-global that can make durable writes fail is not
    /// something to carry into Release. The type stays in both so the write
    /// helper's signature does not have to be conditional.
    nonisolated enum StoreWriteFault: Sendable, Equatable {
        case write
        case fsync
        case rename
        /// The rename landed but flushing its DIRECTORY entry failed. Unlike
        /// the three above this must NOT be reported as a failed write: the
        /// record is in place, and callers that treat the answer as "nothing
        /// happened" (a conversation-delete rescue, an apply stamp) would undo
        /// or forget work that is already durable.
        case directoryFsync
    }

#if DEBUG
    private let faultLock = NSLock()
    nonisolated(unsafe) private var injectedWriteFault: (@Sendable () -> StoreWriteFault?)?

    /// Test-only. `nil` clears the injection.
    func injectWriteFaultForTesting(_ provider: (@Sendable () -> StoreWriteFault?)?) {
        faultLock.lock()
        injectedWriteFault = provider
        faultLock.unlock()
    }

    private func currentWriteFault() -> StoreWriteFault? {
        faultLock.lock()
        defer { faultLock.unlock() }
        return injectedWriteFault?()
    }
#else
    /// No injection point exists in a shipped build, so the durable write is
    /// never asked to fail on purpose.
    private func currentWriteFault() -> StoreWriteFault? { nil }
#endif

    /// Callers run on the IO queue, so the post hops to the main queue where
    /// the observers (the inspector, the inline run card) live.
    private func postRecordsDidChange() {
        DispatchQueue.main.async {
            NotificationCenter.default.post(name: Self.recordsDidChangeNotification, object: nil)
        }
    }

    /// Atomic, owner-only, durable write. The temp file is created 0600 and
    /// fsynced before the rename, so the record is never world-readable in
    /// flight and never truncated on disk after the call returns.
    private nonisolated static func writeOwnerOnlyAtomically(
        _ data: Data,
        to url: URL,
        fault: StoreWriteFault? = nil
    ) throws {
        let temporary = url.deletingLastPathComponent()
            .appendingPathComponent(".\(url.lastPathComponent).new-\(UUID().uuidString)", isDirectory: false)
        if fault == .write {
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(EIO),
                userInfo: [NSFilePathErrorKey: temporary.path]
            )
        }
        let descriptor = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard descriptor >= 0 else {
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(errno),
                userInfo: [NSFilePathErrorKey: temporary.path]
            )
        }
        var writeErrno: Int32 = 0
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            var offset = 0
            while offset < raw.count {
                let written = write(descriptor, base + offset, raw.count - offset)
                if written > 0 {
                    offset += written
                    continue
                }
                // `write` returning -1 with EINTR wrote NOTHING and is not an
                // error: a signal (a timer, a cancellation) interrupted the
                // call before any byte moved. Treating it as fatal failed a
                // durable save at random under load, so retry it.
                if written < 0, errno == EINTR { continue }
                // A zero return on a blocking descriptor is not progress:
                // nothing was written and the loop would spin. It used to
                // break WITHOUT an error, so a "successful" write could leave
                // a truncated record behind. errno may read 0 here; any
                // zero-byte return is an I/O error by definition.
                writeErrno = errno != 0 ? errno : EIO
                break
            }
        }
        // Both of these are part of the durability claim above, not cleanup:
        // `fsync` reports ENOSPC/IO errors precisely because the data is not
        // on disk yet, and `close` can be the call that surfaces a deferred
        // write error. Ignoring them renamed an unflushed temp file over the
        // previous good record and cached its digest, so the next save of the
        // same bytes was skipped.
        let syncResult = fsync(descriptor)
        let syncErrno = syncResult == 0 ? 0 : errno
        let closeResult = close(descriptor)
        let closeErrno = closeResult == 0 ? 0 : errno
        let durabilityErrno: Int32 = fault == .fsync ? EIO
            : (writeErrno != 0 ? writeErrno
                : (syncErrno != 0 ? syncErrno : closeErrno))
        if durabilityErrno != 0 {
            try? FileManager.default.removeItem(at: temporary)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(durabilityErrno),
                userInfo: [NSFilePathErrorKey: temporary.path]
            )
        }
        if fault == .rename {
            try? FileManager.default.removeItem(at: temporary)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(EIO),
                userInfo: [NSFilePathErrorKey: url.path]
            )
        }
        do {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: temporary)
            // `replaceItemAt` preserves the DESTINATION's metadata, so a record
            // first written by an older build at 0644 would keep that mode
            // through every rewrite. Re-assert the owner-only mode here; the
            // directory is 0700, which is why this is a hardening step rather
            // than a live exposure.
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o600],
                ofItemAtPath: url.path
            )
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
        // The rename is not durable until the DIRECTORY is flushed: a power
        // loss can lose a rename that was reported as a successful write. That
        // is a durability warning, NOT a failed write: the bytes are already in
        // place, so reporting failure here made `deleteSession` treat a
        // completed rescue as undone (and keep the conversation's files) and
        // `markApplied` claim a record update failed after it had landed.
        do {
            if fault == .directoryFsync {
                throw NSError(
                    domain: NSPOSIXErrorDomain,
                    code: Int(EIO),
                    userInfo: [NSFilePathErrorKey: url.deletingLastPathComponent().path]
                )
            }
            try Self.fsyncDirectory(url.deletingLastPathComponent())
        } catch {
            DiagLog.warning(
                "agentRunStore.write",
                "the record is in place but its directory entry was not flushed: \(error.localizedDescription)"
            )
        }
    }

    /// Flushes a directory entry so a completed rename survives a crash.
    private static func fsyncDirectory(_ directory: URL) throws {
        let descriptor = open(directory.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(errno),
                userInfo: [NSFilePathErrorKey: directory.path]
            )
        }
        let result = fsync(descriptor)
        let syncErrno = result == 0 ? 0 : errno
        _ = close(descriptor)
        guard syncErrno == 0 else {
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(syncErrno),
                userInfo: [NSFilePathErrorKey: directory.path]
            )
        }
    }

    // MARK: - Unrelayed index

    /// How many records the relay still owes one conversation. Cheap after the
    /// first call: the index is built once and maintained by this store.
    func unrelayedRunIds(sessionId: UUID?) -> Set<UUID> {
        Set(owedRelays(sessionId: sessionId).map(\.runId))
    }

    /// The reports the relay still owes one conversation, with the text it will
    /// inject — answered from the index, so a caller on the send path pays no
    /// disk read and no JSON decode. See `unrelayedBySession`.
    func owedRelays(sessionId: UUID?) -> [RelayOwed] {
        let owed: [UUID: RelayOwed]
        // Steady state: the launch prewarm has finished, so answering is one
        // lock and a dictionary lookup. Before that, a caller on the MAIN
        // THREAD is answered from what the index has learned so far and the
        // scan is started in the background: this is called while a send is
        // being prepared, and a few hundred JSON decodes there blocked the
        // first frame. A record missed on this one send is still unrelayed, so
        // the next send injects it — the report is never dropped, only
        // delayed.
        signatureLock.lock()
        if relayIndexBuilt {
            owed = unrelayedBySession[Self.relayBucket(sessionId)] ?? [:]
            signatureLock.unlock()
        } else {
            signatureLock.unlock()
            if Thread.isMainThread {
                prepareRelayIndex()
                signatureLock.lock()
                owed = unrelayedBySession[Self.relayBucket(sessionId)] ?? [:]
                signatureLock.unlock()
            } else {
                owed = onQueue { [self] in
                    buildRelayIndexIfNeeded()
                    signatureLock.lock()
                    defer { signatureLock.unlock() }
                    return unrelayedBySession[Self.relayBucket(sessionId)] ?? [:]
                }
            }
        }
        // Oldest first: the relay line is injected into a turn, and a report
        // that arrived earlier should read earlier. Sorted by id on a tie so
        // two runs finished in the same instant are still deterministic.
        return owed.values.sorted {
            $0.timestamp == $1.timestamp
                ? $0.runId.uuidString < $1.runId.uuidString
                : $0.timestamp < $1.timestamp
        }
    }

    /// Builds the index OFF the caller's thread. The scan decodes every record
    /// in the store; it used to run synchronously wherever the caller happened
    /// to be, so a first send's lookup could pay the whole scan on the main
    /// thread before the first prompt rendered. The IO queue is the write
    /// path's own queue, so a save landing mid-scan waits for it rather than
    /// being missed by the scan's snapshot.
    func prepareRelayIndex() {
        ioQueue.async { [self] in
            buildRelayIndexIfNeeded()
        }
    }

    private static func relayBucket(_ sessionId: UUID?) -> String {
        sessionId?.uuidString ?? unscopedSessionDirectory
    }

    /// Scans the store and publishes what it found, in two phases.
    ///
    /// The decode used to happen while holding `signatureLock`, so every
    /// writer — and a first send's caller — waited behind a few hundred JSON
    /// decodes. The scan now runs with no lock; only the merge at the end
    /// takes it. A run relayed during the scan is remembered in
    /// `relaySettledDuringBuild` so publishing cannot resurrect it.
    ///
    /// Runs on the IO queue (`prepareRelayIndex` / `unrelayedRunIds`), so
    /// saves and deletes cannot interleave with the scan.
    private func buildRelayIndexIfNeeded() {
        signatureLock.lock()
        let alreadyBuilt = relayIndexBuilt
        signatureLock.unlock()
        guard !alreadyBuilt else { return }
        let candidates = scanRelayCandidates()
        signatureLock.lock()
        publishRelayIndexLocked(candidates)
        signatureLock.unlock()
    }

    /// Every terminal, unrelayed record on disk, grouped by session bucket.
    /// No lock is held while this reads.
    private func scanRelayCandidates() -> [String: [UUID: RelayOwed]] {
        var found: [String: [UUID: RelayOwed]] = [:]
        guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else { return found }
        for name in directories {
            let directory = rootURL.appendingPathComponent(name, isDirectory: true)
            var isDirectory: ObjCBool = false
            guard fileManager.fileExists(atPath: directory.path, isDirectory: &isDirectory),
                  isDirectory.boolValue,
                  let files = try? fileManager.contentsOfDirectory(atPath: directory.path) else { continue }
            for file in files where file.hasSuffix(".json") {
                guard let data = try? Data(contentsOf: directory.appendingPathComponent(file)),
                      let record = try? JSONDecoder().decode(AgentRunRecord.self, from: data),
                      record.schemaVersion <= AgentRunRecord.currentSchemaVersion,
                      let owed = record.relayOwed else { continue }
                found[Self.relayBucket(record.parentSessionId), default: [:]][record.id] = owed
            }
        }
        return found
    }

    private func publishRelayIndexLocked(_ candidates: [String: [UUID: RelayOwed]]) {
        guard !relayIndexBuilt else { return }
        for (bucket, owed) in candidates {
            for (id, entry) in owed where !relaySettledDuringBuild.contains(id) {
                unrelayedBySession[bucket, default: [:]][id] = entry
            }
        }
        relaySettledDuringBuild.removeAll()
        relayIndexBuilt = true
    }

    private func addRelayLocked(_ record: AgentRunRecord) {
        let bucket = Self.relayBucket(record.parentSessionId)
        if let owed = record.relayOwed {
            unrelayedBySession[bucket, default: [:]][record.id] = owed
        } else {
            unrelayedBySession[bucket]?[record.id] = nil
        }
    }

    private func removeRelayLocked(runId: UUID, sessionId: UUID?) {
        let bucket = Self.relayBucket(sessionId)
        unrelayedBySession[bucket]?.removeValue(forKey: runId)
        if unrelayedBySession[bucket]?.isEmpty == true {
            unrelayedBySession.removeValue(forKey: bucket)
        }
    }

    /// Drops a run from every bucket. A conversation delete can re-scope a
    /// record between a caller reading its bucket and marking it relayed, and
    /// a removal keyed on the old bucket then left the id in the index forever
    /// (a duplicate report on every later send).
    private func removeRelayEverywhereLocked(runId: UUID) {
        for bucket in Array(unrelayedBySession.keys) {
            unrelayedBySession[bucket]?.removeValue(forKey: runId)
            if unrelayedBySession[bucket]?.isEmpty == true {
                unrelayedBySession.removeValue(forKey: bucket)
            }
        }
    }

    /// A save or a delete changes what the relay owes. Called from the write
    /// queue; the index is additive until built, so a save that lands before
    /// the scan cannot be lost by it.
    ///
    /// Membership is `relaySummaryText != nil`, not "terminal and unrelayed":
    /// a cancelled run that never wrote a partial has nothing to deliver, and
    /// keeping it here made every later send decode it forever (and showed it
    /// as UNREAD in the inspector). A partial that lands later re-adds it on
    /// its own save.
    private func noteRelayMembership(_ record: AgentRunRecord) {
        signatureLock.lock()
        defer { signatureLock.unlock() }
        if record.relaySummaryText != nil {
            addRelayLocked(record)
        } else {
            removeRelayLocked(runId: record.id, sessionId: record.parentSessionId)
        }
    }

    // MARK: - Reading

    /// Every run of one conversation, newest first. Unknown newer schema
    /// versions are ignored rather than decoded lossily: a build that writes a
    /// field this one would drop on its next write must not be rewritten.
    ///
    /// Ordered behind pending writes and deletes on the store's IO queue. A
    /// caller that clears and then reloads therefore cannot read the store
    /// before the deletions it just asked for have landed.
    func load(sessionId: UUID?) -> [AgentRunRecord] {
        onQueue { [self] in
            let directory = directory(for: sessionId)
            guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
                return []
            }
            var records: [AgentRunRecord] = []
            for name in names where name.hasSuffix(".json") {
                guard let record = decodeRecord(at: directory.appendingPathComponent(name)) else { continue }
                records.append(record)
            }
            return records.sorted { Self.sortDate($0) > Self.sortDate($1) }
        }
    }

    func load(runId: UUID, sessionId: UUID?) -> AgentRunRecord? {
        onQueue { [self] in
            decodeRecord(at: fileURL(runId: runId, sessionId: sessionId))
        }
    }

    /// Several runs by id, in ONE hop onto the IO queue.
    ///
    /// The per-id form is an `ioQueue.sync` each, so a caller that reads a set
    /// of owed relay ids pays a queue round trip per id — on the send path,
    /// where the main actor is waiting. Ids that no longer resolve are simply
    /// absent from the result.
    func load(runIds: [UUID], sessionId: UUID?) -> [UUID: AgentRunRecord] {
        guard !runIds.isEmpty else { return [:] }
        return onQueue { [self] in
            var found: [UUID: AgentRunRecord] = [:]
            for id in runIds {
                if let record = decodeRecord(at: fileURL(runId: id, sessionId: sessionId)) {
                    found[id] = record
                }
            }
            return found
        }
    }

    /// Finds one run without decoding the whole store. The transcript card
    /// knows a run id but not which conversation directory holds it, and a
    /// session with hundreds of finished runs should not be re-parsed to draw
    /// one card.
    func loadAny(runId: UUID) -> AgentRunRecord? {
        onQueue { [self] in
            let name = "\(runId.uuidString).json"
            guard let direct = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
                return nil
            }
            // A conversation delete re-scopes a run by writing the new copy
            // before removing the old one, so a crash between the two leaves
            // BOTH files. Returning whichever directory the listing named
            // first was a coin flip; the newer file is the copy that carries
            // the re-scope (and any write after it).
            var newest: (date: Date, record: AgentRunRecord)?
            for directoryName in direct {
                let candidate = rootURL
                    .appendingPathComponent(directoryName, isDirectory: true)
                    .appendingPathComponent(name, isDirectory: false)
                guard fileManager.fileExists(atPath: candidate.path),
                      let record = decodeRecord(at: candidate) else { continue }
                let modified = (try? candidate.resourceValues(forKeys: [.contentModificationDateKey]))?
                    .contentModificationDate ?? .distantPast
                if newest == nil || modified > newest!.date {
                    newest = (modified, record)
                }
            }
            return newest?.record
        }
    }

    /// Every run across every conversation. Retention and the app's launch
    /// sweep read this; the inspector reads one session.
    func loadAll() -> [AgentRunRecord] {
        onQueue { [self] in
            guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
                return []
            }
            // Decoded here rather than through `load(sessionId:)` because the
            // dedup below needs each file's MODIFICATION DATE, which those
            // readers discard. Both spellings of a directory (a conversation id,
            // and the unscoped bucket's name) hold plain `*.json` records, so
            // one loop covers them.
            var entries: [(modified: Date, record: AgentRunRecord)] = []
            for name in directories {
                var isDirectory: ObjCBool = false
                let path = rootURL.appendingPathComponent(name).path
                guard fileManager.fileExists(atPath: path, isDirectory: &isDirectory),
                      isDirectory.boolValue else { continue }
                let directory = rootURL.appendingPathComponent(name, isDirectory: true)
                guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
                    continue
                }
                for file in names where file.hasSuffix(".json") {
                    let candidate = directory.appendingPathComponent(file)
                    guard let record = decodeRecord(at: candidate) else { continue }
                    let modified = (try? candidate.resourceValues(forKeys: [.contentModificationDateKey]))?
                        .contentModificationDate ?? .distantPast
                    entries.append((modified, record))
                }
            }
            // A conversation delete rescues a run into the unscoped bucket
            // before removing the scoped copy, so a crash in between leaves the
            // SAME run id in two directories. Returning both made the launch
            // sweep rewrite (and re-freshen) the stale copy, retention count it
            // twice, and the inspector show whichever it read last. One record
            // per run id, keeping the newest — the rescued copy carries the
            // later write, and a genuinely newer scoped one wins on its own.
            //
            // "Newest" is the FILE's modification date, the rule `loadAny` and
            // `existingRecordURL` already use. It used to be `sortDate`
            // (`completedAt ?? startedAt ?? createdAt`), which cannot separate
            // the crash this dedup exists for: a rescue of an already-terminal
            // run rewrites only `parentSessionId`/`summaryRelayed`, so both
            // files carry a BIT-IDENTICAL `completedAt` and the winner fell
            // back to directory iteration order. `sortDate` survives as the
            // tie-break for the one case an mtime cannot order (two copies
            // written in the same instant), where it is as good as anything.
            var newestByRun: [UUID: (modified: Date, record: AgentRunRecord)] = [:]
            for entry in entries {
                if let existing = newestByRun[entry.record.id],
                   existing.modified > entry.modified
                    || (existing.modified == entry.modified
                        && Self.sortDate(existing.record) >= Self.sortDate(entry.record)) {
                    continue
                }
                newestByRun[entry.record.id] = entry
            }
            return newestByRun.values
                .map(\.record)
                .sorted { Self.sortDate($0) > Self.sortDate($1) }
        }
    }

    /// Whether this install has ever stored a run.
    ///
    /// The subagent switch's upgrade migration asks this once at launch, so it
    /// stops at the first record instead of decoding anything: the store keeps
    /// one level of session directories holding plain `*.json` files, and a
    /// yes/no question must not read a transcript to answer. An absent or
    /// unreadable root means no run was ever stored, which is the answer that
    /// leaves a fresh install's switch alone.
    func hasStoredRuns() -> Bool {
        onQueue { [self] in
            guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
                return false
            }
            for name in directories {
                let directory = rootURL.appendingPathComponent(name, isDirectory: true)
                guard let files = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
                    continue
                }
                if files.contains(where: { $0.hasSuffix(".json") }) { return true }
            }
            return false
        }
    }

    /// Marks runs a previous process left mid-flight as failed.
    ///
    /// A record is written `.running` before the work starts and only reaches
    /// a terminal status when the run finishes, so a crash or a force-quit
    /// leaves a record the inspector lists as ACTIVE with no live instance to
    /// Stop and no way to clear it. Nothing can be in flight before the
    /// manager that owns runs exists, so at launch every non-terminal record
    /// older than `graceSeconds` is an orphan; it is rewritten as `.failed`
    /// rather than left claiming to be working. The sweep is ASYNC, though:
    /// a run the operator spawned while this scan was still walking the store
    /// is live, and `isLive` is what keeps it from being rewritten as failed
    /// underneath its own working instance.
    @discardableResult
    func reconcileInterruptedRuns(
        now: Date = Date(),
        graceSeconds: TimeInterval = 60,
        isLive: (UUID) -> Bool = { _ in false }
    ) -> [UUID] {
        var reconciled: [UUID] = []
        for var record in loadAll() where !record.status.isTerminal {
            if isLive(record.id) { continue }
            let started = record.startedAt ?? record.createdAt
            guard now.timeIntervalSince(started) >= graceSeconds else { continue }
            record.status = .failed
            record.completedAt = record.completedAt ?? now
            if record.error == nil {
                record.error = "The app quit before this run finished. Its last recorded state is kept below."
            }
            // Only a record actually written is reconciled: a failed write
            // leaves it non-terminal on disk, and reporting it repaired sends
            // the coordinator looking for a run that is still "live".
            guard saveImmediately(record) else { continue }
            reconciled.append(record.id)
        }
        return reconciled
    }

    /// A directory whose name is not a UUID still belongs to some run (an
    /// unscoped bucket, or a session deleted while its runs were not). `loadAll`
    /// reads it with every other bucket so retention can prune it; it is never
    /// attributed to a conversation.

    /// Reads one record, or nil when this build cannot use the file.
    ///
    /// A nil is NOT the same as "no such run", and the difference matters: a
    /// record written by an older schema stops decoding the moment a
    /// non-optional field is added, and every reader here (`load`, `loadAll`,
    /// `prune`, `reconcileInterruptedRuns`) treats nil as absence — so the run
    /// would vanish from the inspector, be reconciled never (it stays
    /// `.running` with no live instance to Stop) and be pruned never. The file
    /// is therefore reported rather than silently skipped, and is deliberately
    /// KEPT: it may be a record a newer build wrote, and deleting it would make
    /// a downgrade-then-upgrade cycle destroy history. Only the operator can
    /// decide to discard it, which they need to know it exists to do.
    private func decodeRecord(at url: URL) -> AgentRunRecord? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        // The version is read BEFORE the full decode: a newer build's record
        // that adds a required field or an enum case fails `decode` first, and
        // would be reported as corrupt when it is merely from the future.
        if let version = try? JSONDecoder().decode(SchemaEnvelope.self, from: data),
           version.schemaVersion > AgentRunRecord.currentSchemaVersion {
            // Written by a newer build: expected after a downgrade, and the
            // sweep already surfaces the count.
            return nil
        }
        guard let record = try? JSONDecoder().decode(AgentRunRecord.self, from: data) else {
            reportUnreadableRecord(url, why: "it does not decode")
            return nil
        }
        guard record.schemaVersion <= AgentRunRecord.currentSchemaVersion else { return nil }
        return record
    }

    /// The one field a reader can trust before knowing the record's shape.
    private struct SchemaEnvelope: Decodable {
        let schemaVersion: Int
    }

    /// Logs an unreadable record once per path per process.
    ///
    /// Once, because the readers are per-send (`load(runId:sessionId:)` runs on
    /// every send) and a warning per read would bury every other line.
    private func reportUnreadableRecord(_ url: URL, why: String) {
        // The set is process-wide, so it needs a lock of its own: `signatureLock`
        // is per INSTANCE, and two stores over one root (the shared one and a
        // test's) would race on a Set<String>.
        Self.reportedLock.lock()
        let isNew = Self.reportedUnreadableRecords.insert(url.path).inserted
        Self.reportedLock.unlock()
        guard isNew else { return }
        DiagLog.warning(
            "subagent.store",
            "A stored run record at \(url.lastPathComponent) is being kept but not shown: \(why). It is left on disk untouched."
        )
    }

    /// Paths already reported, so a per-send read logs once.
    nonisolated(unsafe) private static var reportedUnreadableRecords: Set<String> = []
    private static let reportedLock = NSLock()

    // MARK: - Deletion and retention

    func delete(runId: UUID, sessionId: UUID?) {
        ioQueue.async { [self] in
            deleteLocked(runId: runId, sessionId: sessionId)
        }
    }

    /// Every bucket that holds a file for this run, decodable or not.
    ///
    /// A conversation delete re-scopes a rescued run by writing the new copy
    /// BEFORE removing the old one, so a crash between the two leaves the same
    /// run in two buckets. Deleting only the newest copy then tombstoned the id
    /// and left the stale one on disk; the tombstone is in memory, so after a
    /// relaunch the stale record resurfaced — retention-exempt whenever it
    /// still claimed worktree work, even after the operator had discarded the
    /// tree. A delete has to remove the record, not one copy of it.
    private func recordFileURLs(runId: UUID) -> [URL] {
        let name = "\(runId.uuidString).json"
        guard let directories = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
            let direct = fileURL(runId: runId, sessionId: nil)
            return fileManager.fileExists(atPath: direct.path) ? [direct] : []
        }
        var urls: [URL] = []
        for directory in directories {
            let candidate = rootURL
                .appendingPathComponent(directory, isDirectory: true)
                .appendingPathComponent(name, isDirectory: false)
            if fileManager.fileExists(atPath: candidate.path) {
                urls.append(candidate)
            }
        }
        return urls
    }

    /// Deletes a record and locates it the way `mutate` does, so a run
    /// re-scoped to the unscoped bucket is removed from where it actually
    /// lives rather than from a path the tombstone refuses to touch.
    private func deleteLocked(runId: UUID, sessionId: UUID?) {
        let preferred = fileURL(runId: runId, sessionId: sessionId)
        let candidates = recordFileURLs(runId: runId)
        let urls = candidates.isEmpty ? [preferred] : candidates
        // Tombstone AFTER the removals succeed. A tombstone written first is
        // never lifted, so a removal that failed (permissions, a locked file)
        // left a record on disk that every later write refused to update: an
        // immortal, invisible run. The queue is serial, so a save enqueued
        // after this still sees the tombstone before it writes.
        //
        // An ABSENT file is the one case that still deserves the tombstone:
        // the record was already gone, and a save captured before this delete
        // is queued behind it. Skipping the tombstone here let that save
        // recreate a run the operator had deleted.
        //
        // EVERY copy is attempted. Returning on the first failure left the
        // copies after it on disk with no tombstone and no `postRecordsDidChange`,
        // so the row the operator had just deleted stayed invisible to the UI
        // and immortal in the store.
        var removed: [URL] = []
        var removalFailed = false
        for url in urls {
            var isDirectory: ObjCBool = false
            guard fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory) else { continue }
            if (try? fileManager.removeItem(at: url)) != nil {
                removed.append(url)
            } else {
                removalFailed = true
            }
        }
        signatureLock.lock()
        for url in removed {
            writtenSignatures[url.path] = nil
        }
        // A survivor means the id is NOT dead: a tombstone would make every
        // later write refuse to touch it, hiding a record that is still there.
        // The copies that DID go stop being served from the signature cache,
        // and the UI hears about the change so the row reflects the truth.
        if !removalFailed {
            removeRelayEverywhereLocked(runId: runId)
        }
        signatureLock.unlock()
        guard !removalFailed else {
            postRecordsDidChange()
            return
        }
        noteDeletedRun(runId)
        SubagentNotifier.withdraw(runId: runId)
        postRecordsDidChange()
    }

    /// Deletes every record `clearable` accepts, scanning on the IO queue.
    ///
    /// The cleared-list decision used to be a synchronous load on the main
    /// actor, which decoded an entire conversation's history before the UI
    /// could redraw. The scan runs here instead, and the ordering is still
    /// deterministic: every delete is enqueued before a later `load` (which
    /// `sync`s this same queue) can run, so a reload immediately after a clear
    /// cannot refill the rows.
    func deleteClearableRecords(
        sessionId: UUID?,
        clearable: @escaping @Sendable (AgentRunRecord) -> Bool
    ) {
        ioQueue.async { [self] in
            let stored = load(sessionId: sessionId)
                + (sessionId == nil ? [] : load(sessionId: nil))
            for record in stored where clearable(record) {
                deleteLocked(runId: record.id, sessionId: record.parentSessionId)
            }
        }
    }

    /// Synchronous delete for an explicit per-run discard, where a list that
    /// refills from disk after the call would read as the button failing.
    func deleteImmediately(runId: UUID, sessionId: UUID?) {
        onQueue { [self] in
            deleteLocked(runId: runId, sessionId: sessionId)
        }
    }

    /// Deleting a conversation deletes the runs it spawned. §10 requires it;
    /// leaving them would keep a deleted conversation's work on disk forever.
    ///
    /// One deliberate exception: an UNAPPLIED isolated run's record is the only
    /// thing keeping its worktree out of the launch sweep —
    /// `pruneStaleWorktrees` protects a tree while a decodable record says
    /// unapplied — so deleting it would hand the run's only copy of its work to
    /// a 14-day clock the operator never sees, the same disposal `prune`
    /// refuses to make. Those records are RE-SCOPED to the unscoped bucket
    /// instead of deleted: they ride every inspector with their Apply and Clear
    /// buttons, `prune` keeps skipping them, and the sweep keeps protecting
    /// their trees until the operator lands or clears the work. Callers cancel
    /// the session's live runs first (§10's rule), so a non-terminal survivor
    /// is marked cancelled here rather than left claiming to work for a
    /// conversation that no longer exists, and `summaryRelayed` is set so the
    /// report relay never injects a deleted conversation's run into an
    /// unrelated one.
    func deleteSession(_ sessionId: UUID) {
        let url = directory(for: sessionId)
        ioQueue.async { [self] in
            var rescueFailed = false
            // A rescue earlier in this batch is a real disk mutation, so
            // listeners must be told even if a LATER one fails. Returning
            // silently left the inspector drawing rows this pass had already
            // moved or removed.
            var didMutate = false
            /// Removes every copy of one run except its unscoped survivor.
            func removeStaleCopies(of runId: UUID, keeping survivor: URL) {
                for stale in recordFileURLs(runId: runId) where stale.path != survivor.path {
                    try? fileManager.removeItem(at: stale)
                    didMutate = true
                    signatureLock.lock()
                    writtenSignatures[stale.path] = nil
                    signatureLock.unlock()
                }
            }
            let decoded = load(sessionId: sessionId)
            for var record in decoded where record.holdsWorktreeWork {
                if !record.status.isTerminal {
                    record.status = .cancelled
                    record.completedAt = record.completedAt ?? Date()
                    if record.error == nil {
                        record.error = "The conversation that owned this run was deleted while it was still working."
                    }
                }
                record.parentSessionId = nil
                record.summaryRelayed = true
                let original = fileURL(runId: record.id, sessionId: sessionId)
                // Write-new before remove-old: a crash between the two leaves a
                // duplicate the sweep still protects, while the reverse order
                // leaves the worktree unprotected. If the rescue write FAILS,
                // the original is the only record and must stay: removing it
                // would let the sweep dispose of work the operator never saw.
                // `saveImmediately` is safe from this thread because the store's
                // synchronous entry points run inline when the caller already
                // holds `ioQueue` (see `onQueue`); before that, this line
                // `sync`-ed the queue it was executing on and libdispatch
                // aborted the process.
                //
                // A survivor a PREVIOUS delete already wrote is left alone. It
                // is the current record — it may have been applied since —
                // and this session copy is the pre-delete snapshot, so
                // overwriting it reverted `appliedAt` and re-offered an apply
                // that had already landed.
                let survivor = fileURL(runId: record.id, sessionId: nil)
                if !fileManager.fileExists(atPath: survivor.path) {
                    guard saveImmediately(record) else {
                        // The rescue write failed, so the ORIGINAL is the only
                        // record. Removing the directory or tombstoning the
                        // session below would delete or hide it, which is
                        // exactly the disposal this branch exists to prevent:
                        // leave the whole conversation's files where they are.
                        rescueFailed = true
                        continue
                    }
                    didMutate = true
                }
                try? fileManager.removeItem(at: original)
                signatureLock.lock()
                writtenSignatures[original.path] = nil
                signatureLock.unlock()
                // A PREVIOUS delete that crashed between its two writes (or a
                // save that landed in the unscoped bucket) can leave another
                // copy of this run behind. The survivor is the current one;
                // every other file for this id is stale and must not outlive
                // the record it duplicates, or the next launch reads work the
                // operator just deleted.
                removeStaleCopies(of: record.id, keeping: survivor)
            }
            guard !rescueFailed else {
                if didMutate { postRecordsDidChange() }
                return
            }
            // A record this build cannot decode is kept, not deleted with the
            // conversation. `pruneStaleWorktrees` asks `hasRecordFile` before
            // disposing of a UUID-named worktree precisely because that file
            // may be a newer schema's record of unapplied work; removing its
            // directory here would hand the tree to the 14-day clock. Move it
            // to the unscoped bucket instead, where it still protects its tree.
            let decodableIds = Set(decoded.map(\.id))
            if let files = try? fileManager.contentsOfDirectory(
                at: url,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            ) {
                let destination = directory(for: nil)
                for file in files where file.pathExtension == "json" {
                    guard let runId = UUID(uuidString: file.deletingPathExtension().lastPathComponent),
                          !decodableIds.contains(runId) else { continue }
                    do {
                        try fileManager.createDirectory(
                            at: destination,
                            withIntermediateDirectories: true,
                            attributes: [.posixPermissions: 0o700]
                        )
                        try? fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: destination.path)
                        // Not a bare `moveItem`: a previous rescue (or a save
                        // that landed in the unscoped bucket) can already hold
                        // this name, and `moveItem` throws EEXIST — which
                        // aborted the loop partway and left `<sessionId>/` on
                        // disk after the UI had already deleted the
                        // conversation. The rescued copy is the current one,
                        // so an existing file of the same id is stale.
                        let target = destination.appendingPathComponent(file.lastPathComponent)
                        if fileManager.fileExists(atPath: target.path) {
                            try? fileManager.removeItem(at: target)
                        }
                        try fileManager.moveItem(at: file, to: target)
                        didMutate = true
                    } catch {
                        // Moving failed, so the file is still the only copy of
                        // whatever it says. Leave the whole directory alone.
                        rescueFailed = true
                        break
                    }
                }
            }
            guard !rescueFailed else {
                if didMutate { postRecordsDidChange() }
                return
            }
            // Removal BEFORE the tombstone, like `deleteLocked`: a tombstone
            // written first is never lifted, so a failed removal would leave a
            // directory every later write refuses to touch. A session that had
            // no directory is still tombstoned, so a save already in flight
            // cannot recreate it.
            if fileManager.fileExists(atPath: url.path) {
                guard (try? fileManager.removeItem(at: url)) != nil else {
                    if didMutate { postRecordsDidChange() }
                    return
                }
            }
            noteDeletedSession(sessionId)
            signatureLock.lock()
            for key in writtenSignatures.keys where key.hasPrefix(url.path) {
                writtenSignatures[key] = nil
            }
            unrelayedBySession.removeValue(forKey: Self.relayBucket(sessionId))
            signatureLock.unlock()
            // A delivered banner for a run whose conversation is gone is a tap
            // that lands on nothing (the inspector cannot show the run and the
            // selection pins an id with no row) — EXCEPT for the runs rescued
            // above. Those still hold worktree work and now live in the
            // unscoped bucket, so their banner is the one notice that a tree is
            // waiting for a keep-or-clear decision; withdrawing it was the only
            // signal that decision lost.
            for record in decoded where !record.holdsWorktreeWork {
                SubagentNotifier.withdraw(runId: record.id)
            }
            postRecordsDidChange()
        }
    }

    /// Caller holds no lock; both helpers take `signatureLock` themselves.
    private func noteDeletedRun(_ runId: UUID) {
        signatureLock.lock()
        defer { signatureLock.unlock() }
        guard deletedRunIds.insert(runId).inserted else { return }
        deletedRunOrder.append(runId)
        while deletedRunOrder.count > maximumTombstones {
            let oldest = deletedRunOrder.removeFirst()
            deletedRunIds.remove(oldest)
        }
    }

    private func noteDeletedSession(_ sessionId: UUID) {
        signatureLock.lock()
        defer { signatureLock.unlock() }
        guard deletedSessionIds.insert(sessionId).inserted else { return }
        deletedSessionOrder.append(sessionId)
        while deletedSessionOrder.count > maximumTombstones {
            let oldest = deletedSessionOrder.removeFirst()
            deletedSessionIds.remove(oldest)
        }
    }

    /// Keeps the newest `policy.keepNewest` runs or `policy.keepDays` of history,
    /// whichever is larger, and never prunes a run younger than
    /// `policy.minimumAgeHours`. Synchronous so the launch sweep can report what
    /// it removed and a test can ask the same question twice.
    @discardableResult
    func prune(now: Date = Date(), policy: RetentionPolicy = .standard) -> [UUID] {
        // The whole pass runs on the store's IO queue, ordered after every
        // write in flight. That ordering is what makes remove-then-tombstone
        // safe: no save can interleave between the two, and a save enqueued
        // after the pass sees the tombstone. Tombstoning first instead left a
        // failed removal as an immortal, invisible file that no later write
        // could update.
        onQueue { [self] in
            let all = loadAll()
            let sorted = all.sorted { Self.sortDate($0) > Self.sortDate($1) }
            let cutoff = now.addingTimeInterval(-policy.keepDays * 86_400)
            let youngestAllowed = now.addingTimeInterval(-policy.minimumAgeHours * 3_600)
            var removed: [UUID] = []
            for (index, record) in sorted.enumerated() {
                let date = Self.sortDate(record)
                if index < policy.keepNewest { continue }
                if date >= cutoff { continue }
                if date >= youngestAllowed { continue }
                // An old record can still be LIVE: the retention clock runs from a
                // run's start, and a long-running job (or a restored record waiting
                // on a slow operator approval) would otherwise be deleted underneath
                // its own instance, which then rewrites it anyway.
                guard record.status.isTerminal else { continue }
                // An isolated run's record is the only thing keeping its
                // WORKTREE alive: the launch sweep protects a tree while the
                // record says unapplied OR names kept ignored files, so
                // pruning the record first means the very next sweep deletes
                // the run's only copy of its work. Retention is for
                // conversation history; that work is the operator's to clear
                // or apply, never the clock's.
                if record.holdsWorktreeWork { continue }
                // Every bucket copy goes, for the same reason `deleteLocked`
                // removes them all: one copy surviving a tombstoned id is a
                // record no later write can repair and the next launch reads
                // as history the operator had pruned.
                let urls = recordFileURLs(runId: record.id)
                guard !urls.isEmpty else { continue }
                var removalFailed = false
                for url in urls {
                    var isDirectory: ObjCBool = false
                    guard fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory) else { continue }
                    guard (try? fileManager.removeItem(at: url)) != nil else {
                        removalFailed = true
                        break
                    }
                }
                // Tombstone only once every copy is gone; see `deleteLocked`.
                guard !removalFailed else { continue }
                noteDeletedRun(record.id)
                removed.append(record.id)
                signatureLock.lock()
                for url in urls {
                    writtenSignatures[url.path] = nil
                }
                removeRelayEverywhereLocked(runId: record.id)
                signatureLock.unlock()
                SubagentNotifier.withdraw(runId: record.id)
            }
            // Retention is a store mutation like any other: without this the
            // inspector kept drawing rows whose files (and banners) were gone
            // until something unrelated published.
            if !removed.isEmpty { postRecordsDidChange() }
            return removed
        }
    }

    /// Removes the temp files an interrupted write leaves behind (a hard
    /// crash between the create and the rename makes `.<run>.json.new-<id>`
    /// orphans nothing else ever looks at) and reports how many records
    /// exist on disk that this build cannot decode. Age-gated so a temp file
    /// an in-flight write is using right now is never touched: a real temp is
    /// milliseconds old, and anything older is an orphan by construction.
    @discardableResult
    func sweepOrphanedTempWrites(now: Date = Date(), olderThan: TimeInterval = 3_600) -> Int {
        onQueue { [self] in
            var removedTemps = 0
            var undecodable = 0
            guard let entryNames = try? fileManager.contentsOfDirectory(atPath: rootURL.path) else {
                return 0
            }
            for entryName in entryNames {
                let directory = rootURL.appendingPathComponent(entryName, isDirectory: true)
                var isDirectory: ObjCBool = false
                guard fileManager.fileExists(atPath: directory.path, isDirectory: &isDirectory),
                      isDirectory.boolValue else { continue }
                guard let fileNames = try? fileManager.contentsOfDirectory(atPath: directory.path) else { continue }
                for fileName in fileNames {
                    if fileName.hasPrefix("."), fileName.contains(".new-") {
                        let url = directory.appendingPathComponent(fileName, isDirectory: false)
                        let modified = (try? fileManager.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
                        guard let modified, now.timeIntervalSince(modified) >= olderThan else { continue }
                        if (try? fileManager.removeItem(at: url)) != nil { removedTemps += 1 }
                        continue
                    }
                    if fileName.hasSuffix(".json"), fileName.first != "." {
                        if decodeRecord(at: directory.appendingPathComponent(fileName, isDirectory: false)) == nil {
                            undecodable += 1
                        }
                    }
                }
            }
            if undecodable > 0 {
                // Surfaced, never deleted: a file this build cannot decode may
                // be a record a NEWER build wrote, and deleting it would make a
                // downgrade-then-upgrade cycle destroy history.
                DiagLog.info("subagent.store", "\(undecodable) record(s) on disk are not decodable by this build; they are kept untouched.")
            }
            return removedTemps
        }
    }

    // MARK: - Bounds

    /// What actually gets written. Tool output is the field that can be
    /// unbounded, so it is truncated at a per-entry budget rather than refusing
    /// the entry: a record missing its transcript is worse than one whose output
    /// was cut.
    nonisolated static func bounded(_ record: AgentRunRecord) -> AgentRunRecord {
        var bounded = record
        bounded.task = truncate(record.task, to: TranscriptBudget.task)
        bounded.contextSummary = record.contextSummary.map {
            truncate($0, to: TranscriptBudget.contextSummary)
        }
        bounded.error = record.error.map { truncate($0, to: TranscriptBudget.status) }
        bounded.messages = record.messages.map { message in
            var message = message
            message.content = truncate(message.content, to: TranscriptBudget.message)
            return message
        }
        bounded.transcript = record.transcript.map { entry in
            var entry = entry
            switch entry.kind {
            case .toolResult, .toolCall:
                if let text = entry.text {
                    entry.text = truncate(text, to: TranscriptBudget.toolOutput)
                }
                if var call = entry.toolRecord {
                    call.output = call.output.map { truncate($0, to: TranscriptBudget.toolOutput) }
                    call.error = call.error.map { truncate($0, to: TranscriptBudget.status) }
                    call.rawArguments = truncate(call.rawArguments, to: TranscriptBudget.rawArguments)
                    call.arguments = call.arguments.mapValues {
                        truncate($0, to: TranscriptBudget.argumentValue)
                    }
                    call.pinnedEndpoint = call.pinnedEndpoint.map {
                        truncate($0, to: TranscriptBudget.status)
                    }
                    entry.toolRecord = call
                }
            case .assistantThinking:
                if let text = entry.text { entry.text = truncate(text, to: TranscriptBudget.thinking) }
            case .assistantText, .task:
                if let text = entry.text { entry.text = truncate(text, to: TranscriptBudget.assistantText) }
            case .status, .usage:
                if let text = entry.text { entry.text = truncate(text, to: TranscriptBudget.status) }
            }
            return entry
        }
        if var report = bounded.report {
            report.summary = truncate(report.summary, to: TranscriptBudget.assistantText)
            report.diff = report.diff.map { truncate($0, to: TranscriptBudget.reportDiff) }
            report.risks = report.risks.map { truncate($0, to: TranscriptBudget.status) }
            report.openQuestions = report.openQuestions.map {
                truncate($0, to: TranscriptBudget.status)
            }
            report.findings = report.findings.map { finding in
                var finding = finding
                finding.claim = truncate(finding.claim, to: TranscriptBudget.status)
                finding.evidence = truncate(finding.evidence, to: TranscriptBudget.message)
                return finding
            }
            bounded.report = report
        }
        return bounded
    }

    private nonisolated static func truncate(_ text: String, to limit: Int) -> String {
        guard text.count > limit else { return text }
        // Idempotent: a value that already carries this function's marker
        // (from the previous save's bound) stays as it is. Re-truncating on
        // every save stacked a new tail with a different character count,
        // which also defeated the store's digest skip: an unchanged record
        // was rewritten on every boundary.
        if isTruncationMarker(text.dropFirst(limit)) { return text }
        let cut = text.prefix(limit)
        return cut + "\n… [truncated \(text.count - limit) characters]"
    }

    /// Recognises this store's own truncation marker, so a value read back off
    /// disk is not truncated a second time.
    private nonisolated static func isTruncationMarker(_ tail: Substring) -> Bool {
        let head = "\n… [truncated "
        let foot = " characters]"
        guard tail.hasPrefix(head), tail.hasSuffix(foot) else { return false }
        let digits = tail.dropFirst(head.count).dropLast(foot.count)
        return !digits.isEmpty && digits.allSatisfy(\.isNumber)
    }

    private nonisolated static func sortDate(_ record: AgentRunRecord) -> Date {
        record.completedAt ?? record.startedAt ?? record.createdAt
    }
}
