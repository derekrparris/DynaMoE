//
//  UserQuestionTool.swift
//  DynaMoE
//
//  Plan Mode's refining questions (`ask_user`).
//
//  In plan mode the model may need a decision only the user can make — a
//  scope, a trade-off, a preference, a constraint the code cannot state. Until
//  this tool existed the only way to ask was a plain-text reply, which ENDED
//  the turn and started a fresh one from the user's answer. `ask_user` instead
//  parks the turn: the question batch is rendered as an interactive card in the
//  transcript, the turn waits, and the user's answers come back as the tool's
//  result so the SAME turn continues and writes the final plan.
//
//  Three pieces live here, split so each has one owner:
//
//    1. The pure model — `UserQuestionKind`, `UserQuestionChoice`,
//       `UserQuestion`, `UserQuestionBatch`, `UserQuestionAnswer` and
//       `UserQuestionOutcome` — with `UserQuestionBatch.parse(arguments:)` for
//       the tolerance the local dialects need and
//       `UserQuestionBatch.answer(for:selectedChoiceIds:freeText:)` as the one
//       projection from the card's selection to the recorded answer.
//    2. `UserQuestionCenter` — the parked continuation table, modeled on
//       `ActionApprovalManager` in ActionConfirmationView.swift: a lock box
//       keyed by the tool call's record id, with the same click-before-wait,
//       cancel-before-wait and scoped-cancel semantics.
//    3. `AskUserTool` — the schema the model sees, the model-facing result
//       JSON, and the refusal `execute` gives when a caller with no interactive
//       surface reaches it (the in-app tool loops intercept `ask_user` before
//       `executeTool` and park the turn themselves).
//

import Foundation

// MARK: - Question model

/// The four kinds of question `ask_user` can ask.
nonisolated public enum UserQuestionKind: String, Codable, Equatable, Sendable {
    case yesNo = "yes_no"
    case singleChoice = "single_choice"
    case multiChoice = "multi_choice"
    case freeText = "free_text"

    /// Tolerates the spellings models actually emit.
    public static func parse(_ raw: String?) -> UserQuestionKind? {
        let normalized = (raw ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        switch normalized {
        case "yes_no", "yesno", "yes/no", "boolean", "bool", "confirm":
            return .yesNo
        case "single_choice", "single", "choice", "radio", "select", "one":
            return .singleChoice
        case "multi_choice", "multi", "multiple_choice", "multiple",
             "multi_select", "multiselect", "checkboxes", "checkbox", "checklist":
            return .multiChoice
        case "free_text", "freetext", "text", "freeform", "free_form",
             "open", "open_text", "string":
            return .freeText
        default:
            return nil
        }
    }
}

/// One option of a choice question.
nonisolated public struct UserQuestionChoice: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let description: String?

    public init(id: String, label: String, description: String? = nil) {
        self.id = id
        self.label = label
        self.description = description
    }
}

/// One question the agent asked.
nonisolated public struct UserQuestion: Identifiable, Codable, Equatable, Sendable {
    /// Stable within its batch: `q1`, `q2`, … assigned by position.
    public let id: String
    /// Optional short header ("Storage"). Three words at most by convention.
    public let label: String?
    public let question: String
    public let kind: UserQuestionKind
    public let description: String?
    /// Empty for `yes_no` and `free_text`; 2-5 entries for the choice kinds.
    public let choices: [UserQuestionChoice]

    public init(
        id: String,
        label: String? = nil,
        question: String,
        kind: UserQuestionKind,
        description: String? = nil,
        choices: [UserQuestionChoice] = []
    ) {
        self.id = id
        self.label = label
        self.question = question
        self.kind = kind
        self.description = description
        self.choices = choices
    }

    /// The choice ids `yes_no` resolves against. The card offers exactly these two.
    public static let yesChoiceId = "yes"
    public static let noChoiceId = "no"
}

/// One `ask_user` call's questions plus the optional confirmation copy.
nonisolated public struct UserQuestionBatch: Codable, Equatable, Sendable {
    public static let maxQuestions = 5
    public static let minChoices = 2
    public static let maxChoices = 5

    public let questions: [UserQuestion]
    public let confirmTitle: String?
    public let confirmDescription: String?

    public init(
        questions: [UserQuestion],
        confirmTitle: String? = nil,
        confirmDescription: String? = nil
    ) {
        self.questions = questions
        self.confirmTitle = confirmTitle
        self.confirmDescription = confirmDescription
    }
}

/// Why a question batch could not be used. Every message names the fix,
/// because the model reads it as the tool result.
nonisolated public enum UserQuestionError: LocalizedError, Equatable {
    case missingQuestions
    case notAnArray(String)
    case tooManyQuestions(Int)
    case malformedQuestion(index: Int, reason: String)
    case malformedChoices(index: Int, reason: String)
    case unknownKind(index: Int, raw: String)

    public var errorDescription: String? {
        switch self {
        case .missingQuestions:
            return "ask_user needs a 'questions' array holding 1-5 questions, each with 'question' and 'type' (yes_no, single_choice, multi_choice or free_text)."
        case .notAnArray(let described):
            return "ask_user could not read 'questions': \(described). Pass a JSON array of question objects."
        case .tooManyQuestions(let count):
            return "ask_user accepts at most 5 questions in one call; \(count) were sent. Split the batch."
        case .malformedQuestion(let index, let reason):
            return "ask_user could not use question \(index): \(reason)"
        case .malformedChoices(let index, let reason):
            return "ask_user could not use the choices of question \(index): \(reason)"
        case .unknownKind(let index, let raw):
            return "ask_user could not read the type of question \(index) ('\(raw)'). Use yes_no, single_choice, multi_choice or free_text."
        }
    }
}

/// One question's answer.
nonisolated public struct UserQuestionAnswer: Codable, Equatable, Sendable {
    public let id: String
    public let label: String?
    public let question: String
    public let kind: UserQuestionKind
    /// The model-facing answer text.
    public let answer: String
    public let selectedChoiceIds: [String]?
    public let selectedChoiceLabels: [String]?
    public let text: String?

    public init(
        id: String,
        label: String? = nil,
        question: String,
        kind: UserQuestionKind,
        answer: String,
        selectedChoiceIds: [String]? = nil,
        selectedChoiceLabels: [String]? = nil,
        text: String? = nil
    ) {
        self.id = id
        self.label = label
        self.question = question
        self.kind = kind
        self.answer = answer
        self.selectedChoiceIds = selectedChoiceIds
        self.selectedChoiceLabels = selectedChoiceLabels
        self.text = text
    }

    /// The snake_case object the model reads inside the tool result.
    public var jsonObject: [String: Any] {
        var object: [String: Any] = [
            "id": id,
            "question": question,
            "type": kind.rawValue,
            "answer": answer
        ]
        if let label, !label.isEmpty { object["label"] = label }
        if let selectedChoiceIds, !selectedChoiceIds.isEmpty {
            object["selected_choice_ids"] = selectedChoiceIds
        }
        if let selectedChoiceLabels, !selectedChoiceLabels.isEmpty {
            object["selected_choice_labels"] = selectedChoiceLabels
        }
        if let text, !text.isEmpty { object["text"] = text }
        return object
    }
}

/// What happened to one `ask_user` call.
nonisolated public enum UserQuestionOutcome: Codable, Equatable, Sendable {
    case answered([UserQuestionAnswer])
    case skipped
    case cancelled
}

/// What the transcript card needs to redraw itself: the questions and, once it
/// has one, the outcome. Persisted on `ToolCallRecord.userQuestion`.
nonisolated public struct UserQuestionExchange: Codable, Equatable, Sendable {
    public var batch: UserQuestionBatch
    public var outcome: UserQuestionOutcome?

    public init(batch: UserQuestionBatch, outcome: UserQuestionOutcome? = nil) {
        self.batch = batch
        self.outcome = outcome
    }
}

// MARK: - Parsing

extension UserQuestionBatch {
    /// Parses a tool call's decoded arguments. Accepts `questions` as an array
    /// of objects, a single object, or a JSON string holding either, and
    /// accepts choices as objects or plain strings — the shapes local dialects
    /// actually produce.
    public static func parse(arguments: [String: Any]) -> Result<UserQuestionBatch, UserQuestionError> {
        parse(
            questionsValue: arguments["questions"],
            confirmTitle: stringValue(arguments["confirm_title"]),
            confirmDescription: stringValue(arguments["confirm_description"])
        )
    }

    /// Parses a raw JSON arguments blob, for callers that hold the text.
    public static func parse(rawArguments: String) -> Result<UserQuestionBatch, UserQuestionError> {
        let trimmed = rawArguments.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = trimmed.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed) else {
            return .failure(.notAnArray(String(trimmed.prefix(120))))
        }
        if let dict = object as? [String: Any] {
            return parse(arguments: dict)
        }
        if let array = object as? [Any] {
            return parse(questionsValue: array, confirmTitle: nil, confirmDescription: nil)
        }
        return .failure(.notAnArray(String(trimmed.prefix(120))))
    }

    static func parse(
        questionsValue: Any?,
        confirmTitle: String?,
        confirmDescription: String?
    ) -> Result<UserQuestionBatch, UserQuestionError> {
        guard let questionsValue, !(questionsValue is NSNull) else {
            return .failure(.missingQuestions)
        }

        let rawQuestions: [Any]
        if let array = questionsValue as? [Any] {
            rawQuestions = array
        } else if let dict = questionsValue as? [String: Any] {
            // Some models send one question object where an array is expected.
            rawQuestions = [dict]
        } else if let text = questionsValue as? String {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return .failure(.missingQuestions) }
            guard let data = trimmed.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed) else {
                return .failure(.notAnArray(String(trimmed.prefix(120))))
            }
            if let array = object as? [Any] {
                rawQuestions = array
            } else if let dict = object as? [String: Any] {
                if let nested = dict["questions"] {
                    return parse(
                        questionsValue: nested,
                        confirmTitle: confirmTitle ?? stringValue(dict["confirm_title"]),
                        confirmDescription: confirmDescription ?? stringValue(dict["confirm_description"])
                    )
                }
                rawQuestions = [dict]
            } else {
                return .failure(.notAnArray(String(trimmed.prefix(120))))
            }
        } else {
            return .failure(.notAnArray(String(describing: questionsValue)))
        }

        guard !rawQuestions.isEmpty else { return .failure(.missingQuestions) }
        guard rawQuestions.count <= maxQuestions else {
            return .failure(.tooManyQuestions(rawQuestions.count))
        }

        var questions: [UserQuestion] = []
        for (offset, raw) in rawQuestions.enumerated() {
            let index = offset + 1
            guard let dict = raw as? [String: Any] else {
                return .failure(.malformedQuestion(
                    index: index,
                    reason: "expected an object with 'question' and 'type'."
                ))
            }
            let questionText = (stringValue(dict["question"]) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !questionText.isEmpty else {
                return .failure(.malformedQuestion(index: index, reason: "it has no 'question' text."))
            }
            let rawLabel = (stringValue(dict["label"]) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let label = rawLabel.isEmpty ? nil : String(rawLabel.prefix(60))
            let rawDescription = (stringValue(dict["description"]) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let description = rawDescription.isEmpty ? nil : rawDescription

            // Resolve the kind BEFORE reading `choices`: choices are meaningless
            // on yes_no and free_text, so a stray or malformed choices list must
            // not reject a question that could never use one.
            let rawKind = stringValue(dict["type"]) ?? stringValue(dict["kind"])
            let explicitKind: UserQuestionKind?
            if let rawKind, !rawKind.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let parsedKind = UserQuestionKind.parse(rawKind) else {
                    return .failure(.unknownKind(index: index, raw: rawKind))
                }
                explicitKind = parsedKind
            } else {
                explicitKind = nil
            }

            let choices: [UserQuestionChoice]
            if let explicitKind, explicitKind != .singleChoice, explicitKind != .multiChoice {
                choices = []
            } else {
                switch parseChoices(dict["choices"], index: index) {
                case .failure(let error):
                    return .failure(error)
                case .success(let parsed):
                    choices = parsed
                }
            }

            let kind: UserQuestionKind
            if let explicitKind {
                kind = explicitKind
            } else if !choices.isEmpty {
                kind = .singleChoice
            } else {
                kind = .freeText
            }

            let isChoiceKind = kind == .singleChoice || kind == .multiChoice
            if isChoiceKind, !(Self.minChoices...Self.maxChoices).contains(choices.count) {
                return .failure(.malformedChoices(
                    index: index,
                    reason: "\(kind.rawValue) needs \(Self.minChoices)-\(Self.maxChoices) choices, got \(choices.count)."
                ))
            }

            questions.append(UserQuestion(
                id: "q\(index)",
                label: label,
                question: questionText,
                kind: kind,
                description: description,
                // Choice kinds keep their choices; yes_no and free_text never carry any.
                choices: isChoiceKind ? choices : []
            ))
        }

        // The confirmation copy may ride the batch or the first question; the
        // batch-level field wins.
        var resolvedTitle = confirmTitle?.trimmingCharacters(in: .whitespacesAndNewlines)
        var resolvedDescription = confirmDescription?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let first = rawQuestions.first as? [String: Any] {
            if resolvedTitle?.isEmpty ?? true {
                let fromQuestion = (stringValue(first["confirm_title"]) ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !fromQuestion.isEmpty { resolvedTitle = fromQuestion }
            }
            if resolvedDescription?.isEmpty ?? true {
                let fromQuestion = (stringValue(first["confirm_description"]) ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !fromQuestion.isEmpty { resolvedDescription = fromQuestion }
            }
        }

        return .success(UserQuestionBatch(
            questions: questions,
            confirmTitle: (resolvedTitle?.isEmpty ?? true) ? nil : resolvedTitle,
            confirmDescription: (resolvedDescription?.isEmpty ?? true) ? nil : resolvedDescription
        ))
    }

    private static func parseChoices(_ value: Any?, index: Int) -> Result<[UserQuestionChoice], UserQuestionError> {
        guard let value, !(value is NSNull) else { return .success([]) }

        let rawChoices: [Any]
        if let array = value as? [Any] {
            rawChoices = array
        } else if let dict = value as? [String: Any] {
            rawChoices = [dict]
        } else if let text = value as? String {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return .success([]) }
            if let data = trimmed.data(using: .utf8),
               let decoded = try? JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed) {
                if let array = decoded as? [Any] {
                    rawChoices = array
                } else if let dict = decoded as? [String: Any] {
                    rawChoices = [dict]
                } else {
                    rawChoices = trimmed
                        .components(separatedBy: .newlines)
                        .map { $0.trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                }
            } else {
                rawChoices = trimmed
                    .components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
            }
        } else {
            return .failure(.malformedChoices(index: index, reason: "expected an array of choices."))
        }

        var choices: [UserQuestionChoice] = []
        var seen = Set<String>()
        for (offset, raw) in rawChoices.enumerated() {
            let position = offset + 1
            let id: String
            let label: String
            let description: String?
            if let text = raw as? String {
                label = text.trimmingCharacters(in: .whitespacesAndNewlines)
                id = "choice_\(position)"
                description = nil
            } else if let dict = raw as? [String: Any] {
                label = (stringValue(dict["label"])
                    ?? stringValue(dict["title"])
                    ?? stringValue(dict["text"])
                    ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let rawId = (stringValue(dict["id"]) ?? stringValue(dict["value"]) ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                id = rawId.isEmpty ? "choice_\(position)" : rawId
                let rawDescription = (stringValue(dict["description"]) ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                description = rawDescription.isEmpty ? nil : rawDescription
            } else {
                return .failure(.malformedChoices(
                    index: index,
                    reason: "choice \(position) is not a string or an object with a label."
                ))
            }
            guard !label.isEmpty else {
                return .failure(.malformedChoices(
                    index: index,
                    reason: "choice \(position) has no label."
                ))
            }
            guard seen.insert(id).inserted else {
                return .failure(.malformedChoices(
                    index: index,
                    reason: "choice id '\(id)' is used more than once."
                ))
            }
            choices.append(UserQuestionChoice(id: id, label: label, description: description))
        }
        return .success(choices)
    }

    private static func stringValue(_ value: Any?) -> String? {
        guard let value, !(value is NSNull) else { return nil }
        if let string = value as? String { return string }
        if let number = value as? NSNumber { return number.stringValue }
        return nil
    }
}

// MARK: - Building one answer

extension UserQuestionBatch {
    /// Builds one answer from the operator's selection, or nil while the
    /// question is unanswered. The card's Submit-validity rule and the recorded
    /// answer both go through here, so they cannot disagree.
    public static func answer(
        for question: UserQuestion,
        selectedChoiceIds: Set<String>,
        freeText: String
    ) -> UserQuestionAnswer? {
        let text = freeText.trimmingCharacters(in: .whitespacesAndNewlines)
        var selectedIds: [String] = []
        var selectedLabels: [String] = []
        var answerText = ""

        switch question.kind {
        case .yesNo:
            if selectedChoiceIds.contains(UserQuestion.yesChoiceId) {
                selectedIds = [UserQuestion.yesChoiceId]
                selectedLabels = ["Yes"]
                answerText = "Yes"
            } else if selectedChoiceIds.contains(UserQuestion.noChoiceId) {
                selectedIds = [UserQuestion.noChoiceId]
                selectedLabels = ["No"]
                answerText = "No"
            } else if !text.isEmpty {
                answerText = text
            }
        case .singleChoice:
            if let choice = question.choices.first(where: { selectedChoiceIds.contains($0.id) }) {
                selectedIds = [choice.id]
                selectedLabels = [choice.label]
                answerText = text.isEmpty ? choice.label : "\(choice.label) — \(text)"
            } else if !text.isEmpty {
                answerText = text
            }
        case .multiChoice:
            let chosen = question.choices.filter { selectedChoiceIds.contains($0.id) }
            selectedIds = chosen.map(\.id)
            selectedLabels = chosen.map(\.label)
            let joined = selectedLabels.joined(separator: ", ")
            if joined.isEmpty {
                answerText = text
            } else {
                answerText = text.isEmpty ? joined : "\(joined) — \(text)"
            }
        case .freeText:
            answerText = text
        }

        guard !answerText.isEmpty else { return nil }
        return UserQuestionAnswer(
            id: question.id,
            label: question.label,
            question: question.question,
            kind: question.kind,
            answer: answerText,
            selectedChoiceIds: selectedIds.isEmpty ? nil : selectedIds,
            selectedChoiceLabels: selectedLabels.isEmpty ? nil : selectedLabels,
            text: text.isEmpty ? nil : text
        )
    }
}

// MARK: - The parked continuation

/// The one place a question to the operator is parked.
///
/// Mirror of `ActionApprovalManager` for a structured outcome instead of a
/// Boolean: a lock-protected continuation table keyed by the tool call's
/// record id, with the same click-before-wait window, cancel-before-wait
/// handling and scoped cancellation. `nonisolated` because a waiter is resumed
/// from the tool loop, from a Stop and from task cancellation, none of which
/// share an executor; nothing resumes a continuation while holding the lock.
public nonisolated final class UserQuestionCenter: @unchecked Sendable {
    public static let shared = UserQuestionCenter()

    private let lock = NSLock()
    private var pendingContinuations: [UUID: CheckedContinuation<UserQuestionOutcome, Never>] = [:]
    /// Ids cancelled BEFORE their waiter registered.
    private var cancelledWaits: Set<UUID> = []
    /// Outcomes that arrived BEFORE their waiter registered (a fast click on a
    /// freshly rendered card).
    private var pendingOutcomes: [UUID: UserQuestionOutcome] = [:]
    private var pendingOutcomeOrder: [UUID] = []
    /// The scope each id belongs to, so a Stop in one conversation cancels only
    /// its own question.
    private var scopes: [UUID: ActionApprovalScope] = [:]
    private static let rememberedOutcomeLimit = 64

    private init() {}

    /// Records who an id belongs to. Call before showing its card: the card is
    /// visible (and clickable, and stoppable) before `waitForAnswer` has
    /// registered a continuation.
    public func register(id: UUID, scope: ActionApprovalScope) {
        lock.lock()
        scopes[id] = scope
        lock.unlock()
    }

    /// Drops a scope record for an id whose card never appeared, along with
    /// any outcome a click could have left behind.
    public func unregister(id: UUID) {
        lock.lock()
        scopes.removeValue(forKey: id)
        cancelledWaits.remove(id)
        if pendingOutcomes.removeValue(forKey: id) != nil {
            pendingOutcomeOrder.removeAll { $0 == id }
        }
        lock.unlock()
    }

    private func finishWaiting(id: UUID) {
        lock.lock()
        cancelledWaits.remove(id)
        scopes.removeValue(forKey: id)
        lock.unlock()
    }

    public func waitForAnswer(
        id: UUID,
        scope: ActionApprovalScope? = nil
    ) async -> UserQuestionOutcome {
        // A pending question is part of a running agent operation even though
        // the engine is idle, so a config reload must wait for the answer.
        AgentActivity.shared.begin(.approval)
        defer {
            AgentActivity.shared.end(.approval)
            finishWaiting(id: id)
        }
        if let scope {
            register(id: id, scope: scope)
        }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                lock.lock()
                if cancelledWaits.remove(id) != nil {
                    lock.unlock()
                    continuation.resume(returning: .cancelled)
                } else if let answered = pendingOutcomes.removeValue(forKey: id) {
                    pendingOutcomeOrder.removeAll { $0 == id }
                    lock.unlock()
                    continuation.resume(returning: answered)
                } else {
                    pendingContinuations[id] = continuation
                    lock.unlock()
                }
            }
        } onCancel: {
            lock.lock()
            if let continuation = pendingContinuations.removeValue(forKey: id) {
                lock.unlock()
                continuation.resume(returning: .cancelled)
            } else {
                cancelledWaits.insert(id)
                lock.unlock()
            }
        }
    }

    /// Records an answer. Resolves a parked waiter, or remembers the outcome
    /// for a waiter that has not registered yet.
    @discardableResult
    public func submit(id: UUID, outcome: UserQuestionOutcome) -> Bool {
        lock.lock()
        if let continuation = pendingContinuations.removeValue(forKey: id) {
            lock.unlock()
            continuation.resume(returning: outcome)
            return true
        }
        cancelledWaits.remove(id)
        if pendingOutcomes.updateValue(outcome, forKey: id) == nil {
            pendingOutcomeOrder.append(id)
            if pendingOutcomeOrder.count > Self.rememberedOutcomeLimit {
                let oldest = pendingOutcomeOrder.removeFirst()
                pendingOutcomes.removeValue(forKey: oldest)
                scopes.removeValue(forKey: oldest)
            }
        }
        lock.unlock()
        return true
    }

    /// Cancels every question in one scope and nothing else.
    public func cancel(scope: ActionApprovalScope) {
        lock.lock()
        let ids = scopes.filter { $0.value == scope }.map(\.key)
        var resumed: [CheckedContinuation<UserQuestionOutcome, Never>] = []
        for id in ids {
            if let continuation = pendingContinuations.removeValue(forKey: id) {
                resumed.append(continuation)
            } else {
                // A card whose waiter has not parked yet must still resolve as
                // cancelled; the waiter consumes this on arrival.
                cancelledWaits.insert(id)
            }
            pendingOutcomes.removeValue(forKey: id)
            pendingOutcomeOrder.removeAll { $0 == id }
            scopes.removeValue(forKey: id)
        }
        lock.unlock()
        for continuation in resumed {
            continuation.resume(returning: .cancelled)
        }
    }

    public func cancelAll() {
        lock.lock()
        let all = pendingContinuations
        pendingContinuations.removeAll()
        cancelledWaits.formUnion(pendingOutcomes.keys)
        cancelledWaits.formUnion(scopes.keys)
        pendingOutcomes.removeAll()
        pendingOutcomeOrder.removeAll()
        scopes.removeAll()
        lock.unlock()
        for (_, continuation) in all {
            continuation.resume(returning: .cancelled)
        }
    }
}

// MARK: - The tool

/// `ask_user` — the schema the model sees, the model-facing result JSON, and
/// the refusal for callers with no interactive conversation.
///
/// The in-app tool loops intercept `ask_user` BEFORE `executeTool` (see
/// `ContentView.runAskUserCall`): they publish the card, park the turn on
/// `UserQuestionCenter` and finish the tool record. Reaching `execute` means a
/// caller with no interactive surface (a subagent run, a headless loop, a
/// test), which is refused rather than parked forever.
public final class AskUserTool: AgentTool {
    nonisolated public static let toolName = "ask_user"

    nonisolated public static let answeredNote = "The user answered your questions. Fold every answer into the plan and name the decisions they settled."
    nonisolated public static let skippedNote = "The user skipped the questions. Do not ask again in this turn: proceed with your best judgment and state every assumption you had to make."
    nonisolated public static let cancelledMessage = "The user did not answer the questions. Do not ask again in this turn: continue with what you have, or finish the turn with the plan you can write."
    nonisolated public static let nonInteractiveMessage = "ask_user is only available in an interactive conversation: nobody can answer it in this run. Do not retry; state your assumptions and continue."
    nonisolated public static let recordUnavailableMessage = "ask_user could not show its questions because the conversation record is no longer available. Do not retry; state your assumptions and continue."

    public let definition = ToolDefinition(
        name: AskUserTool.toolName,
        description: """
        Asks the user one to five questions and waits for their answers before continuing. Use it when a decision belongs to the user — a preference, a constraint, or a trade-off the code, tests and docs cannot settle — instead of guessing and committing to one reading. Never ask what a tool can find out. Every question has a type: yes_no, single_choice, multi_choice or free_text; choice questions take 2-5 choices. The call parks the turn and shows the questions as a card in the transcript; the answers come back as this tool's result in the same turn. Example: {"questions":[{"question":"Which storage backend?","label":"Storage","type":"single_choice","choices":[{"id":"sqlite","label":"SQLite"},{"id":"json","label":"JSON files"}]},{"question":"Should migrations run on launch?","type":"yes_no"}]}
        """,
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "questions": [
                    "type": "array",
                    "description": "One to five questions, asked in order.",
                    "items": [
                        "type": "object",
                        "properties": [
                            "question": [
                                "type": "string",
                                "description": "The question, in one sentence."
                            ],
                            "type": [
                                "type": "string",
                                "enum": ["yes_no", "single_choice", "multi_choice", "free_text"],
                                "description": "yes_no for a proposition the user accepts or rejects; single_choice / multi_choice for 2-5 named options; free_text for an open answer."
                            ],
                            "label": [
                                "type": "string",
                                "description": "Optional short header for this question (three words at most)."
                            ],
                            "description": [
                                "type": "string",
                                "description": "Optional context shown under the question."
                            ],
                            "choices": [
                                "type": "array",
                                "description": "Two to five choices for single_choice and multi_choice. Each is {id, label, description?} or a plain string.",
                                "items": [
                                    "type": "object",
                                    "properties": [
                                        "id": [
                                            "type": "string",
                                            "description": "Stable id for this choice."
                                        ],
                                        "label": [
                                            "type": "string",
                                            "description": "What the user reads."
                                        ],
                                        "description": [
                                            "type": "string",
                                            "description": "Optional detail for this choice."
                                        ]
                                    ],
                                    "required": ["id", "label"]
                                ]
                            ]
                        ],
                        "required": ["question", "type"]
                    ]
                ],
                "confirm_title": [
                    "type": "string",
                    "description": "Optional title shown above the send button (e.g. 'Ready to go?')."
                ],
                "confirm_description": [
                    "type": "string",
                    "description": "Optional summary of what happens next, written as if the answers were known."
                ]
            ]),
            "required": AnyCodable(["questions"])
        ]
    )

    public init() {}

    /// The model-facing result of an answered or skipped question. Answers are
    /// emitted in the batch's own question order regardless of the order they
    /// were built in, so the model reads them in the order it asked.
    nonisolated public static func resultJSON(
        batch: UserQuestionBatch,
        outcome: UserQuestionOutcome
    ) -> String {
        switch outcome {
        case .answered(let answers):
            let order = Dictionary(uniqueKeysWithValues: batch.questions.enumerated().map {
                ($0.element.id, $0.offset)
            })
            let ordered = answers.sorted {
                (order[$0.id] ?? Int.max) < (order[$1.id] ?? Int.max)
            }
            return AgentHarness.toolSuccessJSON(tool: toolName, data: [
                "skipped": false,
                "question_count": batch.questions.count,
                "answers": ordered.map(\.jsonObject),
                "note": answeredNote
            ])
        case .skipped:
            return AgentHarness.toolSuccessJSON(tool: toolName, data: [
                "skipped": true,
                "question_count": batch.questions.count,
                "answers": [[String: Any]](),
                "note": skippedNote
            ])
        case .cancelled:
            return AgentHarness.toolErrorJSON(tool: toolName, error: cancelledMessage)
        }
    }

    /// One-line summary for the tool card headers.
    nonisolated public static func cardSummary(for record: ToolCallRecord) -> String? {
        guard let questions = record.userQuestion?.batch.questions, let first = questions.first else {
            return nil
        }
        return questions.count == 1 ? first.question : "\(first.question) +\(questions.count - 1)"
    }

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        if case .failure(let error) = UserQuestionBatch.parse(arguments: arguments) {
            let message = error.localizedDescription
            return (
                AgentHarness.toolErrorJSON(tool: Self.toolName, error: message),
                nil,
                message,
                false
            )
        }
        return (
            AgentHarness.toolErrorJSON(tool: Self.toolName, error: Self.nonInteractiveMessage),
            nil,
            Self.nonInteractiveMessage,
            false
        )
    }
}

// MARK: - The in-turn interaction

/// Runs one `ask_user` call for a turn loop: parses the batch, parks the turn
/// on the operator's answer through `UserQuestionCenter`, and finishes the
/// record with the model-facing result.
///
/// ONE implementation for both tool loops (`ContentView.executeCloudToolCalls`
/// and the weights loop in `startAutoregressiveGeneration`). The closures are
/// the loop's own surface: `updateRecord` finds and mutates the persisted
/// `ToolCallRecord` and returns false when it is gone (in which case the call
/// fails instead of parking with no card), `park` publishes the sidebar phase
/// around the wait, and `announce` shows the count line.
@MainActor
public enum AskUserInteraction {
    public struct Outcome: Equatable, Sendable {
        public let resultJSON: String
        public let status: ToolExecutionStatus

        public init(resultJSON: String, status: ToolExecutionStatus) {
            self.resultJSON = resultJSON
            self.status = status
        }
    }

    /// - Parameters:
    ///   - arguments: the tool call's decoded arguments.
    ///   - recordId: the `ToolCallRecord` id, also the parked wait's key.
    ///   - sessionId: the conversation id, for scope-limited cancellation.
    ///   - updateRecord: locates the record and applies a mutation; returns
    ///     false when the record no longer exists.
    ///   - announce: shows the question-count status line.
    ///   - park: publishes the `.awaitingInput` sidebar phase for the wait.
    ///   - now: the clock, injectable so tests can prove the operator's wait is
    ///     excluded from `executionDurationSeconds`.
    public static func run(
        arguments: [String: Any],
        recordId: UUID,
        sessionId: UUID,
        updateRecord: @escaping (_ mutate: (inout ToolCallRecord) -> Void) -> Bool,
        announce: @escaping (String) -> Void = { _ in },
        park: @escaping (_ body: () async -> UserQuestionOutcome) async -> UserQuestionOutcome = { await $0() },
        now: @escaping () -> Double = { CFAbsoluteTimeGetCurrent() }
    ) async -> Outcome {
        let setupStarted = now()

        // A Stop that landed before the card was presented must not flash a
        // question for a turn that is already over; the caller's cancellation
        // path marks the record.
        if Task.isCancelled {
            let json = AgentHarness.toolErrorJSON(
                tool: AskUserTool.toolName,
                error: AskUserTool.cancelledMessage
            )
            return Outcome(resultJSON: json, status: .error)
        }

        let batch: UserQuestionBatch
        switch UserQuestionBatch.parse(arguments: arguments) {
        case .success(let parsed):
            batch = parsed
        case .failure(let error):
            let message = error.localizedDescription
            let json = AgentHarness.toolErrorJSON(tool: AskUserTool.toolName, error: message)
            _ = updateRecord { rec in
                rec.status = .error
                rec.error = message
                rec.output = AgentHarness.renderToolResultForModel(json)
                rec.executionDurationSeconds = now() - setupStarted
            }
            return Outcome(resultJSON: json, status: .error)
        }

        // Registered before the card can be clicked, so a Stop in THIS
        // conversation cancels it and a Stop in another one does not. The record
        // itself drives the UI: a change of `status`/`userQuestion` repaints the
        // timeline card, exactly as `.awaitingApproval` does for the approval card.
        UserQuestionCenter.shared.register(id: recordId, scope: .session(sessionId))
        let presented = updateRecord { rec in
            rec.status = .awaitingInput
            rec.error = nil
            rec.output = nil
            rec.userQuestion = UserQuestionExchange(batch: batch, outcome: nil)
        }
        guard presented else {
            UserQuestionCenter.shared.unregister(id: recordId)
            let json = AgentHarness.toolErrorJSON(
                tool: AskUserTool.toolName,
                error: AskUserTool.recordUnavailableMessage
            )
            return Outcome(resultJSON: json, status: .error)
        }
        let count = batch.questions.count
        let noun = count == 1 ? "question" : "questions"
        announce("❓ DynaMoE has \(count) \(noun) for you — answer in the chat.")

        // The operator's thinking time is not execution time. Measure what the
        // call itself cost up to the park, exactly as the approval wait's timer
        // starts only after approval.
        let parkedAt = now()
        let outcome = await park {
            await UserQuestionCenter.shared.waitForAnswer(
                id: recordId,
                scope: .session(sessionId)
            )
        }
        let duration = max(0, parkedAt - setupStarted)

        switch outcome {
        case .answered, .skipped:
            let json = AskUserTool.resultJSON(batch: batch, outcome: outcome)
            let rendered = AgentHarness.renderToolResultForModel(json)
            _ = updateRecord { rec in
                rec.status = .success
                rec.userQuestion?.outcome = outcome
                rec.output = rendered
                rec.executionDurationSeconds = duration
            }
            return Outcome(resultJSON: json, status: .success)
        case .cancelled:
            let message = AskUserTool.cancelledMessage
            let json = AgentHarness.toolErrorJSON(tool: AskUserTool.toolName, error: message)
            let rendered = AgentHarness.renderToolResultForModel(json)
            _ = updateRecord { rec in
                rec.status = .error
                rec.error = message
                rec.userQuestion?.outcome = .cancelled
                rec.output = rendered
                rec.executionDurationSeconds = duration
            }
            return Outcome(resultJSON: json, status: .error)
        }
    }
}
