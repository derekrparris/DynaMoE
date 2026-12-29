//
//  UserQuestionToolTests.swift
//  DynaMoETests
//
//  `ask_user`: the batch parser, the answer builder, the model-facing result,
//  the parked continuation center, and the plan-mode / subagent gates.
//  Pure logic — no model, no GPU, no UI.
//

import XCTest
@testable import DynaMoE

final class UserQuestionToolTests: XCTestCase {

    // MARK: - Fixtures

    private static let fullBatchJSON = """
    {"questions":[
      {"question":"Which storage backend should the plan use?","label":"Storage","type":"single_choice","description":"Decides the schema and migration story.","choices":[{"id":"sqlite","label":"SQLite","description":"One file, transactional."},{"id":"json","label":"JSON files"}]},
      {"question":"Should migrations run on launch?","type":"yes_no"},
      {"question":"Which platforms must it support?","type":"multi_choice","choices":["macOS","iOS"]},
      {"question":"Any constraint on latency?","type":"free_text","description":"Optional, but helps."}
    ],"confirm_title":"Ready to go?","confirm_description":"The plan will use your answers."}
    """

    private func jsonObject(_ raw: String) -> [String: Any] {
        guard let data = raw.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            XCTFail("not a JSON object: \(raw)")
            return [:]
        }
        return object
    }

    private func fullBatchArguments() -> [String: Any] {
        jsonObject(Self.fullBatchJSON)
    }

    private func parsedFullBatch() throws -> UserQuestionBatch {
        switch UserQuestionBatch.parse(arguments: fullBatchArguments()) {
        case .success(let batch):
            return batch
        case .failure(let error):
            throw error
        }
    }

    private func oneQuestionArguments() -> [String: Any] {
        jsonObject(#"{"questions":[{"question":"Which storage backend?","type":"single_choice","choices":["SQLite","JSON"]}]}"#)
    }

    /// Bounded wait so a parking regression fails the suite instead of hanging it.
    private func waitUntil(
        timeout: TimeInterval = 2.0,
        _ condition: @escaping () -> Bool
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 2_000_000)
        }
        return condition()
    }

    private func assertParseFails(
        _ arguments: [String: Any],
        containing fragment: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        switch UserQuestionBatch.parse(arguments: arguments) {
        case .success:
            XCTFail("expected a parse failure", file: file, line: line)
        case .failure(let error):
            XCTAssertTrue(
                error.localizedDescription.contains(fragment),
                "expected '\(fragment)' in: \(error.localizedDescription)",
                file: file,
                line: line
            )
        }
    }

    // MARK: - Parsing

    func testParsesADecodedQuestionsArray() throws {
        let batch = try parsedFullBatch()
        XCTAssertEqual(batch.questions.count, 4)
        XCTAssertEqual(batch.questions.map(\.id), ["q1", "q2", "q3", "q4"])
        XCTAssertEqual(
            batch.questions.map(\.kind),
            [.singleChoice, .yesNo, .multiChoice, .freeText]
        )

        let first = batch.questions[0]
        XCTAssertEqual(first.label, "Storage")
        XCTAssertEqual(first.question, "Which storage backend should the plan use?")
        XCTAssertEqual(first.description, "Decides the schema and migration story.")
        XCTAssertEqual(first.choices.map(\.id), ["sqlite", "json"])
        XCTAssertEqual(first.choices.map(\.label), ["SQLite", "JSON files"])
        XCTAssertEqual(first.choices[0].description, "One file, transactional.")

        XCTAssertTrue(batch.questions[1].choices.isEmpty, "yes_no never carries choices")
        XCTAssertEqual(batch.questions[2].choices.map(\.label), ["macOS", "iOS"])
        XCTAssertEqual(batch.questions[2].choices.map(\.id), ["choice_1", "choice_2"])

        XCTAssertEqual(batch.confirmTitle, "Ready to go?")
        XCTAssertEqual(batch.confirmDescription, "The plan will use your answers.")
    }

    func testParsesQuestionsFromAJSONString() {
        let questions = #"[{"question":"Which one?","type":"single_choice","choices":["A","B"]}]"#
        switch UserQuestionBatch.parse(arguments: ["questions": questions]) {
        case .success(let batch):
            XCTAssertEqual(batch.questions.count, 1)
            XCTAssertEqual(batch.questions[0].kind, .singleChoice)
            XCTAssertEqual(batch.questions[0].choices.map(\.label), ["A", "B"])
        case .failure(let error):
            XCTFail("a JSON string for questions must parse: \(error)")
        }
    }

    func testParsesASingleQuestionObjectAsAOneQuestionBatch() {
        let arguments: [String: Any] = [
            "questions": ["question": "Continue?", "type": "yes_no"]
        ]
        switch UserQuestionBatch.parse(arguments: arguments) {
        case .success(let batch):
            XCTAssertEqual(batch.questions.count, 1)
            XCTAssertEqual(batch.questions[0].kind, .yesNo)
        case .failure(let error):
            XCTFail("a single question object must parse: \(error)")
        }
    }

    func testTypeIsInferredWhenTheModelOmitsIt() {
        switch UserQuestionBatch.parse(arguments: [
            "questions": [["question": "Pick one", "choices": ["A", "B"]]]
        ]) {
        case .success(let batch):
            XCTAssertEqual(batch.questions[0].kind, .singleChoice)
        case .failure(let error):
            XCTFail("choices imply single_choice: \(error)")
        }

        switch UserQuestionBatch.parse(arguments: [
            "questions": [["question": "Tell me more"]]
        ]) {
        case .success(let batch):
            XCTAssertEqual(batch.questions[0].kind, .freeText)
        case .failure(let error):
            XCTFail("no choices implies free_text: \(error)")
        }
    }

    func testRefusesAMissingOrEmptyQuestionList() {
        assertParseFails([:], containing: "questions")
        assertParseFails(["questions": [[String: Any]]()], containing: "questions")
        assertParseFails(["questions": "   "], containing: "questions")
    }

    func testRefusesMoreThanFiveQuestions() {
        let questions: [[String: Any]] = (0..<6).map { [
            "question": "Question \($0)",
            "type": "free_text"
        ] }
        assertParseFails(["questions": questions], containing: "at most 5")
    }

    func testRefusesAChoiceQuestionWithFewerThanTwoChoices() {
        assertParseFails([
            "questions": [[
                "question": "Pick one",
                "type": "single_choice",
                "choices": ["Only"]
            ]]
        ], containing: "2-5 choices")
    }

    func testRefusesAChoiceQuestionWithMoreThanFiveChoices() {
        assertParseFails([
            "questions": [[
                "question": "Pick one",
                "type": "multi_choice",
                "choices": ["A", "B", "C", "D", "E", "F"]
            ]]
        ], containing: "2-5 choices")
    }

    func testRefusesAnUnknownQuestionType() {
        assertParseFails([
            "questions": [["question": "Rank these", "type": "ranking"]]
        ], containing: "yes_no, single_choice, multi_choice or free_text")
    }

    func testRefusesAQuestionWithNoText() {
        assertParseFails([
            "questions": [["question": "   ", "type": "free_text"]]
        ], containing: "no 'question' text")
    }

    func testRefusesDuplicateChoiceIds() {
        assertParseFails([
            "questions": [[
                "question": "Pick one",
                "type": "single_choice",
                "choices": [
                    ["id": "a", "label": "First"],
                    ["id": "a", "label": "Second"]
                ]
            ]]
        ], containing: "used more than once")
    }

    func testNonChoiceQuestionsIgnoreStrayMalformedChoices() {
        let arguments: [String: Any] = [
            "questions": [
                ["question": "Run migrations on launch?", "type": "yes_no", "choices": [["id": "only"]]],
                ["question": "Any constraints?", "type": "free_text", "choices": [["id": "broken"]]]
            ]
        ]
        switch UserQuestionBatch.parse(arguments: arguments) {
        case .failure(let error):
            XCTFail("choices are meaningless on yes_no/free_text: \(error)")
        case .success(let batch):
            XCTAssertEqual(batch.questions.map(\.kind), [.yesNo, .freeText])
            XCTAssertTrue(batch.questions.allSatisfy { $0.choices.isEmpty })
        }
    }

    func testAChoiceQuestionStillRejectsMalformedChoices() {
        assertParseFails([
            "questions": [[
                "question": "Pick one",
                "type": "single_choice",
                "choices": [["id": "only"]]
            ]]
        ], containing: "no label")
    }

    // MARK: - Answers

    func testAnswerTextFollowsTheQuestionType() throws {
        let batch = try parsedFullBatch()

        let single = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[0],
            selectedChoiceIds: ["sqlite"],
            freeText: ""
        ))
        XCTAssertEqual(single.answer, "SQLite")
        XCTAssertEqual(single.selectedChoiceIds, ["sqlite"])
        XCTAssertEqual(single.selectedChoiceLabels, ["SQLite"])
        XCTAssertNil(single.text)

        let withFillIn = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[0],
            selectedChoiceIds: ["json"],
            freeText: "  keep it atomic "
        ))
        XCTAssertEqual(withFillIn.answer, "JSON files — keep it atomic")
        XCTAssertEqual(withFillIn.text, "keep it atomic")

        let yes = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[1],
            selectedChoiceIds: [UserQuestion.yesChoiceId],
            freeText: ""
        ))
        XCTAssertEqual(yes.answer, "Yes")
        let no = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[1],
            selectedChoiceIds: [UserQuestion.noChoiceId],
            freeText: ""
        ))
        XCTAssertEqual(no.answer, "No")

        let multi = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[2],
            selectedChoiceIds: ["choice_2", "choice_1"],
            freeText: ""
        ))
        XCTAssertEqual(multi.answer, "macOS, iOS", "choices are listed in the question's own order")
        XCTAssertEqual(multi.selectedChoiceIds, ["choice_1", "choice_2"])

        let free = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[3],
            selectedChoiceIds: [],
            freeText: "Under 50 ms p99"
        ))
        XCTAssertEqual(free.answer, "Under 50 ms p99")
        XCTAssertEqual(free.text, "Under 50 ms p99")
    }

    func testAnswerIsNilUntilTheQuestionIsAnswered() throws {
        let batch = try parsedFullBatch()
        for question in batch.questions {
            XCTAssertNil(
                UserQuestionBatch.answer(for: question, selectedChoiceIds: [], freeText: "  "),
                "an unanswered \(question.kind.rawValue) question has no answer"
            )
        }
    }

    // MARK: - Model-facing result

    func testTheResultJSONCarriesEveryAnswerAndRendersForTheModel() throws {
        let batch = try parsedFullBatch()
        let answers = [
            try XCTUnwrap(UserQuestionBatch.answer(
                for: batch.questions[0], selectedChoiceIds: ["sqlite"], freeText: ""
            )),
            try XCTUnwrap(UserQuestionBatch.answer(
                for: batch.questions[1], selectedChoiceIds: [UserQuestion.yesChoiceId], freeText: ""
            ))
        ]
        let json = AskUserTool.resultJSON(batch: batch, outcome: .answered(answers))
        let object = jsonObject(json)
        XCTAssertEqual(object["status"] as? String, "success")
        XCTAssertEqual(object["tool"] as? String, "ask_user")
        let result = try XCTUnwrap(object["result"] as? [String: Any])
        XCTAssertEqual(result["skipped"] as? Bool, false)
        XCTAssertEqual(result["question_count"] as? Int, 4)
        XCTAssertEqual(result["note"] as? String, AskUserTool.answeredNote)
        let answerObjects = try XCTUnwrap(result["answers"] as? [[String: Any]])
        XCTAssertEqual(answerObjects.count, 2)
        XCTAssertEqual(answerObjects[0]["answer"] as? String, "SQLite")
        XCTAssertEqual(answerObjects[0]["selected_choice_ids"] as? [String], ["sqlite"])
        XCTAssertEqual(answerObjects[1]["answer"] as? String, "Yes")

        // The model reads the answers in the order it asked, whatever order the
        // caller built them in.
        let reversed = jsonObject(AskUserTool.resultJSON(batch: batch, outcome: .answered(Array(answers.reversed()))))
        let reversedResult = try XCTUnwrap(reversed["result"] as? [String: Any])
        let reversedAnswers = try XCTUnwrap(reversedResult["answers"] as? [[String: Any]])
        XCTAssertEqual(reversedAnswers.map { $0["answer"] as? String }, ["SQLite", "Yes"])

        let rendered = AgentHarness.renderToolResultForModel(json)
        XCTAssertTrue(rendered.contains("[ask_user] success"), rendered)
        XCTAssertTrue(rendered.contains("SQLite"), rendered)
        XCTAssertTrue(rendered.contains("Yes"), rendered)
        XCTAssertTrue(rendered.contains("Which storage backend should the plan use?"), rendered)
    }

    func testSkippedResultTellsTheModelToProceedWithAssumptions() throws {
        let batch = try parsedFullBatch()
        let json = AskUserTool.resultJSON(batch: batch, outcome: .skipped)
        let object = jsonObject(json)
        XCTAssertEqual(object["status"] as? String, "success")
        let result = try XCTUnwrap(object["result"] as? [String: Any])
        XCTAssertEqual(result["skipped"] as? Bool, true)
        XCTAssertEqual((result["answers"] as? [Any])?.count, 0)
        XCTAssertEqual(result["note"] as? String, AskUserTool.skippedNote)

        let rendered = AgentHarness.renderToolResultForModel(json)
        XCTAssertTrue(rendered.contains("[ask_user] success"), rendered)
        XCTAssertTrue(rendered.contains("skipped: true"), rendered)
    }

    func testCancelledOutcomeIsAnError() throws {
        let batch = try parsedFullBatch()
        let json = AskUserTool.resultJSON(batch: batch, outcome: .cancelled)
        let object = jsonObject(json)
        XCTAssertEqual(object["status"] as? String, "error")
        XCTAssertEqual(object["error"] as? String, AskUserTool.cancelledMessage)
    }

    // MARK: - UserQuestionCenter

    func testTheCenterRemembersAnOutcomeThatArrivesBeforeItsWaiter() async {
        let id = UUID()
        XCTAssertTrue(UserQuestionCenter.shared.submit(id: id, outcome: .skipped))
        let outcome = await UserQuestionCenter.shared.waitForAnswer(id: id)
        XCTAssertEqual(outcome, .skipped)
    }

    func testACancelInOneScopeLeavesAnotherConversationsQuestionWaiting() async {
        let chatA = ActionApprovalScope.session(UUID())
        let chatB = ActionApprovalScope.session(UUID())
        let questionA = UUID()
        let questionB = UUID()
        UserQuestionCenter.shared.register(id: questionA, scope: chatA)
        UserQuestionCenter.shared.register(id: questionB, scope: chatB)

        let waiterA = Task { await UserQuestionCenter.shared.waitForAnswer(id: questionA, scope: chatA) }
        let waiterB = Task { await UserQuestionCenter.shared.waitForAnswer(id: questionB, scope: chatB) }
        try? await Task.sleep(nanoseconds: 50_000_000)

        UserQuestionCenter.shared.cancel(scope: chatA)
        let outcomeA = await waiterA.value
        XCTAssertEqual(outcomeA, .cancelled)

        // B was not cancelled by A's Stop.
        UserQuestionCenter.shared.submit(id: questionB, outcome: .skipped)
        let outcomeB = await waiterB.value
        XCTAssertEqual(outcomeB, .skipped)
    }

    func testACancelledWaitResolvesAsCancelledInsteadOfHanging() async {
        let id = UUID()
        let waiter = Task { await UserQuestionCenter.shared.waitForAnswer(id: id) }
        try? await Task.sleep(nanoseconds: 50_000_000)
        waiter.cancel()
        let outcome = await waiter.value
        XCTAssertEqual(outcome, .cancelled)
    }

    func testACancellationBeforeRegistrationIsNotLost() async {
        let id = UUID()
        let waiter = Task { () -> UserQuestionOutcome in
            withUnsafeCurrentTask { $0?.cancel() }
            return await UserQuestionCenter.shared.waitForAnswer(id: id)
        }
        let outcome = await waiter.value
        XCTAssertEqual(outcome, .cancelled)
    }

    func testCancelAllResolvesEveryWaiter() async {
        let ids = (0..<3).map { _ in UUID() }
        let waiters = ids.map { id in
            Task { await UserQuestionCenter.shared.waitForAnswer(id: id) }
        }
        try? await Task.sleep(nanoseconds: 50_000_000)
        UserQuestionCenter.shared.cancelAll()
        for waiter in waiters {
            let outcome = await waiter.value
            XCTAssertEqual(outcome, .cancelled)
        }
    }

    // The persisted/unpersisted record lifecycle of a pending question is
    // tested through `ToolCallRecord`, below.

    // MARK: - Subagent and non-interactive refusals

    @MainActor
    func testAskUserIsForbiddenInASubagentRun() {
        XCTAssertTrue(AgentHarness.runScopedForbiddenToolNames.contains("ask_user"))

        let harness = AgentHarness.makeRunScoped()
        let directory = FileManager.default.temporaryDirectory
        XCTAssertThrowsError(try harness.configureRunScope(
            runId: UUID(),
            toolNames: ["file_read", "ask_user"],
            workingDirectory: directory,
            mode: .plan,
            approvalPolicy: .auto,
            workspaceIsolated: false,
            approvalHandler: nil
        )) { error in
            guard case AgentRunScopeError.forbiddenTool(let name) = error else {
                XCTFail("expected forbiddenTool, got \(error)")
                return
            }
            XCTAssertEqual(name, "ask_user")
        }
    }

    @MainActor
    func testAskUserRefusesToRunWithoutAnInteractiveConversation() async {
        let arguments = jsonObject(#"{"questions":[{"question":"Which one?","type":"yes_no"}]}"#)
        do {
            let result = try await AskUserTool().execute(
                arguments: arguments,
                workingDirectory: nil,
                maxOutputLength: 4000
            )
            XCTAssertTrue(result.resultJSON.contains("interactive conversation"), result.resultJSON)
            XCTAssertFalse(result.isCompleted)
            XCTAssertNotNil(result.stderr, "a non-empty stderr marks the record as a failure")
        } catch {
            XCTFail("execute should refuse with an error result, not throw: \(error)")
        }
    }

    @MainActor
    func testAskUserIsNotWithheldInPlanModeAndRefusesWithoutALoop() async {
        let call = ParsedToolCall(
            name: "ask_user",
            arguments: jsonObject(#"{"questions":[{"question":"Which one?","type":"yes_no"}]}"#),
            rawArguments: "",
            rawText: "ask_user"
        )
        let result = await AgentHarness.shared.executeTool(call: call, mode: .plan)
        XCTAssertNotEqual(result.record.status, .withheld, "plan mode allows ask_user")
        XCTAssertEqual(result.record.status, .error)
        XCTAssertTrue(result.record.error?.contains("interactive conversation") == true)
    }

    @MainActor
    func testAskUserRefusesAMalformedCallWithTheSchemaError() async {
        do {
            let result = try await AskUserTool().execute(
                arguments: [:],
                workingDirectory: nil,
                maxOutputLength: 4000
            )
            XCTAssertTrue(result.resultJSON.contains("questions"), result.resultJSON)
            XCTAssertFalse(result.resultJSON.contains("interactive conversation"))
        } catch {
            XCTFail("execute should refuse with an error result, not throw: \(error)")
        }
    }

    // MARK: - Record persistence

    func testAnAwaitingInputRecordRoundTripsAndStaysReadableByAnOlderBuild() throws {
        let batch = try parsedFullBatch()
        let exchange = UserQuestionExchange(batch: batch, outcome: nil)
        let record = ToolCallRecord(
            name: "ask_user",
            status: .awaitingInput,
            userQuestion: exchange
        )
        let data = try JSONEncoder().encode(record)
        let json = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertFalse(
            json.contains("\"status\":\"awaitingInput\""),
            "an older build would fail to decode the whole session"
        )
        XCTAssertTrue(json.contains("\"status\":\"running\""))
        XCTAssertTrue(json.contains("\"awaitingUserInput\":true"))

        let decoded = try JSONDecoder().decode(ToolCallRecord.self, from: data)
        XCTAssertEqual(decoded.status, .awaitingInput)
        XCTAssertEqual(decoded.userQuestion, exchange)
    }

    func testARecordedOutcomeRoundTripsThroughPersistence() throws {
        let batch = try parsedFullBatch()
        let answer = try XCTUnwrap(UserQuestionBatch.answer(
            for: batch.questions[0], selectedChoiceIds: ["sqlite"], freeText: ""
        ))
        let exchange = UserQuestionExchange(batch: batch, outcome: .answered([answer]))
        let record = ToolCallRecord(
            name: "ask_user",
            status: .success,
            userQuestion: exchange
        )
        let decoded = try JSONDecoder().decode(ToolCallRecord.self, from: JSONEncoder().encode(record))
        XCTAssertEqual(decoded.userQuestion, exchange)
    }

    func testARecordWithoutAUserQuestionStillDecodes() throws {
        let record = ToolCallRecord(name: "file_read", status: .success)
        let decoded = try JSONDecoder().decode(ToolCallRecord.self, from: JSONEncoder().encode(record))
        XCTAssertNil(decoded.userQuestion)
        XCTAssertEqual(decoded.status, .success)
    }

    func testAPendingQuestionRestoresAsInterrupted() throws {
        let batch = try parsedFullBatch()
        let record = ToolCallRecord(
            name: "ask_user",
            status: .awaitingInput,
            userQuestion: UserQuestionExchange(batch: batch, outcome: nil)
        )
        let session = ChatSession(messages: [
            ChatMessage(role: .user, content: "plan this"),
            ChatMessage(role: .assistant, content: "", toolCalls: [record])
        ])
        let restored = ChatSessionStore.normalizedForRestore(
            session,
            schemaVersion: ChatSessionStore.currentSchemaVersion
        )
        let restoredRecord = try XCTUnwrap(restored.messages[1].toolCalls?.first)
        XCTAssertEqual(restoredRecord.status, .error)
        XCTAssertEqual(restoredRecord.error, "Interrupted when the app closed.")
        XCTAssertEqual(
            restoredRecord.userQuestion?.batch,
            batch,
            "the questions survive so the card can say what was interrupted"
        )
    }

    func testAwaitingInputCountsAsAnInFlightOutcome() {
        XCTAssertEqual(ToolExecutionStatus.awaitingInput.toolCallOutcome, .succeeded)
        XCTAssertFalse(ToolExecutionStatus.awaitingInput.endsAgentRun(toolName: "ask_user", isCompleted: false))
        XCTAssertFalse(ToolExecutionStatus.awaitingInput.didNotRun)
    }

    // MARK: - In-turn interaction

    @MainActor
    func testAnAnsweredInteractionParksTheRecordAndReturnsTheAnswers() async throws {
        let sessionId = UUID()
        let recordId = UUID()
        var records: [UUID: ToolCallRecord] = [
            recordId: ToolCallRecord(id: recordId, name: AskUserTool.toolName, status: .running)
        ]
        var announcements: [String] = []
        var tick = 0
        let times = [10.0, 10.25]
        let now: () -> Double = {
            defer { tick += 1 }
            return times[min(tick, times.count - 1)]
        }

        let task = Task {
            await AskUserInteraction.run(
                arguments: self.fullBatchArguments(),
                recordId: recordId,
                sessionId: sessionId,
                updateRecord: { mutate in
                    guard var record = records[recordId] else { return false }
                    mutate(&record)
                    records[recordId] = record
                    return true
                },
                announce: { announcements.append($0) },
                now: now
            )
        }

        let parked = await waitUntil { records[recordId]?.status == .awaitingInput }
        XCTAssertTrue(parked, "the call must publish its card before waiting")
        XCTAssertEqual(records[recordId]?.userQuestion?.batch.questions.count, 4)
        XCTAssertTrue(
            announcements.last?.contains("4 questions") == true,
            "the count line must be announced: \(announcements)"
        )

        // Real time passes while the operator decides. The recorded duration
        // must come from the injected clock and exclude that wait.
        try await Task.sleep(nanoseconds: 120_000_000)

        let batch = try parsedFullBatch()
        let answers = [
            try XCTUnwrap(UserQuestionBatch.answer(for: batch.questions[0], selectedChoiceIds: ["sqlite"], freeText: "")),
            try XCTUnwrap(UserQuestionBatch.answer(for: batch.questions[1], selectedChoiceIds: [UserQuestion.yesChoiceId], freeText: "")),
            try XCTUnwrap(UserQuestionBatch.answer(for: batch.questions[2], selectedChoiceIds: ["choice_1", "choice_2"], freeText: "")),
            try XCTUnwrap(UserQuestionBatch.answer(for: batch.questions[3], selectedChoiceIds: [], freeText: "Under 50 ms"))
        ]
        XCTAssertTrue(UserQuestionCenter.shared.submit(id: recordId, outcome: .answered(answers)))

        let outcome = await task.value
        XCTAssertEqual(outcome.status, .success)
        let result = try XCTUnwrap(jsonObject(outcome.resultJSON)["result"] as? [String: Any])
        XCTAssertEqual(result["skipped"] as? Bool, false)
        XCTAssertEqual((result["answers"] as? [[String: Any]])?.count, 4)

        let record = try XCTUnwrap(records[recordId])
        XCTAssertEqual(record.status, .success)
        XCTAssertEqual(record.userQuestion?.outcome, .answered(answers))
        XCTAssertTrue(record.output?.contains("Under 50 ms") == true)
        XCTAssertEqual(try XCTUnwrap(record.executionDurationSeconds), 0.25, accuracy: 1e-9)
    }

    @MainActor
    func testASkippedInteractionContinuesWithTheSkippedNote() async throws {
        let sessionId = UUID()
        let recordId = UUID()
        var records: [UUID: ToolCallRecord] = [
            recordId: ToolCallRecord(id: recordId, name: AskUserTool.toolName, status: .running)
        ]
        let task = Task {
            await AskUserInteraction.run(
                arguments: self.oneQuestionArguments(),
                recordId: recordId,
                sessionId: sessionId,
                updateRecord: { mutate in
                    guard var record = records[recordId] else { return false }
                    mutate(&record)
                    records[recordId] = record
                    return true
                }
            )
        }

        let parked = await waitUntil { records[recordId]?.status == .awaitingInput }
        XCTAssertTrue(parked)
        XCTAssertTrue(UserQuestionCenter.shared.submit(id: recordId, outcome: .skipped))

        let outcome = await task.value
        XCTAssertEqual(outcome.status, .success)
        let result = try XCTUnwrap(jsonObject(outcome.resultJSON)["result"] as? [String: Any])
        XCTAssertEqual(result["skipped"] as? Bool, true)
        XCTAssertEqual(records[recordId]?.status, .success)
        XCTAssertEqual(records[recordId]?.userQuestion?.outcome, .skipped)
    }

    @MainActor
    func testAScopedCancelResolvesTheParkedInteractionAsAnError() async {
        let sessionId = UUID()
        let recordId = UUID()
        var records: [UUID: ToolCallRecord] = [
            recordId: ToolCallRecord(id: recordId, name: AskUserTool.toolName, status: .running)
        ]
        let task = Task {
            await AskUserInteraction.run(
                arguments: self.oneQuestionArguments(),
                recordId: recordId,
                sessionId: sessionId,
                updateRecord: { mutate in
                    guard var record = records[recordId] else { return false }
                    mutate(&record)
                    records[recordId] = record
                    return true
                }
            )
        }

        let parked = await waitUntil { records[recordId]?.status == .awaitingInput }
        XCTAssertTrue(parked)
        UserQuestionCenter.shared.cancel(scope: .session(sessionId))

        let outcome = await task.value
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.resultJSON.contains(AskUserTool.cancelledMessage))
        XCTAssertEqual(records[recordId]?.status, .error)
        XCTAssertEqual(records[recordId]?.error, AskUserTool.cancelledMessage)
        XCTAssertEqual(records[recordId]?.userQuestion?.outcome, .cancelled)
    }

    @MainActor
    func testCancellingTheTaskResolvesTheParkedInteractionAsAnError() async {
        let sessionId = UUID()
        let recordId = UUID()
        var records: [UUID: ToolCallRecord] = [
            recordId: ToolCallRecord(id: recordId, name: AskUserTool.toolName, status: .running)
        ]
        let task = Task {
            await AskUserInteraction.run(
                arguments: self.oneQuestionArguments(),
                recordId: recordId,
                sessionId: sessionId,
                updateRecord: { mutate in
                    guard var record = records[recordId] else { return false }
                    mutate(&record)
                    records[recordId] = record
                    return true
                }
            )
        }

        let parked = await waitUntil { records[recordId]?.status == .awaitingInput }
        XCTAssertTrue(parked)
        task.cancel()

        let outcome = await task.value
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.resultJSON.contains(AskUserTool.cancelledMessage))
        XCTAssertEqual(records[recordId]?.userQuestion?.outcome, .cancelled)
    }

    @MainActor
    func testACancelledTaskFailsBeforeShowingACard() async {
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await AskUserInteraction.run(
                arguments: self.oneQuestionArguments(),
                recordId: UUID(),
                sessionId: UUID(),
                updateRecord: { _ in
                    XCTFail("a cancelled call must not touch its record")
                    return false
                },
                announce: { _ in
                    XCTFail("a cancelled call must not announce")
                }
            )
        }
        let outcome = await task.value
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.resultJSON.contains(AskUserTool.cancelledMessage))
    }

    @MainActor
    func testAMalformedInteractionFailsWithoutParking() async {
        let recordId = UUID()
        var record = ToolCallRecord(id: recordId, name: AskUserTool.toolName, status: .running)
        var announced = false
        let outcome = await AskUserInteraction.run(
            arguments: ["questions": [[String: Any]]()],
            recordId: recordId,
            sessionId: UUID(),
            updateRecord: { mutate in
                mutate(&record)
                return true
            },
            announce: { _ in announced = true }
        )
        XCTAssertFalse(announced)
        XCTAssertEqual(outcome.status, .error)
        XCTAssertEqual(record.status, .error)
        XCTAssertNil(record.userQuestion)
        XCTAssertTrue(record.error?.contains("questions") == true)
    }

    @MainActor
    func testAnAskUserWhoseRecordIsGoneFailsInsteadOfParking() async {
        var attempted = false
        let finished = expectation(description: "ask_user fails instead of parking")
        var outcome: AskUserInteraction.Outcome?
        Task {
            outcome = await AskUserInteraction.run(
                arguments: self.oneQuestionArguments(),
                recordId: UUID(),
                sessionId: UUID(),
                updateRecord: { _ in
                    attempted = true
                    return false
                },
                announce: { _ in XCTFail("no card can be shown without a record") }
            )
            finished.fulfill()
        }
        await fulfillment(of: [finished], timeout: 2)
        XCTAssertTrue(attempted)
        XCTAssertEqual(outcome?.status, .error)
        XCTAssertTrue(outcome?.resultJSON.contains(AskUserTool.recordUnavailableMessage) == true)
    }

    // MARK: - Card summary

    func testCardSummaryNamesTheFirstQuestionAndCountsTheRest() throws {
        let batch = try parsedFullBatch()
        var record = ToolCallRecord(
            name: "ask_user",
            status: .awaitingInput,
            userQuestion: UserQuestionExchange(batch: batch, outcome: nil)
        )
        XCTAssertEqual(
            AskUserTool.cardSummary(for: record),
            "Which storage backend should the plan use? +3"
        )
        record.userQuestion = UserQuestionExchange(
            batch: UserQuestionBatch(questions: [batch.questions[0]]),
            outcome: nil
        )
        XCTAssertEqual(
            AskUserTool.cardSummary(for: record),
            "Which storage backend should the plan use?"
        )
        XCTAssertNil(AskUserTool.cardSummary(for: ToolCallRecord(name: "file_read")))
    }
}
