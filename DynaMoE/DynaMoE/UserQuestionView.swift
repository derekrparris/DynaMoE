//
//  UserQuestionView.swift
//  DynaMoE
//
//  The operator's half of `ask_user`: renders a parked question batch as an
//  interactive card inside the tool timeline, and the recorded answers once
//  they have been sent.
//
//  The card has three derived states and no stored mode:
//
//    * asking       — the exchange has no outcome and the record is parked on
//                      `.awaitingInput`: every question is a live control and
//                      the footer offers Send answers / Skip.
//    * resolved     — the exchange carries an outcome: the questions render
//                      read-only with the answers that were sent.
//    * interrupted  — the exchange has no outcome and the record is no longer
//                      awaiting input (stopped, interrupted on relaunch): the
//                      questions render read-only with the recorded error.
//
//  The card never mutates the record directly: it calls
//  `UserQuestionCenter.shared.submit`, and the tool loop writes the record.
//  That keeps the transcript model the single source of truth, exactly as the
//  approval card does for `ActionApprovalManager`.
//

import SwiftUI

struct UserQuestionCardView: View {
    @ObservedObject private var zoomManager = AppZoomManager.shared
    let call: ToolCallRecord
    let exchange: UserQuestionExchange

    /// question id -> selected choice ids ("yes"/"no" for yes_no)
    @State private var selections: [String: Set<String>]
    /// question id -> fill-in / free text
    @State private var texts: [String: String]
    @State private var isSubmitting: Bool = false

    init(call: ToolCallRecord, exchange: UserQuestionExchange) {
        self.call = call
        self.exchange = exchange
        var initialSelections: [String: Set<String>] = [:]
        var initialTexts: [String: String] = [:]
        for question in exchange.batch.questions {
            initialSelections[question.id] = []
            initialTexts[question.id] = ""
        }
        _selections = State(initialValue: initialSelections)
        _texts = State(initialValue: initialTexts)
    }

    // MARK: - Derived state

    private var isAsking: Bool {
        exchange.outcome == nil && call.status == .awaitingInput
    }

    private var recordedAnswers: [String: UserQuestionAnswer] {
        guard case .answered(let answers)? = exchange.outcome else { return [:] }
        var map: [String: UserQuestionAnswer] = [:]
        for answer in answers {
            map[answer.id] = answer
        }
        return map
    }

    private var liveAnswers: [UserQuestionAnswer] {
        exchange.batch.questions.compactMap { question in
            UserQuestionBatch.answer(
                for: question,
                selectedChoiceIds: selections[question.id] ?? [],
                freeText: texts[question.id] ?? ""
            )
        }
    }

    private var isComplete: Bool {
        liveAnswers.count == exchange.batch.questions.count
    }

    private var stateChipTitle: String {
        switch exchange.outcome {
        case .answered: return "Answered"
        case .skipped: return "Skipped"
        case .cancelled: return "Not answered"
        case .none: return isAsking ? "Waiting for your answer" : "Not answered"
        }
    }

    private var stateChipColor: Color {
        switch exchange.outcome {
        case .answered: return .green
        case .skipped, .cancelled: return .secondary
        case .none: return isAsking ? .orange : .secondary
        }
    }

    // MARK: - Body

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            ForEach(Array(exchange.batch.questions.enumerated()), id: \.element.id) { index, question in
                questionBlock(question, index: index)
            }
            if isAsking {
                askingFooter
            } else {
                resolvedFooter
            }
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(
                    (isAsking ? Color.orange : Color.primary).opacity(isAsking ? 0.35 : 0.08),
                    lineWidth: 1
                )
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Questions from DynaMoE")
    }

    private var header: some View {
        HStack(spacing: 6) {
            Image(systemName: "questionmark.bubble.fill")
                .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .semibold))
                .foregroundColor(.orange)
            Text("DynaMoE asks")
                .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .semibold))
                .foregroundColor(.primary)
            Text(questionCountText)
                .font(.system(size: max(8.5, 10 * zoomManager.zoomScale), weight: .bold))
                .foregroundColor(.orange)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Color.orange.opacity(0.12))
                .cornerRadius(5)
            Spacer(minLength: 0)
            Text(stateChipTitle)
                .font(.system(size: max(8.5, 10 * zoomManager.zoomScale), weight: .bold))
                .foregroundColor(stateChipColor)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(stateChipColor.opacity(0.12))
                .cornerRadius(5)
        }
    }

    private var questionCountText: String {
        let count = exchange.batch.questions.count
        return count == 1 ? "1 question" : "\(count) questions"
    }

    // MARK: - One question

    private func questionBlock(_ question: UserQuestion, index: Int) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("Question \(index + 1)")
                    .font(.system(size: max(8.5, 9.5 * zoomManager.zoomScale), weight: .bold))
                    .foregroundColor(.secondary)
                if let label = question.label, !label.isEmpty {
                    Text(label)
                        .font(.system(size: max(8.5, 9.5 * zoomManager.zoomScale), weight: .medium))
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.secondary.opacity(0.1))
                        .cornerRadius(4)
                }
                Spacer(minLength: 0)
            }
            Text(question.question)
                .font(.system(size: max(10, 12.5 * zoomManager.zoomScale), weight: .semibold))
                .foregroundColor(.primary)
                .fixedSize(horizontal: false, vertical: true)
            if let description = question.description, !description.isEmpty {
                Text(description)
                    .font(.system(size: max(9.5, 11 * zoomManager.zoomScale)))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if isAsking {
                controls(for: question)
            } else {
                recordedAnswerView(for: question)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.textBackgroundColor).opacity(0.35))
        .cornerRadius(6)
    }

    @ViewBuilder
    private func controls(for question: UserQuestion) -> some View {
        switch question.kind {
        case .yesNo:
            HStack(spacing: 8) {
                yesNoButton(question, id: UserQuestion.yesChoiceId, label: "Yes")
                yesNoButton(question, id: UserQuestion.noChoiceId, label: "No")
                Spacer(minLength: 0)
            }
        case .singleChoice, .multiChoice:
            VStack(alignment: .leading, spacing: 4) {
                ForEach(question.choices) { choice in
                    choiceRow(question, choice: choice)
                }
                freeTextField(for: question, placeholder: "Something else…", multiline: false)
            }
        case .freeText:
            freeTextField(for: question, placeholder: "Your answer…", multiline: true)
        }
    }

    private func isSelected(_ question: UserQuestion, choiceId: String) -> Bool {
        selections[question.id]?.contains(choiceId) ?? false
    }

    private func toggle(_ question: UserQuestion, choiceId: String) {
        guard isAsking else { return }
        var current = selections[question.id] ?? []
        switch question.kind {
        case .multiChoice:
            if current.contains(choiceId) {
                current.remove(choiceId)
            } else {
                current.insert(choiceId)
            }
        case .yesNo:
            current = [choiceId]
        case .singleChoice:
            current = current.contains(choiceId) ? [] : [choiceId]
        case .freeText:
            break
        }
        selections[question.id] = current
    }

    private func yesNoButton(_ question: UserQuestion, id: String, label: String) -> some View {
        let selected = isSelected(question, choiceId: id)
        return Button(action: { toggle(question, choiceId: id) }) {
            HStack(spacing: 5) {
                Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                    .font(.system(size: max(10, 12 * zoomManager.zoomScale)))
                    .foregroundColor(selected ? .orange : .secondary)
                Text(label)
                    .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: selected ? .semibold : .regular))
                    .foregroundColor(.primary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(selected ? Color.orange.opacity(0.12) : Color.secondary.opacity(0.06))
            .cornerRadius(6)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(selected ? Color.orange.opacity(0.4) : Color.primary.opacity(0.06), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private func choiceRow(_ question: UserQuestion, choice: UserQuestionChoice) -> some View {
        let selected = isSelected(question, choiceId: choice.id)
        let isMulti = question.kind == .multiChoice
        let symbol = selected
            ? (isMulti ? "checkmark.square.fill" : "largecircle.fill.circle")
            : (isMulti ? "square" : "circle")
        return Button(action: { toggle(question, choiceId: choice.id) }) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: max(10, 12 * zoomManager.zoomScale)))
                    .foregroundColor(selected ? .orange : .secondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(choice.label)
                        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: selected ? .semibold : .regular))
                        .foregroundColor(.primary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let description = choice.description, !description.isEmpty {
                        Text(description)
                            .font(.system(size: max(9, 10.5 * zoomManager.zoomScale)))
                            .foregroundColor(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(selected ? Color.orange.opacity(0.10) : Color.secondary.opacity(0.05))
            .cornerRadius(6)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(
            [choice.label, choice.description].compactMap { $0 }.joined(separator: ", ")
        )
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private func freeTextField(for question: UserQuestion, placeholder: String, multiline: Bool) -> some View {
        TextField(
            placeholder,
            text: Binding(
                get: { texts[question.id] ?? "" },
                set: { texts[question.id] = $0 }
            ),
            axis: .vertical
        )
        .textFieldStyle(.plain)
        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale)))
        .lineLimit(multiline ? 2...6 : 1...3)
        .padding(6)
        .background(Color(NSColor.textBackgroundColor).opacity(0.6))
        .cornerRadius(6)
        .overlay(
            RoundedRectangle(cornerRadius: 6)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .accessibilityLabel(placeholder)
    }

    // MARK: - Recorded answers

    private func recordedAnswerView(for question: UserQuestion) -> some View {
        Group {
            if let answer = recordedAnswers[question.id] {
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: max(10, 12 * zoomManager.zoomScale)))
                        .foregroundColor(.green)
                    Text(answer.answer)
                        .font(.system(size: max(9.5, 11.5 * zoomManager.zoomScale), weight: .semibold))
                        .foregroundColor(.primary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .padding(7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.green.opacity(0.07))
                .cornerRadius(6)
            } else {
                Text(recordedAnswerFallback)
                    .font(.system(size: max(9.5, 11 * zoomManager.zoomScale)))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var recordedAnswerFallback: String {
        switch exchange.outcome {
        case .skipped:
            return "Skipped"
        case .cancelled:
            return "Not answered"
        case .none:
            return call.error ?? "This question is no longer waiting for an answer."
        case .answered:
            return "No answer recorded."
        }
    }

    // MARK: - Footers

    private var askingFooter: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let title = exchange.batch.confirmTitle, !title.isEmpty {
                Text(title)
                    .font(.system(size: max(10, 12 * zoomManager.zoomScale), weight: .semibold))
                    .foregroundColor(.primary)
            }
            if let description = exchange.batch.confirmDescription, !description.isEmpty {
                Text(description)
                    .font(.system(size: max(9.5, 11 * zoomManager.zoomScale)))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 8) {
                Button(action: sendAnswers) {
                    HStack(spacing: 5) {
                        Image(systemName: "paperplane.fill")
                            .font(.system(size: 9))
                        Text("Send answers")
                            .font(.system(size: max(9.5, 11 * zoomManager.zoomScale), weight: .semibold))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.orange.opacity(isComplete ? 0.9 : 0.3))
                    .foregroundColor(.white)
                    .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .disabled(!isComplete || isSubmitting)
                .help(isComplete
                    ? "Send these answers to DynaMoE so it can finish the plan"
                    : "Answer every question, or skip.")

                Button(action: skipQuestions) {
                    Text("Skip")
                        .font(.system(size: max(9.5, 11 * zoomManager.zoomScale), weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.secondary.opacity(0.1))
                        .foregroundColor(.primary)
                        .cornerRadius(6)
                }
                .buttonStyle(.plain)
                .disabled(isSubmitting)
                .help("Skip these questions: DynaMoE continues with its own assumptions, stated in the plan")

                Spacer(minLength: 0)

                if !isComplete {
                    Text("Answer every question, or skip.")
                        .font(.system(size: max(9, 10.5 * zoomManager.zoomScale)))
                        .foregroundColor(.secondary)
                }
            }
        }
    }

    private var resolvedFooter: some View {
        let symbol: String
        let color: Color
        let title: String
        switch exchange.outcome {
        case .answered:
            symbol = "checkmark.circle.fill"
            color = .green
            title = "Answers sent to the model."
        case .skipped:
            symbol = "forward.end.fill"
            color = .secondary
            title = "Questions skipped."
        case .cancelled:
            symbol = "xmark.circle"
            color = .secondary
            title = "Not answered."
        case .none:
            symbol = "exclamationmark.triangle.fill"
            color = .orange
            title = call.error ?? "This question is no longer waiting for an answer."
        }
        return HStack(spacing: 6) {
            Image(systemName: symbol)
                .font(.system(size: max(9, 11 * zoomManager.zoomScale)))
                .foregroundColor(color)
            Text(title)
                .font(.system(size: max(9, 10.5 * zoomManager.zoomScale)))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
    }

    // MARK: - Actions

    private func sendAnswers() {
        guard isAsking, !isSubmitting, isComplete else { return }
        isSubmitting = true
        UserQuestionCenter.shared.submit(id: call.id, outcome: .answered(liveAnswers))
    }

    private func skipQuestions() {
        guard isAsking, !isSubmitting else { return }
        isSubmitting = true
        UserQuestionCenter.shared.submit(id: call.id, outcome: .skipped)
    }
}
