//
//  ViewImageTool.swift
//  DynaMoE
//
//  `view_image` — lets an agent see a picture it reads itself.
//
//  The user-attachment path already carries pixels into a turn; this is the same
//  channel, opened to the agent. The tool's whole job is to turn a file path into
//  an `ImageAttachmentRef` in the asset store; the harness attaches that ref to
//  the call's `ToolCallRecord`, and the renderer writes the family's placeholder
//  for it (`ToolResultImages`). Nothing here knows which family is loaded.
//
//  The preparation policy is `ImageAttachmentPreparer`'s, not a second copy: the
//  same 1024 px long edge, PNG-for-screenshots, EXIF orientation baked in,
//  metadata stripped, 4 MB cap. One policy means one cost bound, and an agent's
//  picture costs the prompt exactly what a user's does.
//
//  The tool writes NO placeholder into its result text. The placeholder is
//  structural and is inserted by the renderer after sanitization, so a literal
//  one inside a file the model reads stays data.
//

import Foundation
import UniformTypeIdentifiers

/// A tool whose result can carry pictures as well as text.
///
/// Separate from `AgentTool` rather than a fifth tuple element on `execute`:
/// sixteen tools return text only and would have to be edited to say so. The
/// harness asks `as? ImageProducingTool` and takes the attachments when the tool
/// has them.
public protocol ImageProducingTool: AgentTool {
    /// Returns the same tuple `execute` does, plus the images this call produced
    /// in prompt order. `attachments` is empty on every failure path.
    func executeProducingImages(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (
        resultJSON: String,
        stdout: String?,
        stderr: String?,
        isCompleted: Bool,
        attachments: [ImageAttachmentRef]
    )
}

/// Result of the detached prepare-and-store step.
nonisolated private enum ViewImagePreparationOutcome: Sendable {
    case prepared(PreparedImage, ImageAttachmentRef)
    case failed(String)
}

public final class ViewImageTool: ImageProducingTool {

    public let definition = ToolDefinition(
        name: "view_image",
        description: "Opens an image file and shows it to you: the picture becomes part of this conversation, so you can read text in a screenshot, inspect a diagram or chart, or check a rendered UI. Use this instead of guessing what an image contains. The image is downscaled to 1024 px on its long edge. Works with a vision-capable local model or a cloud model marked vision-capable.",
        parameters: [
            "type": AnyCodable("object"),
            "properties": AnyCodable([
                "path": [
                    "type": "string",
                    "description": "Path to the image file to view (absolute, or relative to the workspace)."
                ]
            ]),
            "required": AnyCodable(["path"])
        ]
    )

    public func execute(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool) {
        let full = try await executeProducingImages(
            arguments: arguments, workingDirectory: workingDirectory, maxOutputLength: maxOutputLength
        )
        return (full.resultJSON, full.stdout, full.stderr, full.isCompleted)
    }

    public func executeProducingImages(
        arguments: [String: Any],
        workingDirectory: URL?,
        maxOutputLength: Int
    ) async throws -> (
        resultJSON: String,
        stdout: String?,
        stderr: String?,
        isCompleted: Bool,
        attachments: [ImageAttachmentRef]
    ) {
        func fail(_ message: String, extra: [String: Any]? = nil) -> (
            resultJSON: String, stdout: String?, stderr: String?, isCompleted: Bool, attachments: [ImageAttachmentRef]
        ) {
            let json = AgentHarness.toolErrorJSON(tool: "view_image", error: message, extra: extra)
            return (json, nil, message, false, [])
        }

        guard let rawPath = arguments["path"] as? String,
              !rawPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return fail("Error: missing 'path' parameter in view_image")
        }

        // The same resolver `file_read` uses, so a relative path means the same
        // thing to both tools and `~` expands.
        let url = AgentHarness.resolvePath(rawPath, workingDirectory: workingDirectory)

        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            return fail("Image not found at path: \(url.path)")
        }
        guard !isDirectory.boolValue else {
            return fail("'\(url.path)' is a directory, not an image file.")
        }
        let ext = url.pathExtension.lowercased()
        guard let type = UTType(filenameExtension: ext), type.conforms(to: .image) else {
            return fail(
                "'\(url.lastPathComponent)' is not an image file view_image can open.",
                extra: ["hint": "Supported: png, jpg, jpeg, heic, heif, tiff, gif, webp, bmp."]
            )
        }

        // A session is required to persist the asset: the store lays images out
        // per conversation (`<sessionId>/<attachmentId>.<ext>`) so deleting a
        // conversation deletes its pictures. A caller with no bound session (a
        // test, or a tool run outside a turn) still gets the pixels — they just
        // are not durable, which is the same trade `ImageAttachmentStore` makes
        // when Application Support cannot be resolved.
        let sessionId = AgentHarness.executingSessionId ?? UUID()

        // Decode, re-encode and write off the calling actor: both turn loops
        // call `executeTool` from the main actor, and a large image's ImageIO
        // pass is long enough to stall the UI visibly.
        let outcome: ViewImagePreparationOutcome = await Task.detached(
            priority: .userInitiated
        ) {
            do {
                let prepared = try ImageAttachmentPreparer.prepare(fileURL: url)
                guard let ref = ImageAttachmentStore.shared.write(prepared, sessionId: sessionId) else {
                    return .failed(
                        "The image was read but could not be stored, so it cannot be shown to you."
                    )
                }
                return .prepared(prepared, ref)
            } catch let error as ImageAttachmentError {
                return .failed(
                    error.errorDescription ?? "Could not read \(url.lastPathComponent) as an image."
                )
            } catch {
                return .failed(
                    "Could not read \(url.lastPathComponent) as an image: \(error.localizedDescription)"
                )
            }
        }.value

        let prepared: PreparedImage
        let ref: ImageAttachmentRef
        switch outcome {
        case .prepared(let image, let attachment):
            prepared = image
            ref = attachment
        case .failed(let message):
            return fail(message)
        }

        // The model is told what it is looking at in words as well as pixels: the
        // dimensions are what let it reason about a crop or a coordinate, and the
        // note is what stops it calling view_image again for the same file.
        let json = AgentHarness.toolSuccessJSON(tool: "view_image", data: [
            "path": url.path,
            "width": prepared.pixelWidth,
            "height": prepared.pixelHeight,
            "bytes": prepared.byteCount,
            "note": "The image is now attached to this conversation and visible to you. It is downscaled to at most \(ImageAttachmentPreparer.maxLongEdge) px on its long edge."
        ])
        let readable = "Viewed \(url.lastPathComponent) (\(prepared.pixelWidth)x\(prepared.pixelHeight))."
        return (json, readable, nil, false, [ref])
    }
}
