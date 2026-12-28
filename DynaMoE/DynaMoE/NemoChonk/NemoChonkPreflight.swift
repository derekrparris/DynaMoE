//
//  NemoChonkPreflight.swift
//  DynaMoE
//
//  What a Mistral 5 Nano snapshot must contain before a turn may start.
//
//  Three questions, all answered from the snapshot directory alone (no weights
//  are read, no mmap is opened):
//
//    * Is the checkpoint complete? A half-written download is PRESENT and has a
//      plausible size; only the offsets a shard's own header declares can tell
//      it from a finished file.
//    * Does the vision tower's weight set exist? `supportsVision` asks this so
//      the composer's attachment button never advertises a picture the load
//      refuses.
//    * Does this prompt fit, and how much reply is left? A prompt past the
//      provisioned cache is a REQUEST-SHAPE problem, not engine state: it must
//      reach the caller as `promptTooLong` (400 + context_length_exceeded), not
//      as `engineNotReady` (503, which tells an SDK to retry).
//

import Foundation

nonisolated public enum NemoChonkPreflightError: Error, Equatable, CustomStringConvertible {
    case promptTooLong(promptTokens: Int, available: Int)
    case emptyPrompt

    public var description: String {
        switch self {
        case .promptTooLong(let prompt, let available):
            return "⚠️ Mistral 5 Nano needs \(prompt) positions for this prompt but its cache was provisioned for \(available) positions and the last one is reserved for the first sampled token; shorten the prompt or the attachments."
        case .emptyPrompt:
            return "⚠️ Mistral 5 Nano received a prompt that tokenized to 0 tokens."
        }
    }
}

nonisolated public struct NemoChonkPreflight: Sendable, Equatable {

    /// The reply budget a prompt leaves, or a refusal naming the prompt.
    ///
    /// `contextLength` is what the KV cache was provisioned for (the memory
    /// plan's answer, not the checkpoint's 1M declaration). The last prompt
    /// position's logits are the first draw, so a prompt that exactly fills the
    /// cache has nowhere to put its first sampled token, and a prompt one
    /// position short can generate exactly one token (the runner refuses only
    /// when `promptTokenIds.count + generated.count >= limit`, so it does not
    /// reserve a second position beyond that).
    public static func check(
        promptTokens: Int,
        contextLength: Int,
        requestedReplyTokens: Int
    ) throws -> Int {
        guard promptTokens > 0 else { throw NemoChonkPreflightError.emptyPrompt }
        // Overflow-guarded: `contextLength - promptTokens` traps on an
        // `Int.min` prompt or a huge context, and these are request numbers.
        let (afterPrompt, underflow) = contextLength.subtractingReportingOverflow(promptTokens)
        let available = underflow ? Int.min : afterPrompt
        guard available > 0 else {
            throw NemoChonkPreflightError.promptTooLong(
                promptTokens: promptTokens, available: contextLength
            )
        }
        // A caller that asked for ZERO reply tokens gets zero: `max(1, ...)`
        // forced one, which is a reply the request did not ask for.
        return min(max(0, requestedReplyTokens), available)
    }

    /// The snapshot's safetensors index, in the order the loader resolves it.
    ///
    /// The Rust loader checks `model.safetensors.index.json` BEFORE the
    /// consolidated spelling (`resolve_model_index`), so every preflight that
    /// reads the index has to read the same one or it answers about a
    /// different set of shards than the loader opens. One helper, so the two
    /// callers cannot drift apart again.
    static func indexURL(in snapshotDir: URL) -> URL? {
        for candidate in ["model.safetensors.index.json", "consolidated.safetensors.index.json"] {
            let url = snapshotDir.appendingPathComponent(candidate)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    /// The vision tower's required tensor names, keyed by the block count the
    /// config declares. A tower is present only when EVERY block's four
    /// projections and two norms are in the snapshot, plus the patch
    /// convolution, the pre-norm and the adapter.
    public static func visionTowerIsPresent(snapshotDir: URL, blockCount: Int) -> Bool {
        guard blockCount > 0 else { return false }
        // The SAME index the loader opens, in the same order: `shardIssues`
        // checks `model.safetensors.index.json` first because the Rust loader
        // does (`resolve_model_index`). Reading only the consolidated spelling
        // reported "no vision tower" for a snapshot with the standard HF index
        // name that the loader opens fine.
        guard let indexUrl = indexURL(in: snapshotDir),
              let data = try? Data(contentsOf: indexUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = json["weight_map"] as? [String: Any] else {
            return false
        }
        let names = Set(weightMap.keys)
        // A name in the index is not a tensor on disk: a half-finished download
        // has the index before the shard files. Require the file each tensor
        // names to exist too, the same rule DeepSeek V4.1's
        // `directoryHasTower` applies.
        var shardExists: [String: Bool] = [:]
        func isBacked(_ name: String) -> Bool {
            guard names.contains(name), let shard = weightMap[name] as? String,
                  !shard.isEmpty else { return false }
            if let known = shardExists[shard] { return known }
            let exists = FileManager.default.fileExists(
                atPath: snapshotDir.appendingPathComponent(shard).path
            )
            shardExists[shard] = exists
            return exists
        }
        let required = [
            "vision_encoder.patch_conv.weight",
            "vision_encoder.ln_pre.weight",
            "vision_language_adapter.w_in.weight",
            "vision_language_adapter.w_out.weight",
            "pre_mm_projector_norm.weight",
            "patch_merger.merging_layer.weight",
        ]
        for name in required where !isBacked(name) { return false }
        for block in 0..<blockCount {
            let prefix = "vision_encoder.transformer.layers.\(block)."
            for leaf in [
                "attention.wq.weight", "attention.wk.weight",
                "attention.wv.weight", "attention.wo.weight",
                "attention_norm.weight", "ffn_norm.weight",
                "feed_forward.w1.weight", "feed_forward.w2.weight",
                "feed_forward.w3.weight",
            ] where !isBacked(prefix + leaf) {
                return false
            }
        }
        return true
    }

    /// Shard-level problems a truncated download leaves behind: a shard whose
    /// file is shorter than its own header's data offsets declare, or a header
    /// entry that is not a well-formed tensor record.
    ///
    /// Returns one sentence per problem and an empty array when every shard is
    /// complete. There is no nil: a missing index or a malformed header is
    /// itself reported as an issue, because "nothing to check" is not
    /// "everything is fine".
    public static func shardIssues(snapshotDir: URL) -> [String] {
        guard let indexUrl = indexURL(in: snapshotDir),
              let data = try? Data(contentsOf: indexUrl),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = json["weight_map"] as? [String: Any] else {
            return ["the safetensors index is missing or unreadable"]
        }
        var shardSet: Set<String> = []
        var issues: [String] = []
        for (name, value) in weightMap {
            guard let shard = value as? String else {
                issues.append("the shard for \(name) is not a file name")
                continue
            }
            shardSet.insert(shard)
        }
        let shards = shardSet.sorted()
        guard !shards.isEmpty else {
            return issues.isEmpty ? ["the index names no shards"] : issues
        }
        for shard in shards {
            // The shard name comes from the index file, which is downloaded
            // data: refuse anything that is not one plain file name in the
            // snapshot directory rather than following `../` out of it.
            if shard.isEmpty || shard == "." || shard == ".."
                || shard.contains("/") || shard.contains("\\")
                || (shard as NSString).lastPathComponent != shard {
                issues.append("\(shard) is not a plain shard file name")
                continue
            }
            let url = snapshotDir.appendingPathComponent(shard)
            // A hub snapshot's shard is a SYMLINK into `../../blobs/<hash>`.
            // `attributesOfItem` reports the LINK's own size (76 bytes: the
            // target path), not the blob's, so the size has to come from the
            // resolved file or every complete snapshot reads as truncated.
            let resolved = url.resolvingSymlinksInPath()
            // The resolved target must still be inside the snapshot's own hub
            // directory, or a blob in the hub's OWN blobs store that the
            // snapshot links to. The old test was a bare string prefix
            // (`hasPrefix(snapshotResolved)`) plus `contains("/blobs")`: a
            // sibling directory sharing the prefix, or any path with `/blobs/`
            // anywhere in its parent, passed. Compare PATH COMPONENTS, and
            // derive the blobs directories from the snapshot's own hub layout.
            //
            // There are TWO blobs directories in the cache layout this app runs
            // against: the repo's own (`<repo>/blobs/<sha>`, which holds the
            // snapshot's symlinks) and the content-addressed store those entries
            // link to (`<hub>/blobs/<two hex>/<sha>`, the actual file). Both are
            // the hub's own store; a sibling of the snapshot is not.
            let snapshotResolved = snapshotDir.resolvingSymlinksInPath()
            let resolvedPath = resolved.standardizedFileURL.path
            let snapshotPath = snapshotResolved.standardizedFileURL.path
            func isInside(_ path: String, _ root: String) -> Bool {
                path == root || path.hasPrefix(root + "/")
            }
            let insideSnapshot = isInside(resolvedPath, snapshotPath)
            let repoRoot = snapshotResolved
                .deletingLastPathComponent()   // snapshots
                .deletingLastPathComponent()   // the repo directory
            let repoBlobsPath = repoRoot.appendingPathComponent("blobs")
                .standardizedFileURL.path
            // The hub-global CAS store sits beside the `models--...` repo
            // directories (`<hub>/blobs/<two hex>/<sha>`); only look for it when
            // the snapshot really is in a hub repo.
            let hubBlobsPath: String? = repoRoot.lastPathComponent.hasPrefix("models--")
                ? repoRoot.deletingLastPathComponent()
                    .appendingPathComponent("blobs").standardizedFileURL.path
                : nil
            let insideOwnBlobs = isInside(resolvedPath, repoBlobsPath)
                || (hubBlobsPath.map { isInside(resolvedPath, $0) } ?? false)
            if !insideSnapshot && !insideOwnBlobs {
                issues.append("\(shard) resolves outside the snapshot directory")
                continue
            }
            guard let attributes = try? FileManager.default.attributesOfItem(atPath: resolved.path),
                  let size = attributes[.size] as? NSNumber else {
                issues.append("\(shard) is missing")
                continue
            }
            let fileSize = size.int64Value
            guard let handle = try? FileHandle(forReadingFrom: resolved) else {
                issues.append("\(shard) cannot be opened")
                continue
            }
            defer { try? handle.close() }
            guard let headerLengthData = try? handle.read(upToCount: 8),
                  headerLengthData.count == 8 else {
                issues.append("\(shard) is too short to hold a safetensors header")
                continue
            }
            let headerLength = headerLengthData.withUnsafeBytes {
                $0.loadUnaligned(as: UInt64.self)
            }
            guard headerLength > 0, headerLength < 1 << 30 else {
                issues.append("\(shard) declares an implausible header length \(headerLength)")
                continue
            }
            guard let headerData = try? handle.read(upToCount: Int(headerLength)),
                  headerData.count == Int(headerLength) else {
                issues.append("\(shard) header is truncated")
                continue
            }
            guard let header = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
                issues.append("\(shard) header is not JSON")
                continue
            }
            var maxEnd: Int64 = 0
            for (name, value) in header where name != "__metadata__" {
                guard let info = value as? [String: Any] else {
                    issues.append("\(shard) tensor '\(name)' is not a JSON object")
                    continue
                }
                guard let rawOffsets = info["data_offsets"] else {
                    issues.append("\(shard) tensor '\(name)' has no data_offsets")
                    continue
                }
                guard let offsets = rawOffsets as? [Any], offsets.count == 2 else {
                    issues.append("\(shard) tensor '\(name)' has malformed data_offsets")
                    continue
                }
                // BOTH ends are checked, and each must be an exact,
                // non-negative integer: `NSNumber.int64Value` WRAPS an
                // out-of-range double (2^64-1 becomes -1) and truncates a
                // fractional 1.5, while a missing/non-numeric entry or a
                // negative start used to be skipped silently and the shard
                // reported complete. A boolean bridges to NSNumber too and is
                // rejected by its CF type.
                var bounds: [Int64] = []
                var malformed = false
                for (index, element) in offsets.enumerated() {
                    guard let number = element as? NSNumber,
                          CFGetTypeID(number) != CFBooleanGetTypeID() else {
                        issues.append(
                            "\(shard) tensor '\(name)' declares a non-numeric data offset at index \(index)"
                        )
                        malformed = true
                        break
                    }
                    let raw = number.doubleValue
                    guard raw.isFinite, raw >= 0, raw <= Double(Int64.max),
                          let exact = Int64(exactly: raw) else {
                        issues.append(
                            "\(shard) tensor '\(name)' declares an unrepresentable data offset \(raw)"
                        )
                        malformed = true
                        break
                    }
                    bounds.append(exact)
                }
                if malformed { continue }
                guard bounds[0] <= bounds[1] else {
                    issues.append(
                        "\(shard) tensor '\(name)' has inverted data_offsets [\(bounds[0]), \(bounds[1])]"
                    )
                    continue
                }
                maxEnd = max(maxEnd, bounds[1])
            }
            let (headerEnd, headerOverflow) = Int64(headerLength).addingReportingOverflow(8)
            let (declared, declaredOverflow) = headerEnd.addingReportingOverflow(maxEnd)
            guard !headerOverflow, !declaredOverflow else {
                issues.append("\(shard) declares offsets that overflow")
                continue
            }
            if fileSize < declared {
                issues.append("\(shard) is \(fileSize) bytes but its header declares \(declared)")
            }
        }
        return issues
    }
}
