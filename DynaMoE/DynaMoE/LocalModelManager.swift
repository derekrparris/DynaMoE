//
//  LocalModelManager.swift
//  DynaMoE
//
//  Created by Derek Parris on 8/26/26.
//

import Foundation
import SwiftUI
import Combine

public nonisolated struct DiscoveredModel: Identifiable, Hashable, Codable, Equatable, Sendable {
    public var id: String // Unique identifier (e.g. repoId or snapshot path)
    public var displayName: String // e.g. "Ornith 1.5 35B A3B FP8"
    public var author: String // e.g. "ornith-ai"
    public var repoId: String // e.g. "ornith-ai/Ornith-1.5-35B-A3B-FP8"
    public var snapshotPath: String // Directory containing model snapshot
    public var weightsEntryPath: String // Path to index.json, safetensors, or snapshot folder
    public var sizeBytes: Int64
    public var formattedSize: String
    public var architectureName: String
    public var isMoE: Bool
    public var expertCount: Int?
    public var hasTokenizer: Bool
    public var lastModified: Date
    public var quantization: String?
    public var rawModelType: String?
    public var supportsThinking: Bool
    /// Whether the model's chat template exposes graded thinking levels
    /// (Spark X2.6's `reasoning_effort`: High, Low, or Off). `false` for
    /// models that only have the plain on/off switch.
    public var supportsThinkingLevels: Bool
    /// Whether this model can see images. Populated from the cloud registry for
    /// virtual provider entries and left `false` for local weights: running a
    /// vision tower locally is a separate engine capability, and a false value
    /// makes the composer refuse an attachment with a notice instead of sending
    /// pixels the model would never receive.
    public var supportsVision: Bool

    public init(
        id: String,
        displayName: String,
        author: String,
        repoId: String,
        snapshotPath: String,
        weightsEntryPath: String,
        sizeBytes: Int64,
        formattedSize: String,
        architectureName: String,
        isMoE: Bool,
        expertCount: Int? = nil,
        hasTokenizer: Bool = true,
        lastModified: Date = Date(),
        quantization: String? = nil,
        rawModelType: String? = nil,
        supportsThinking: Bool = false,
        supportsThinkingLevels: Bool = false,
        supportsVision: Bool = false
    ) {
        self.id = id
        self.displayName = displayName
        self.author = author
        self.repoId = repoId
        self.snapshotPath = snapshotPath
        self.weightsEntryPath = weightsEntryPath
        self.sizeBytes = sizeBytes
        self.formattedSize = formattedSize
        self.architectureName = architectureName
        self.isMoE = isMoE
        self.expertCount = expertCount
        self.hasTokenizer = hasTokenizer
        self.lastModified = lastModified
        self.quantization = quantization
        self.rawModelType = rawModelType
        self.supportsThinking = supportsThinking
        self.supportsThinkingLevels = supportsThinkingLevels
        self.supportsVision = supportsVision
    }
}

public class LocalModelManager: ObservableObject {
    public static let shared = LocalModelManager()

    private let defaultModelKey = "DynaMoE_DefaultModelId"
    private let lastUsedModelKey = "DynaMoE_LastUsedModelId"
    private let customPathsKey = "DynaMoE_CustomScanPaths"

    @Published public var discoveredModels: [DiscoveredModel] = []
    @Published public var isScanning: Bool = false
    @Published public var lastScanDate: Date? = nil
    @Published public var defaultModelId: String? {
        didSet {
            UserDefaults.standard.set(defaultModelId, forKey: defaultModelKey)
        }
    }
    @Published public var lastUsedModelId: String? {
        didSet {
            UserDefaults.standard.set(lastUsedModelId, forKey: lastUsedModelKey)
        }
    }
    @Published public var customScanPaths: [String] = [] {
        didSet {
            UserDefaults.standard.set(customScanPaths, forKey: customPathsKey)
        }
    }

    public init() {
        self.defaultModelId = UserDefaults.standard.string(forKey: defaultModelKey)
        self.lastUsedModelId = UserDefaults.standard.string(forKey: lastUsedModelKey)
        self.customScanPaths = UserDefaults.standard.stringArray(forKey: customPathsKey) ?? []
        scanLocalModels()
    }

    // MARK: - Local HuggingFace & Directory Scanning

    public func scanLocalModels() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            DispatchQueue.main.async {
                self.isScanning = true
            }

            var scanned: [DiscoveredModel] = []

            // 1. Resolve Hugging Face hub paths
            var searchRoots: [URL] = []
            
            // Environment overrides
            if let hfHome = ProcessInfo.processInfo.environment["HF_HOME"] {
                let url = URL(fileURLWithPath: hfHome).appendingPathComponent("hub")
                searchRoots.append(url)
            } else if let hfHubCache = ProcessInfo.processInfo.environment["HF_HUB_CACHE"] {
                searchRoots.append(URL(fileURLWithPath: hfHubCache))
            }

            // Standard default: ~/.cache/huggingface/hub
            let homeDir = FileManager.default.homeDirectoryForCurrentUser
            let standardHFCache = homeDir.appendingPathComponent(".cache/huggingface/hub")
            if !searchRoots.contains(where: { $0.path == standardHFCache.path }) {
                searchRoots.append(standardHFCache)
            }

            // User custom paths
            for path in self.customScanPaths {
                let customUrl = URL(fileURLWithPath: path)
                if !searchRoots.contains(where: { $0.path == customUrl.path }) {
                    searchRoots.append(customUrl)
                }
            }

            // 2. Scan each root
            for root in searchRoots {
                guard FileManager.default.fileExists(atPath: root.path) else { continue }
                scanned.append(contentsOf: self.scanDirectory(rootUrl: root))
            }

            // Deduplicate by repoId or snapshotPath
            var uniqueMap: [String: DiscoveredModel] = [:]
            for model in scanned {
                uniqueMap[model.id] = model
            }
            let sortedModels = Array(uniqueMap.values).sorted {
                $0.displayName.localizedCaseInsensitiveCompare($1.displayName) == .orderedAscending
            }

            // Cloud registry entries are resolved HERE, on the scan's own
            // background queue, not inside the main-thread install block: each
            // connected provider answers "is a key stored?" with a Keychain
            // probe (`SecItemCopyMatching`), which is exactly the kind of call
            // that must not run per rescan on the main thread.
            let cloudModels = CloudModelRegistry.makeDiscoveredModels()

            DispatchQueue.main.async {
                var finalModels = sortedModels
                // Surface Apple's system on-device Foundation Model as a virtual
                // registry entry whenever the OS can host it (macOS 26+). It has no
                // snapshot on disk; Apple Intelligence availability is checked
                // live when the model is selected or used. Appended, never
                // prepended: `discoveredModels.first` is the no-preference
                // fallback in `getDefaultOrFirstModel()`, so a weights model
                // must own that slot; a fresh user without a default or
                // last-used choice should not be handed the system model, which
                // may be unavailable. The model picker renders system models in
                // their own leading section regardless of array position.
                if AppleFoundationModelService.isOSCompatible {
                    finalModels.append(AppleFoundationModelService.makeDiscoveredModel())
                }
                // Connected cloud providers surface the same way: virtual
                // entries appended after every local model, for the same
                // reason: `discoveredModels.first` must stay a weights model.
                // Registration comes from each provider's UserDefaults list;
                // see `CloudModelRegistry`.
                finalModels.append(contentsOf: cloudModels)
                self.discoveredModels = finalModels
                self.isScanning = false
                self.lastScanDate = Date()
            }
        }
    }

    private func scanDirectory(rootUrl: URL) -> [DiscoveredModel] {
        var results: [DiscoveredModel] = []
        let fileManager = FileManager.default

        guard let contents = try? fileManager.contentsOfDirectory(
            at: rootUrl,
            includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        for itemUrl in contents {
            let name = itemUrl.lastPathComponent

            // Check if it's a HuggingFace hub repo directory: models--<author>--<model_name>
            if name.hasPrefix("models--") {
                if let model = parseHFHubRepo(repoDirUrl: itemUrl) {
                    results.append(model)
                }
            } else {
                // Check if the directory itself is a direct model snapshot or folder with weights
                if let model = inspectModelDirectory(dirUrl: itemUrl, customRepoId: nil) {
                    results.append(model)
                }
            }
        }

        return results
    }

    private func parseHFHubRepo(repoDirUrl: URL) -> DiscoveredModel? {
        let repoFolderName = repoDirUrl.lastPathComponent
        // Strip "models--"
        let cleanName = String(repoFolderName.dropFirst("models--".count))
        let parts = cleanName.components(separatedBy: "--")
        let author = parts.count > 1 ? parts[0] : "HuggingFace"
        let modelShortName = parts.count > 1 ? parts.dropFirst().joined(separator: "-") : cleanName
        let repoId = "\(author)/\(modelShortName)"

        // Look for snapshots directory
        let snapshotsUrl = repoDirUrl.appendingPathComponent("snapshots")
        guard FileManager.default.fileExists(atPath: snapshotsUrl.path),
              let snapshotFolders = try? FileManager.default.contentsOfDirectory(at: snapshotsUrl, includingPropertiesForKeys: [URLResourceKey.isDirectoryKey, URLResourceKey.contentModificationDateKey], options: .skipsHiddenFiles) else {
            // Check direct folder
            return inspectModelDirectory(dirUrl: repoDirUrl, customRepoId: repoId)
        }

        let validSnapshotFolders = snapshotFolders.filter { url in
            let isDir = (try? url.resourceValues(forKeys: [URLResourceKey.isDirectoryKey]).isDirectory) ?? false
            return isDir && !url.lastPathComponent.hasPrefix(".")
        }

        guard !validSnapshotFolders.isEmpty else { return nil }

        // Sort by most recently modified
        let sortedSnapshots = validSnapshotFolders.sorted {
            let d1 = (try? $0.resourceValues(forKeys: [URLResourceKey.contentModificationDateKey]).contentModificationDate) ?? Date.distantPast
            let d2 = (try? $1.resourceValues(forKeys: [URLResourceKey.contentModificationDateKey]).contentModificationDate) ?? Date.distantPast
            return d1 > d2
        }

        for snapshot in sortedSnapshots {
            if let model = inspectModelDirectory(dirUrl: snapshot, customRepoId: repoId) {
                return model
            }
        }
        return nil
    }

    /// Internal rather than private so `Nanbeige43DiscoveryTests` can exercise
    /// the real scan (arch label, thinking flag, precision label) instead of a
    /// re-implementation of its rules.
    func inspectModelDirectory(dirUrl: URL, customRepoId: String?) -> DiscoveredModel? {
        let fileManager = FileManager.default
        let dirPath = dirUrl.path

        // Check if directory contains valid model weights
        let indexPath = dirUrl.appendingPathComponent("model.safetensors.index.json").path
        // Mistral's consolidated checkpoints spell the index differently. The
        // generic "any .safetensors" arm below would otherwise return the FIRST
        // SHARD as the weights entry, which loads one shard of a 63 GB model
        // and reports a quarter of the tensors.
        let consolidatedIndexPath = dirUrl.appendingPathComponent("consolidated.safetensors.index.json").path
        let singleSafetensors = dirUrl.appendingPathComponent("model.safetensors").path
        let flashMoeJson = dirUrl.appendingPathComponent("model_weights.json").path
        let flashMoeBin = dirUrl.appendingPathComponent("model_weights.bin").path

        var weightsEntryPath: String? = nil

        // The packed form wins only when it is COMPLETE. A directory can hold both
        // an untouched safetensors checkpoint and the leftovers of an interrupted
        // repack; preferring the packed files there loads a model whose expert layer
        // files are empty or truncated, which reads past the end of a mapping instead
        // of failing. `isPackedFormat` checks the layer files, so that state falls
        // back to the checkpoint.
        let packedIsComplete = ExpertRepacker.isPackedFormat(dir: dirUrl)

        if packedIsComplete {
            weightsEntryPath = flashMoeJson
        } else if fileManager.fileExists(atPath: flashMoeJson) {
            print("⚠️ [Discovery] Ignoring \(flashMoeJson): the packed expert files are missing or incomplete, so the safetensors checkpoint is used instead.")
            weightsEntryPath = fileManager.fileExists(atPath: indexPath) ? indexPath : flashMoeBin
        } else if fileManager.fileExists(atPath: flashMoeBin) {
            weightsEntryPath = flashMoeBin
        } else if fileManager.fileExists(atPath: indexPath) {
            weightsEntryPath = indexPath
        } else if fileManager.fileExists(atPath: consolidatedIndexPath) {
            weightsEntryPath = consolidatedIndexPath
        } else if fileManager.fileExists(atPath: singleSafetensors) {
            weightsEntryPath = singleSafetensors
        } else {
            // Check if there are any .safetensors files in directory
            if let files = try? fileManager.contentsOfDirectory(atPath: dirPath) {
                if let firstSafe = files.first(where: { $0.hasSuffix(".safetensors") }) {
                    weightsEntryPath = dirUrl.appendingPathComponent(firstSafe).path
                }
            }
        }

        guard let validWeightsPath = weightsEntryPath else {
            return nil
        }

        // Parse config.json if present
        let configUrl = dirUrl.appendingPathComponent("config.json")
        var architectureName = "Transformer"
        var isMoE = false
        var expertCount: Int? = nil
        var quantization: String? = nil
        var rawModelType: String? = nil

        if fileManager.fileExists(atPath: configUrl.path),
           let data = try? Data(contentsOf: configUrl),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {

            rawModelType = json["model_type"] as? String
            let archs = json["architectures"] as? [String] ?? []
            let archString = archs.first ?? rawModelType ?? ""
            // Gemma 4 nests the decoder config (experts, layers, model_type) under "text_config".
            let textConfig = json["text_config"] as? [String: Any]
            let textType = (textConfig?["model_type"] as? String) ?? ""
            let archLower = archString.lowercased()

            if let numExperts = json["num_experts"] as? Int ?? json["n_routed_experts"] as? Int ?? json["num_local_experts"] as? Int ?? textConfig?["num_experts"] as? Int ?? textConfig?["n_routed_experts"] as? Int {
                isMoE = true
                expertCount = numExperts
            }

            if archString.localizedCaseInsensitiveContains("moe") || (rawModelType?.localizedCaseInsensitiveContains("moe") ?? false) {
                isMoE = true
            }

            let isGemma4 = archLower.contains("gemma4") || (rawModelType?.localizedCaseInsensitiveContains("gemma4") ?? false) || textType.localizedCaseInsensitiveContains("gemma4")
            // Nanbeige 4.3 is `llama`-typed, so `architectures[0]` is
            // "LlamaForCausalLM" and matches no name branch: the family can only
            // be named from the checkpoint's own shape.
            let isNanbeige43 = ModelConfig.isNanbeige43Shape(
                modelType: rawModelType,
                architectures: archs,
                vocabSize: json["vocab_size"] as? Int,
                hiddenSize: json["hidden_size"] as? Int,
                layerCount: json["num_hidden_layers"] as? Int
            )
            let isInkling2 = ModelConfig.isInkling2Identity(
                modelType: rawModelType,
                textModelType: textType,
                architectures: archs
            )
            if isInkling2 {
                architectureName = Inkling2Availability.isRuntimeAvailable
                    ? "Inkling 2 Mini (Loop / RelPos MoE)"
                    : "Inkling 2 Mini (Loop / RelPos MoE, runtime not available)"
            } else if textType.localizedCaseInsensitiveContains("deepseek_v41") || archLower.contains("deepseekv41") || (rawModelType?.localizedCaseInsensitiveContains("deepseek_v41") ?? false) {
                architectureName = DeepSeekV41Availability.isRuntimeAvailable
                    ? "DeepSeek V4.1 Flash (CED / CSA2 MoE)"
                    : "DeepSeek V4.1 Flash (CED / CSA2 MoE, runtime not available)"
            } else if isGemma4 {
                architectureName = isMoE ? "Gemma 4 Hybrid Attention MoE" : "Gemma 4 Hybrid Attention"
            } else if isNanbeige43 {
                // No hardcoded parameter count: identity here is shape-based (a
                // 166,912-row vocabulary, or 7,168 hidden over 52 layers), so a
                // "33B" label would lie about any checkpoint that matched the shape
                // without being this one.
                architectureName = isMoE ? "Dense/MoE Transformer" : "Nanbeige Transformer (Dense)"
            } else if archString.localizedCaseInsensitiveContains("qwen3_5") || archString.localizedCaseInsensitiveContains("ornith") || (rawModelType?.localizedCaseInsensitiveContains("qwen3_5") ?? false) || (rawModelType?.localizedCaseInsensitiveContains("ornith") ?? false) {
                architectureName = isMoE ? "Hybrid SSM-MoE" : "Hybrid SSM-Dense"
            } else if archString.localizedCaseInsensitiveContains("nanbeige") {
                architectureName = isMoE ? "Dense/MoE Transformer" : "Nanbeige Transformer"
            } else if archString.localizedCaseInsensitiveContains("deepseek") {
                architectureName = "DeepSeek MoE (MLA)"
            } else if isMoE {
                architectureName = "Mixture of Experts"
            } else {
                architectureName = "Dense Transformer"
            }

            if let quantConfig = json["quantization_config"] as? [String: Any],
               let quantMethod = quantConfig["quant_method"] as? String {
                quantization = quantMethod.uppercased()
            } else if let quantConfig = json["quantization_config"] as? [String: Any],
                      let bits = quantConfig["bits"] as? Int {
                let mode = quantConfig["mode"] as? String ?? "Affine"
                quantization = "MLX \(bits)-Bit (\(mode.capitalized))"
            } else if let quant = json["quantization"] as? [String: Any],
                      let bits = quant["bits"] as? Int {
                let mode = quant["mode"] as? String ?? "Affine"
                quantization = "MLX \(bits)-Bit (\(mode.capitalized))"
            } else if let dtype = json["torch_dtype"] as? String {
                quantization = Self.dtypeLabel(dtype)
            }

            // DeepSeek V4.1 ships one FP8 recipe for the dense weights and a
            // separate MXFP4 recipe for the routed experts; naming only the
            // dense half would mislead anyone reading the model row.
            if (textType.localizedCaseInsensitiveContains("deepseek_v41")
                || archLower.contains("deepseekv41")
                || (rawModelType?.localizedCaseInsensitiveContains("deepseek_v41") ?? false)),
               let quant = quantization, quant.contains("FP8") {
                quantization = "FP8 + MXFP4 experts"
            }
            // Inkling 2 names its own recipe in `hf_quant_config.json` rather
            // than `quantization_config`, and the two expert layouts (NVFP4 on
            // layers 0...19, MXFP8 on 20...23) are both real. Read the file's
            // parameter groups so the label says what is stored instead of
            // echoing "MODELOPT".
            if isInkling2 {
                var layouts: [String] = []
                var dense: String?
                let quantUrl = dirUrl.appendingPathComponent("hf_quant_config.json")
                if let data = try? Data(contentsOf: quantUrl),
                   let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let model = object["model"] as? [String: Any],
                   let groups = model["parameter_groups"] as? [[String: Any]] {
                    for group in groups {
                        let compute = (group["compute_dtype"] as? String) ?? ""
                        let output = (group["output_dtype"] as? String) ?? ""
                        switch compute.lowercased() {
                        case "nvfp4": layouts.append("NVFP4")
                        case "mxfp8": layouts.append("MXFP8")
                        case "bfloat16" where output.lowercased() == "bfloat16":
                            dense = dense ?? "BF16"
                        default: break
                        }
                    }
                }
                if !layouts.isEmpty {
                    let unique = Array(Set(layouts)).sorted()
                    quantization = (dense ?? "BF16") + " + " + unique.joined(separator: " / ") + " experts"
                } else if quantization == nil, let dtype = json["dtype"] as? String ?? json["torch_dtype"] as? String {
                    quantization = Self.dtypeLabel(dtype)
                }
            }
        }

        // Mistral 5 Nano (NemoChonk) ships NO config.json: its snapshot carries
        // `params.json` and `tekken.json`. Without this arm the row would read
        // "Dense Transformer" with no precision label and no tokenizer, and the
        // send path would refuse every turn.
        let isNemoChonk = ModelConfig.isNemoChonkDirectory(dirUrl)
        if isNemoChonk, let nemoConfig = try? NemoChonkConfig.decode(
            contentsOf: dirUrl.appendingPathComponent("params.json")
        ) {
            architectureName = NemoChonkAvailability.isRuntimeAvailable
                ? "Mistral 5 Nano (Wide-Residual GDP + DSA MoE)"
                : "Mistral 5 Nano (Wide-Residual GDP + DSA MoE, runtime not available)"
            isMoE = true
            expertCount = nemoConfig.moe.numExperts
            rawModelType = "mistral_large5"
            // The checkpoint's own recipe: BF16 dense weights with UE8M0 block
            // scales converted to MXFP8 at load, and packed MXFP4 routed
            // experts. Naming only the dense half would mislead anyone reading
            // the row.
            quantization = "MXFP8 + MXFP4 experts"
        }

        // A dense repack replaces the precision the row would otherwise report
        // from `torch_dtype`, which describes the checkpoint on disk and not what
        // the engine actually reads.
        if let repacked = DenseRepacker.quantizedFormat(dir: dirUrl) {
            quantization = repacked.displayName
        }

        let tokPath = dirUrl.appendingPathComponent("tokenizer.json").path
        // A Mistral snapshot's tokenizer is `tekken.json`, not `tokenizer.json`.
        // The row's `hasTokenizer` gates the send path, so a NemoChonk snapshot
        // must answer true for its own tokenizer file.
        let tekkenPath = dirUrl.appendingPathComponent("tekken.json").path
        let hasTokenizer = fileManager.fileExists(atPath: tokPath)
            || (isNemoChonk && fileManager.fileExists(atPath: tekkenPath))

        // Compute total size of snapshot files
        // Compute total size of snapshot files
        let (totalBytes, modDate) = calculateDirectorySizeAndModDate(dirUrl: dirUrl)

        // Generate clean display name and repo identifier
        let repoId = customRepoId ?? dirUrl.lastPathComponent
        let displayName = formatDisplayName(repoId: repoId)
        let author = repoId.contains("/") ? repoId.components(separatedBy: "/")[0] : "Local"

        let formattedSize = ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)

        // Check if model supports thinking / reasoning (pre-computed on background scanning thread).
        // One detector, shared with the engine's prompt assembly: the local
        // name list this used to carry could not see a renamed copy, and could
        // disagree with the toggle the turn actually renders.
        let supportsThinking = ModelConfig.supportsThinking(
            config: ModelConfig.load(from: dirUrl),
            modelName: repoId,
            modelPath: dirPath
        )

        // Graded thinking levels (Spark X2.6 `reasoning_effort`): sniff the
        // model's own chat template, on this background scanning thread.
        let supportsThinkingLevels = ModelConfig.supportsThinkingLevels(modelPath: dirPath)
        // Vision: only a family with a tower whose weights are actually present, so
        // the composer's attachment button reflects this snapshot rather than a
        // hardcoded family list.
        let supportsVision = ModelConfig.supportsVision(modelPath: dirPath)

        return DiscoveredModel(
            id: repoId,
            displayName: displayName,
            author: author,
            repoId: repoId,
            snapshotPath: dirPath,
            weightsEntryPath: validWeightsPath,
            sizeBytes: totalBytes,
            formattedSize: formattedSize,
            architectureName: architectureName,
            isMoE: isMoE,
            expertCount: expertCount,
            hasTokenizer: hasTokenizer,
            lastModified: modDate,
            quantization: quantization,
            rawModelType: rawModelType,
            supportsThinking: supportsThinking,
            supportsThinkingLevels: supportsThinkingLevels,
            supportsVision: supportsVision
        )
    }

    /// A `torch_dtype` rendered the way the rest of the UI spells precisions
    /// ("BF16"), instead of echoing the checkpoint's raw "bfloat16".
    nonisolated static func dtypeLabel(_ raw: String) -> String {
        switch raw.lowercased() {
        case "bfloat16": return "BF16"
        case "float16", "half": return "FP16"
        case "float32", "float": return "FP32"
        case "float8_e4m3fn", "float8_e4m3fnuz": return "FP8 (E4M3)"
        case "float8_e5m2", "float8_e5m2fnuz": return "FP8 (E5M2)"
        default: return raw.uppercased()
        }
    }

    private func formatDisplayName(repoId: String) -> String {
        let nameOnly = repoId.contains("/") ? repoId.components(separatedBy: "/").dropFirst().joined(separator: "/") : repoId
        // Replace dashes and underscores with spaces for clean readability
        var formatted = nameOnly.replacingOccurrences(of: "-", with: " ").replacingOccurrences(of: "_", with: " ")
        // Remove duplicate spaces
        formatted = formatted.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
        return formatted
    }

    private func calculateDirectorySizeAndModDate(dirUrl: URL) -> (Int64, Date) {
        let fileManager = FileManager.default
        var totalSize: Int64 = 0
        var latestDate: Date = Date.distantPast

        guard let enumerator = fileManager.enumerator(
            at: dirUrl,
            includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            return (0, Date())
        }

        for case let fileUrl as URL in enumerator {
            guard let values = try? fileUrl.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey, .isSymbolicLinkKey]) else { continue }
            
            if let date = values.contentModificationDate, date > latestDate {
                latestDate = date
            }

            // If it's a symlink (as HuggingFace blobs are), resolve destination size
            if values.isSymbolicLink == true {
                if let destinationPath = try? fileManager.destinationOfSymbolicLink(atPath: fileUrl.path) {
                    let fullDestUrl = fileUrl.deletingLastPathComponent().appendingPathComponent(destinationPath)
                    if let destValues = try? fullDestUrl.resourceValues(forKeys: [.fileSizeKey]),
                       let size = destValues.fileSize {
                        totalSize += Int64(size)
                    }
                }
            } else if let size = values.fileSize {
                totalSize += Int64(size)
            }
        }

        if latestDate == Date.distantPast {
            latestDate = Date()
        }

        return (totalSize, latestDate)
    }

    // MARK: - Model Preferences

    public func setDefaultModel(id: String?) {
        self.defaultModelId = id
    }

    public func setLastUsedModel(id: String) {
        self.lastUsedModelId = id
    }

    public func getModel(byId id: String) -> DiscoveredModel? {
        return discoveredModels.first(where: { $0.id == id || $0.repoId == id || $0.snapshotPath == id || $0.weightsEntryPath == id })
    }

    public func getDefaultOrFirstModel() -> DiscoveredModel? {
        if let defaultId = defaultModelId, let model = getModel(byId: defaultId) {
            return model
        }
        if let lastId = lastUsedModelId, let model = getModel(byId: lastId) {
            return model
        }
        return discoveredModels.first
    }
}
