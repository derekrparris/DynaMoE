//
//  UserDefaultSystemPromptTests.swift
//  DynaMoETests
//
//  "Save as Default" in Settings ▸ Generation writes the User Default System
//  Prompt to UserDefaults, but `applyProfile` used to overwrite the live
//  `systemPrompt` with the profile's stored prompt on every model switch,
//  profile switch, session selection and launch. Every seeded profile stores
//  the SHIPPED prompt, so the saved default was written and then immediately
//  clobbered — the save appeared not to persist.
//
//  `ModelConfig.resolvedSystemPrompt` is the rule that fixes it: a profile
//  flagged as customized (`isSystemPromptCustomized`) is a deliberate
//  per-profile customization and wins; a profile on its shipped prompt defers
//  to the user default when one has been explicitly saved. With no saved
//  default the shipped profile prompt is used unchanged, so the Coder/Assistant
//  distinction is preserved for anyone who never saved one.
//
//  The flag is STORED on the profile rather than re-derived from the prompt
//  text on every resolve: a shipped prompt edited in a later release (the Qwen
//  coder prompt, 478501a) would otherwise turn every existing profile still
//  holding the old text into a "customization" and shadow the saved default.
//  The text comparison is asked once — on save, and when a pre-flag profile is
//  migrated — and the flag is authoritative afterwards.
//
//  Every case builds its own `UserDefaults` suite: the app's own domain is
//  shared with this test host, and a probe that wrote through `.standard`
//  would rewrite the developer's real saved prompt.
//

import XCTest
@testable import DynaMoE

@MainActor
final class UserDefaultSystemPromptTests: XCTestCase {

    private func scratchDefaults() -> (UserDefaults, String) {
        let suite = "UserDefaultSystemPromptTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (defaults, suite)
    }

    /// A directory whose `config.json` has the Nanbeige 4.3 shape but whose
    /// name says nothing about the family — a renamed copy of the checkpoint.
    private func renamedNanbeigeDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("renamed-copy-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config = #"{"model_type":"llama","architectures":["LlamaForCausalLM"],"vocab_size":166912}"#
        try config.write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        return dir
    }

    /// A manager whose storage already holds a profile for `modelId` with
    /// `prompt` and an explicit `isSystemPromptCustomized` flag — the state a
    /// profile saved in an EARLIER release is in after a shipped prompt was
    /// edited. Written straight to storage (not through `saveProfile`, which
    /// would see a prompt change and promote it).
    private func managerWithStoredProfile(
        modelId: String,
        type: ModelProfileType,
        prompt: String,
        isCustomized: Bool
    ) throws -> (ModelProfileManager, UserDefaults, String) {
        let (defaults, suite) = scratchDefaults()
        let key = ModelProfileManager(defaults: defaults).normalizeKey(modelId)
        var settings = GenerationProfileSettings.defaultFor(type: type, modelName: modelId)
        settings.systemPrompt = prompt
        settings.isSystemPromptCustomized = isCustomized
        let stored: [String: [String: GenerationProfileSettings]] = [
            key: [type.rawValue: settings]
        ]
        defaults.set(try JSONEncoder().encode(stored), forKey: "dynamoe_model_profiles_v1")
        // Already seeded, so `seedOfficialProfiles` does not overwrite the
        // stored entry this test is about.
        defaults.set(true, forKey: "dynamoe_seeded_official_profiles_v3")
        return (ModelProfileManager(defaults: defaults), defaults, suite)
    }

    // MARK: - The saved default is what a shipped profile prompt defers to

    func testASavedDefaultReplacesAShippedProfilePrompt() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let saved = "You are a custom persona. Always sign off with a turtle."
        ModelConfig.setUserDefaultSystemPrompt(saved, defaults: defaults)

        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: shippedCoder,
            isCustomized: false,
            defaults: defaults
        )
        XCTAssertEqual(resolved, saved, "a profile still holding the shipped prompt must defer to the saved default")
    }

    func testACustomizedProfilePromptStillWins() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: "You are a bespoke per-profile persona.",
            isCustomized: true,
            defaults: defaults
        )
        XCTAssertEqual(resolved, "You are a bespoke per-profile persona.",
                       "a profile prompt the user customized in Models ▸ Configure Profiles must not be replaced")
    }

    func testWithNoSavedDefaultTheShippedProfilePromptIsUnchanged() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        let shippedAssistant = ModelConfig.shippedProfilePrompt(type: .assistant)

        XCTAssertEqual(
            ModelConfig.resolvedSystemPrompt(profilePrompt: shippedCoder, isCustomized: false, defaults: defaults),
            shippedCoder,
            "no saved default must leave the Coder profile prompt alone"
        )
        XCTAssertEqual(
            ModelConfig.resolvedSystemPrompt(profilePrompt: shippedAssistant, isCustomized: false, defaults: defaults),
            shippedAssistant,
            "no saved default must leave the Assistant profile prompt alone"
        )
    }

    /// The fallback text `getUserDefaultSystemPrompt` answers when nothing was
    /// saved must NOT count as an explicit save, or every profile would lose its
    /// shipped persona on a fresh install.
    func testTheFallbackIsNotAnExplicitSave() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertFalse(ModelConfig.hasUserDefaultSystemPrompt(defaults: defaults))
        XCTAssertEqual(ModelConfig.getUserDefaultSystemPrompt(defaults: defaults), "You are a helpful AI assistant.")

        ModelConfig.setUserDefaultSystemPrompt("   \n  ", defaults: defaults)
        XCTAssertFalse(ModelConfig.hasUserDefaultSystemPrompt(defaults: defaults),
                       "a whitespace-only save is not an explicit default")
    }

    func testSetTrimsAndPersistsAndGetReadsItBack() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("  You are a saved persona.  \n", defaults: defaults)
        XCTAssertTrue(ModelConfig.hasUserDefaultSystemPrompt(defaults: defaults))
        XCTAssertEqual(ModelConfig.getUserDefaultSystemPrompt(defaults: defaults), "You are a saved persona.")
    }

    // MARK: - The flag, not the text, decides on the resolve path

    /// The release-edit hazard the flag exists for.
    ///
    /// A profile saved before a shipped prompt was edited still holds the OLD
    /// text. Re-deriving "is this shipped?" by comparing against the CURRENT
    /// shipped text would call that a customization and shadow the saved
    /// default — reintroducing the bug this PR fixes. The stored flag says
    /// "not customized", and that is what the resolve path reads.
    func testAnOldShippedPromptWithTheFlagClearStillDefers() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let oldShippedText = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        XCTAssertFalse(
            ModelConfig.isShippedProfilePrompt(oldShippedText, type: .coder, modelName: "qwen/qwen3.8-flash-next-fp8"),
            "precondition: the old Qwen coder text is no longer this release's shipped text"
        )

        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: oldShippedText,
            isCustomized: false,
            defaults: defaults
        )
        XCTAssertEqual(resolved, "global default",
                       "a profile whose stored flag says shipped must defer, even if the shipped text has since changed")
    }

    // MARK: - Saving the live settings to a profile must not freeze the default

    /// The Generation tab's Save button writes the live prompt into the active
    /// profile. When the live prompt is just the saved user default (because the
    /// profile was still on its shipped prompt), storing it would turn the
    /// global default into a per-profile customization — and the next time the
    /// user default changes, the frozen copy would win and the save would look
    /// like it did not persist again. The shipped prompt is stored instead.
    func testSavingLiveSettingsToAProfileStoresTheShippedPromptNotTheFrozenDefault() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default persona", defaults: defaults)
        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "global default persona",
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, shippedCoder,
                       "the live user default must not be frozen into the profile as a customization")
        XCTAssertFalse(stored.isCustomized,
                       "a profile that was on its shipped prompt must stay deferring")
    }

    func testSavingACustomizedLivePromptToAProfileStoresItVerbatim() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default persona", defaults: defaults)

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "a prompt the user typed for this profile",
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, "a prompt the user typed for this profile")
        XCTAssertTrue(stored.isCustomized)
    }

    func testWithNoSavedDefaultTheLivePromptIsStoredVerbatim() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "whatever is live",
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, "whatever is live")
        XCTAssertTrue(stored.isCustomized)
    }

    /// Trailing whitespace from the `TextEditor` is not part of a
    /// customization: the stored prompt is trimmed, matching
    /// `setUserDefaultSystemPrompt`.
    func testProfilePromptToStoreTrimsTheStoredPrompt() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "  a prompt the user typed for this profile\n",
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, "a prompt the user typed for this profile")
        XCTAssertTrue(stored.isCustomized)
    }

    /// A live prompt equal to the shipped text is not a customization, even
    /// with no saved default: the profile keeps deferring to the user default.
    func testSavingTheShippedPromptStoresItAsNotCustomized() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        let stored = ModelConfig.profilePromptToStore(
            livePrompt: shippedCoder,
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, shippedCoder)
        XCTAssertFalse(stored.isCustomized)
    }

    // MARK: - The editor save path must not re-derive the flag from stored text

    /// Finding 1: the release-edit hazard through the profile editor.
    ///
    /// The editor loads the STORED profile, so an untouched draft prompt is the
    /// stored text — for a profile saved before a shipped prompt was edited,
    /// the OLD shipped text. Saving an unrelated field (temperature) must not
    /// re-derive the flag from that text and flip the profile to "customized",
    /// which would shadow the saved user default.
    func testAnUnrelatedEditorSaveOfAnOldShippedPromptKeepsTheFlagClear() throws {
        let oldShippedText = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let modelId = "qwen/qwen3.8-flash-next-fp8"
        // A profile saved before the Qwen coder prompt was edited: old text,
        // flag clear.
        let (manager, defaults, suite) = try managerWithStoredProfile(
            modelId: modelId, type: .coder, prompt: oldShippedText, isCustomized: false
        )
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)
        XCTAssertEqual(manager.getProfile(for: modelId, type: .coder).isSystemPromptCustomized, false,
                       "precondition: the stored flag says shipped")

        // The editor loads the stored profile, tweaks temperature, hits Save.
        let stored = manager.getProfile(for: modelId, type: .coder)
        var draft = stored
        draft.temperature = 0.42
        let isCustomized = ModelConfig.profilePromptCustomization(
            draftPrompt: draft.systemPrompt,
            storedPrompt: stored.systemPrompt,
            storedIsCustomized: stored.isSystemPromptCustomized,
            type: .coder,
            modelName: modelId
        )
        XCTAssertFalse(isCustomized,
                       "an untouched prompt must keep the stored flag, not re-derive it from the old text")
        draft.isSystemPromptCustomized = isCustomized
        manager.saveProfile(for: modelId, type: .coder, settings: draft)

        let after = manager.getProfile(for: modelId, type: .coder)
        XCTAssertEqual(after.isSystemPromptCustomized, false,
                       "an unrelated editor save must not flip the profile to customized")
        XCTAssertEqual(after.temperature, 0.42, accuracy: 0.0001)

        // And the profile still defers to the saved user default.
        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: after.systemPrompt,
            isCustomized: after.promptIsCustomized(type: .coder, modelName: modelId),
            defaults: defaults
        )
        XCTAssertEqual(resolved, "global default",
                       "the profile must still defer to the saved default after the editor save")
    }

    /// Finding 1, `applyDraftToActiveSession` half: the live prompt for an
    /// untouched draft of an old-shipped-text profile must be the saved user
    /// default, not the stale shipped text.
    func testApplyingAnUntouchedOldShippedDraftUsesTheSavedDefault() throws {
        let oldShippedText = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let modelId = "qwen/qwen3.8-flash-next-fp8"
        let (manager, defaults, suite) = try managerWithStoredProfile(
            modelId: modelId, type: .coder, prompt: oldShippedText, isCustomized: false
        )
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let stored = manager.getProfile(for: modelId, type: .coder)
        let isCustomized = ModelConfig.profilePromptCustomization(
            draftPrompt: stored.systemPrompt,
            storedPrompt: stored.systemPrompt,
            storedIsCustomized: stored.isSystemPromptCustomized,
            type: .coder,
            modelName: modelId
        )
        let live = ModelConfig.resolvedSystemPrompt(
            profilePrompt: stored.systemPrompt,
            isCustomized: isCustomized,
            defaults: defaults
        )
        XCTAssertEqual(live, "global default",
                       "Apply to Session on an untouched old-shipped draft must use the saved default")
    }

    /// An EDITED prompt in the editor is still classified from its text: equal
    /// to the shipped text is not a customization, anything else is.
    func testAnEditedEditorPromptIsClassifiedFromItsText() {
        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        let storedPrompt = "old stored text"

        XCTAssertFalse(
            ModelConfig.profilePromptCustomization(
                draftPrompt: shippedCoder,
                storedPrompt: storedPrompt,
                storedIsCustomized: true,
                type: .coder
            ),
            "editing the prompt back to the shipped text clears the customization"
        )
        XCTAssertTrue(
            ModelConfig.profilePromptCustomization(
                draftPrompt: "a bespoke persona",
                storedPrompt: storedPrompt,
                storedIsCustomized: false,
                type: .coder
            ),
            "editing the prompt to something else makes it a customization"
        )
    }

    /// The choke point's promotion rule must not undo the editor fix: saving a
    /// profile whose prompt is UNCHANGED from what is stored keeps the stored
    /// flag, even when that text no longer matches the current shipped text.
    func testSavingAnUnchangedOldShippedPromptDoesNotPromoteIt() throws {
        let oldShippedText = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let modelId = "qwen/qwen3.8-flash-next-fp8"
        let (manager, defaults, suite) = try managerWithStoredProfile(
            modelId: modelId, type: .coder, prompt: oldShippedText, isCustomized: false
        )
        defer { defaults.removePersistentDomain(forName: suite) }

        // A save with the same prompt and the flag still clear.
        var again = manager.getProfile(for: modelId, type: .coder)
        again.temperature = 0.5
        manager.saveProfile(for: modelId, type: .coder, settings: again)

        XCTAssertEqual(manager.getProfile(for: modelId, type: .coder).isSystemPromptCustomized, false,
                       "an unchanged prompt must not be promoted to customized")
    }

    /// The promotion rule still fires when the prompt CHANGED to a non-shipped
    /// text with the flag clear: the invariant is enforced at the choke point.
    func testSavingAChangedNonShippedPromptWithTheFlagClearPromotesIt() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let modelId = "qwen/qwen3.8-flash-next-fp8"
        let manager = ModelProfileManager(defaults: defaults)

        var draft = manager.getProfile(for: modelId, type: .coder)
        draft.systemPrompt = "a bespoke persona"
        draft.isSystemPromptCustomized = false
        manager.saveProfile(for: modelId, type: .coder, settings: draft)

        XCTAssertEqual(manager.getProfile(for: modelId, type: .coder).isSystemPromptCustomized, true,
                       "a changed non-shipped prompt with the flag clear must be promoted")
    }

    // MARK: - The banner Save must not drop a customized profile

    /// Finding 2: a customized profile whose live prompt equals the saved user
    /// default must keep its customization. The stored profile is what tells
    /// "the live prompt is the saved default because the profile was on its
    /// shipped prompt" apart from "the live prompt is the saved default because
    /// the user customized the profile to that text".
    func testSavingACustomizedProfileWhoseLivePromptEqualsTheSavedDefaultKeepsTheCustomization() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let modelId = "deepseek-ai/DeepSeek-V4.1-Flash"
        let manager = ModelProfileManager(defaults: defaults)

        // User customizes the profile to "bespoke persona" (flag true).
        var custom = manager.getProfile(for: modelId, type: .coder)
        custom.systemPrompt = "bespoke persona"
        custom.isSystemPromptCustomized = true
        manager.saveProfile(for: modelId, type: .coder, settings: custom)

        // User opens the Generation tab and hits Save as Default.
        ModelConfig.setUserDefaultSystemPrompt("bespoke persona", defaults: defaults)

        // Then hits the banner Save with the live prompt unchanged.
        let storedProfile = manager.getProfile(for: modelId, type: .coder)
        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "bespoke persona",
            type: .coder,
            modelName: modelId,
            storedProfile: storedProfile,
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, "bespoke persona",
                       "the customization must not be discarded")
        XCTAssertTrue(stored.isCustomized,
                      "a customized profile whose live prompt equals the saved default keeps its customization")
    }

    /// The other half of finding 2: a profile still on its shipped prompt whose
    /// live prompt is the saved default still stores the shipped prompt and
    /// keeps deferring.
    func testSavingAShippedProfileWhoseLivePromptEqualsTheSavedDefaultStillDefers() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let modelId = "deepseek-ai/DeepSeek-V4.1-Flash"
        let manager = ModelProfileManager(defaults: defaults)

        ModelConfig.setUserDefaultSystemPrompt("global default persona", defaults: defaults)
        let storedProfile = manager.getProfile(for: modelId, type: .coder)
        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder, modelName: modelId)

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "global default persona",
            type: .coder,
            modelName: modelId,
            storedProfile: storedProfile,
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, shippedCoder)
        XCTAssertFalse(stored.isCustomized,
                       "a profile on its shipped prompt must keep deferring to the saved default")
    }

    /// A profile holding an old shipped text with the flag clear, saved with
    /// the live prompt unchanged, keeps the stored flag and the stored text.
    func testSavingAnUnchangedOldShippedProfileKeepsItsStoredFlagAndText() throws {
        let oldShippedText = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let modelId = "qwen/qwen3.8-flash-next-fp8"
        let (manager, defaults, suite) = try managerWithStoredProfile(
            modelId: modelId, type: .coder, prompt: oldShippedText, isCustomized: false
        )
        defer { defaults.removePersistentDomain(forName: suite) }

        let storedProfile = manager.getProfile(for: modelId, type: .coder)
        let stored = ModelConfig.profilePromptToStore(
            livePrompt: oldShippedText,
            type: .coder,
            modelName: modelId,
            storedProfile: storedProfile,
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, oldShippedText)
        XCTAssertFalse(stored.isCustomized,
                       "an unchanged old shipped prompt must keep the stored flag clear")
    }

    // MARK: - The choke point must compare against the profile the editor LOADED

    /// The release-edit hazard through a FAMILY-MATCHED model.
    ///
    /// `getProfile` answers a local checkpoint that is not one of the seeded
    /// keys (`mlx-community/Qwen3-8B-4bit`) from the seeded family entry under
    /// a DIFFERENT key. `saveProfile` used to look only under
    /// `normalizeKey(modelId)`, find nothing, call the prompt "changed", and
    /// promote the old shipped text to a customization — shadowing the saved
    /// user default on an unrelated editor save. The choke point now compares
    /// against the profile `getProfile` answers with.
    func testAnUntouchedEditorSaveOfAFamilyMatchedOldShippedPromptKeepsTheFlagClear() throws {
        let oldQwenCoder = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        var seeded = GenerationProfileSettings.defaultFor(type: .coder, modelName: "qwen")
        seeded.systemPrompt = oldQwenCoder
        seeded.isSystemPromptCustomized = false
        let stored: [String: [String: GenerationProfileSettings]] = [
            "qwen": [ModelProfileType.coder.rawValue: seeded],
            "qwen/qwen3.8-flash-next-fp8": [ModelProfileType.coder.rawValue: seeded],
            "qwen3.8-flash-next-fp8": [ModelProfileType.coder.rawValue: seeded]
        ]
        defaults.set(try JSONEncoder().encode(stored), forKey: "dynamoe_model_profiles_v1")
        defaults.set(true, forKey: "dynamoe_seeded_official_profiles_v3")

        let manager = ModelProfileManager(defaults: defaults)
        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let modelId = "mlx-community/Qwen3-8B-4bit"
        let before = manager.getProfile(for: modelId, type: .coder)
        XCTAssertEqual(before.systemPrompt, oldQwenCoder, "precondition: family match answers with the old-text profile")
        XCTAssertEqual(before.isSystemPromptCustomized, false, "precondition: stored flag is clear")

        // The editor: load the stored profile, tweak temperature, hit Save.
        var draft = before
        draft.temperature = 0.42
        let isCustomized = ModelConfig.profilePromptCustomization(
            draftPrompt: draft.systemPrompt,
            storedPrompt: before.systemPrompt,
            storedIsCustomized: before.isSystemPromptCustomized,
            type: .coder,
            modelName: modelId
        )
        XCTAssertFalse(isCustomized, "untouched prompt keeps the stored flag")
        draft.isSystemPromptCustomized = isCustomized
        manager.saveProfile(for: modelId, type: .coder, settings: draft)

        let after = manager.getProfile(for: modelId, type: .coder)
        XCTAssertEqual(after.isSystemPromptCustomized, false,
                       "an untouched editor save of a family-matched old shipped prompt must keep the flag clear")
        let liveAfter = ModelConfig.resolvedSystemPrompt(
            profilePrompt: after.systemPrompt,
            isCustomized: after.promptIsCustomized(type: .coder, modelName: modelId),
            defaults: defaults
        )
        XCTAssertEqual(liveAfter, "global default",
                       "after an unrelated editor save the profile must still defer to the saved default")
    }

    /// The same shape for the banner Save (`profilePromptToStore` -> `saveProfile`):
    /// a family-matched profile holding the old shipped text with the flag clear
    /// and no saved default yet must not be promoted by the choke point.
    func testABannerSaveOfAFamilyMatchedOldShippedProfileKeepsTheFlagClear() throws {
        let oldQwenCoder = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        var seeded = GenerationProfileSettings.defaultFor(type: .coder, modelName: "qwen")
        seeded.systemPrompt = oldQwenCoder
        seeded.isSystemPromptCustomized = false
        let stored: [String: [String: GenerationProfileSettings]] = [
            "qwen": [ModelProfileType.coder.rawValue: seeded],
            "qwen/qwen3.8-flash-next-fp8": [ModelProfileType.coder.rawValue: seeded],
            "qwen3.8-flash-next-fp8": [ModelProfileType.coder.rawValue: seeded]
        ]
        defaults.set(try JSONEncoder().encode(stored), forKey: "dynamoe_model_profiles_v1")
        defaults.set(true, forKey: "dynamoe_seeded_official_profiles_v3")

        let manager = ModelProfileManager(defaults: defaults)
        let modelId = "mlx-community/Qwen3-8B-4bit"

        let storedProfile = manager.getProfile(for: modelId, type: .coder)
        let toStore = ModelConfig.profilePromptToStore(
            livePrompt: oldQwenCoder,
            type: .coder,
            modelName: modelId,
            storedProfile: storedProfile,
            defaults: defaults
        )
        XCTAssertEqual(toStore.prompt, oldQwenCoder)
        XCTAssertFalse(toStore.isCustomized, "precondition: the store helper keeps the stored flag")

        var settings = storedProfile
        settings.systemPrompt = toStore.prompt
        settings.isSystemPromptCustomized = toStore.isCustomized
        manager.saveProfile(for: modelId, type: .coder, settings: settings)

        let after = manager.getProfile(for: modelId, type: .coder)
        XCTAssertEqual(after.isSystemPromptCustomized, false,
                       "the choke point must not promote an unchanged old shipped prompt")

        // And a saved default still reaches it.
        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)
        let live = ModelConfig.resolvedSystemPrompt(
            profilePrompt: after.systemPrompt,
            isCustomized: after.promptIsCustomized(type: .coder, modelName: modelId),
            defaults: defaults
        )
        XCTAssertEqual(live, "global default",
                       "the profile must still defer to the saved default after the banner save")
    }

    /// The promotion rule still fires for a family-matched model when the prompt
    /// genuinely CHANGED to a non-shipped text with the flag clear.
    func testAChangedPromptOnAFamilyMatchedModelIsStillPromoted() throws {
        let oldQwenCoder = "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler."
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        var seeded = GenerationProfileSettings.defaultFor(type: .coder, modelName: "qwen")
        seeded.systemPrompt = oldQwenCoder
        seeded.isSystemPromptCustomized = false
        let stored: [String: [String: GenerationProfileSettings]] = [
            "qwen": [ModelProfileType.coder.rawValue: seeded]
        ]
        defaults.set(try JSONEncoder().encode(stored), forKey: "dynamoe_model_profiles_v1")
        defaults.set(true, forKey: "dynamoe_seeded_official_profiles_v3")

        let manager = ModelProfileManager(defaults: defaults)
        let modelId = "mlx-community/Qwen3-8B-4bit"
        var draft = manager.getProfile(for: modelId, type: .coder)
        draft.systemPrompt = "a bespoke persona"
        draft.isSystemPromptCustomized = false
        manager.saveProfile(for: modelId, type: .coder, settings: draft)

        XCTAssertEqual(manager.getProfile(for: modelId, type: .coder).isSystemPromptCustomized, true,
                       "a changed non-shipped prompt with the flag clear must still be promoted")
    }

    // MARK: - Shipped-prompt detection

    /// A seeded family profile (Ornith/Qwen/Nanbeige) stores its own shipped
    /// prompt; the resolver must compare against THAT family's shipped prompt,
    /// not the generic one, or a saved default would fail to apply there.
    func testASeededFamilyProfileDefersToTheSavedDefaultToo() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let shippedOrnithCoder = ModelConfig.shippedProfilePrompt(type: .coder, modelName: "ornith")
        XCTAssertTrue(
            ModelConfig.isShippedProfilePrompt(
                shippedOrnithCoder,
                type: .coder,
                modelName: "mlx-community/ornith-1.5-9b-optiq-4bit"
            )
        )
        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: shippedOrnithCoder,
            isCustomized: false,
            defaults: defaults
        )
        XCTAssertEqual(resolved, "global default")
    }

    /// The path-resolved arm: a renamed Nanbeige copy's shipped prompt is the
    /// NANBEIGE prompt, which the name-only resolution cannot see. Without the
    /// second resolution the profile would look like a customization.
    func testThePathResolvedShippedPromptCountsAsShipped() throws {
        let dir = try renamedNanbeigeDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let shippedByName = ModelConfig.shippedProfilePrompt(type: .coder, modelName: "renamed-copy")
        let shippedByPath = ModelConfig.shippedProfilePrompt(
            type: .coder,
            modelName: "renamed-copy",
            modelPath: dir.path
        )
        XCTAssertNotEqual(shippedByName, shippedByPath,
                          "precondition: the renamed copy's shipped prompt differs from the generic one")

        XCTAssertTrue(
            ModelConfig.isShippedProfilePrompt(
                shippedByPath,
                type: .coder,
                modelName: "renamed-copy",
                modelPath: dir.path
            ),
            "a prompt equal to the path-resolved shipped text is still the shipped default"
        )
    }

    func testProfilePromptToStoreReturnsThePathResolvedShippedPrompt() throws {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let dir = try renamedNanbeigeDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        ModelConfig.setUserDefaultSystemPrompt("global default persona", defaults: defaults)
        let shippedByPath = ModelConfig.shippedProfilePrompt(
            type: .coder,
            modelName: "renamed-copy",
            modelPath: dir.path
        )

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "global default persona",
            type: .coder,
            modelName: "renamed-copy",
            modelPath: dir.path,
            defaults: defaults
        )
        XCTAssertEqual(stored.prompt, shippedByPath,
                       "the stored prompt must be the one this model actually ships")
        XCTAssertFalse(stored.isCustomized)
    }

    /// A cloud address ships the GENERIC prompt, never a local family's — even
    /// when the provider's model id names one (`qwen3-coder` on Zen). A cloud
    /// profile holding the Qwen coder text is therefore a customization.
    func testACloudProfileResolvesToTheGenericPrompt() {
        let genericCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        let qwenCoder = ModelConfig.shippedProfilePrompt(type: .coder, modelName: "qwen")
        XCTAssertNotEqual(genericCoder, qwenCoder, "precondition: the Qwen coder prompt differs from the generic one")

        let cloudId = "cloud-model-zen-qwen3-coder"
        XCTAssertTrue(
            ModelConfig.isShippedProfilePrompt(genericCoder, type: .coder, modelName: cloudId),
            "a cloud profile holding the generic prompt is on its shipped prompt"
        )
        XCTAssertFalse(
            ModelConfig.isShippedProfilePrompt(qwenCoder, type: .coder, modelName: cloudId),
            "a cloud profile must not be answered by a local family's shipped prompt"
        )
    }

    /// Every family `defaultFor` gates on is covered by the migration scan, so
    /// a legacy profile holding that family's shipped text is not misclassified
    /// as a customization. `localFamilyProfileNames` is the one family list;
    /// `defaultFor` is the source of truth for the prompts.
    func testEveryGatedFamilyIsCoveredByTheMigrationScan() {
        for name in GenerationProfileSettings.localFamilyProfileNames {
            for type in ModelProfileType.allCases {
                let shipped = ModelConfig.shippedProfilePrompt(type: type, modelName: name)
                XCTAssertTrue(
                    ModelConfig.isAnyShippedProfilePrompt(shipped, type: type),
                    "\(name) \(type.rawValue) shipped prompt must be in the migration scan"
                )
            }
        }
    }

    /// Incidental whitespace around a shipped prompt is still that prompt.
    func testShippedPromptWithIncidentalWhitespaceCountsAsShipped() {
        let shippedCoder = ModelConfig.shippedProfilePrompt(type: .coder)
        XCTAssertTrue(
            ModelConfig.isShippedProfilePrompt("  \(shippedCoder)\n", type: .coder),
            "leading/trailing whitespace must not turn a shipped prompt into a customization"
        )
    }

    // MARK: - Migration and reset

    /// A profile decoded from storage written before the flag existed gets the
    /// flag filled in once: a prompt equal to ANY shipped text for its type is
    /// not a customization; anything else is.
    func testMigrationFillsTheFlagForLegacyProfiles() throws {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let legacy: [String: [String: GenerationProfileSettings]] = [
            "qwen/qwen3.8-flash-next-fp8": [
                ModelProfileType.coder.rawValue: GenerationProfileSettings(
                    temperature: 1.0, topP: 0.95, minP: 0, topK: 20,
                    repetitionPenalty: 1.0, maxNewTokens: 8192,
                    systemPrompt: "You are an expert software engineer and programming assistant. Provide clear, correct, and high-performance code with minimal filler.",
                    isSystemPromptCustomized: nil
                )
            ],
            "custom/model": [
                ModelProfileType.coder.rawValue: GenerationProfileSettings(
                    temperature: 0.6, topP: 0.95, minP: 0, topK: 20,
                    repetitionPenalty: 1.0, maxNewTokens: 4096,
                    systemPrompt: "You are a bespoke per-profile persona.",
                    isSystemPromptCustomized: nil
                )
            ]
        ]
        defaults.set(try JSONEncoder().encode(legacy), forKey: "dynamoe_model_profiles_v1")
        // Already seeded, so `seedOfficialProfiles` does not overwrite the
        // legacy Qwen entry this test is about.
        defaults.set(true, forKey: "dynamoe_seeded_official_profiles_v3")

        let manager = ModelProfileManager(defaults: defaults)
        let migratedShipped = manager.getProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder)
        XCTAssertEqual(migratedShipped.isSystemPromptCustomized, false,
                       "a legacy profile holding a shipped prompt is not a customization")
        let migratedCustom = manager.getProfile(for: "custom/model", type: .coder)
        XCTAssertEqual(migratedCustom.isSystemPromptCustomized, true,
                       "a legacy profile holding anything else is a customization")
    }

    /// Reset puts the profile back on its shipped prompt, so it defers again.
    func testResetProfileClearsTheCustomizationFlag() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let manager = ModelProfileManager(defaults: defaults)
        var custom = manager.getProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder)
        custom.systemPrompt = "a prompt the user typed for this profile"
        custom.isSystemPromptCustomized = true
        manager.saveProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder, settings: custom)
        XCTAssertEqual(
            manager.getProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder).isSystemPromptCustomized,
            true
        )

        manager.resetProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder)
        XCTAssertEqual(
            manager.getProfile(for: "qwen/qwen3.8-flash-next-fp8", type: .coder).isSystemPromptCustomized,
            false
        )
    }
}
