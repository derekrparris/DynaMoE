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
//  prompt that differs from the shipped default is a deliberate per-profile
//  customization and wins; a profile still holding the shipped default defers
//  to the user default when one has been explicitly saved. With no saved
//  default the shipped profile prompt is used unchanged, so the Coder/Assistant
//  distinction is preserved for anyone who never saved one.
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

    // MARK: - The saved default is what a shipped profile prompt defers to

    func testASavedDefaultReplacesAShippedProfilePrompt() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let saved = "You are a custom persona. Always sign off with a turtle."
        ModelConfig.setUserDefaultSystemPrompt(saved, defaults: defaults)

        let shippedCoder = GenerationProfileSettings.defaultFor(type: .coder).systemPrompt
        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: shippedCoder,
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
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
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(resolved, "You are a bespoke per-profile persona.",
                       "a profile prompt the user customized in Models ▸ Configure Profiles must not be replaced")
    }

    func testWithNoSavedDefaultTheShippedProfilePromptIsUnchanged() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let shippedCoder = GenerationProfileSettings.defaultFor(type: .coder).systemPrompt
        let shippedAssistant = GenerationProfileSettings.defaultFor(type: .assistant).systemPrompt

        XCTAssertEqual(
            ModelConfig.resolvedSystemPrompt(profilePrompt: shippedCoder, type: .coder, defaults: defaults),
            shippedCoder,
            "no saved default must leave the Coder profile prompt alone"
        )
        XCTAssertEqual(
            ModelConfig.resolvedSystemPrompt(profilePrompt: shippedAssistant, type: .assistant, defaults: defaults),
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
        let shippedCoder = GenerationProfileSettings.defaultFor(type: .coder).systemPrompt

        let stored = ModelConfig.profilePromptToStore(
            livePrompt: "global default persona",
            type: .coder,
            modelName: "deepseek-ai/DeepSeek-V4.1-Flash",
            defaults: defaults
        )
        XCTAssertEqual(stored, shippedCoder,
                       "the live user default must not be frozen into the profile as a customization")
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
        XCTAssertEqual(stored, "a prompt the user typed for this profile")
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
        XCTAssertEqual(stored, "whatever is live")
    }

    /// A seeded family profile (Ornith/Qwen/Nanbeige) stores its own shipped
    /// prompt; the resolver must compare against THAT family's shipped prompt,
    /// not the generic one, or a saved default would fail to apply there.
    func testASeededFamilyProfileDefersToTheSavedDefaultToo() {
        let (defaults, suite) = scratchDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        ModelConfig.setUserDefaultSystemPrompt("global default", defaults: defaults)

        let shippedOrnithCoder = GenerationProfileSettings.defaultFor(type: .coder, modelName: "ornith").systemPrompt
        let resolved = ModelConfig.resolvedSystemPrompt(
            profilePrompt: shippedOrnithCoder,
            type: .coder,
            modelName: "mlx-community/ornith-1.5-9b-optiq-4bit",
            defaults: defaults
        )
        XCTAssertEqual(resolved, "global default")
    }
}
