//
//  NemoChonkElementTests.swift
//  DynaMoE
//
//  The numeric element formats the checkpoint stores, and the rounding rules
//  the reference applies to them.
//
//  These are the rules every weight in the model passes through before a dot
//  product sees it: BF16's round-to-nearest-even, E4M3's 3-bit mantissa and
//  ±448 saturation, the UE8M0 block scale, and the E2M1 nibble order. A wrong
//  rule here is not a crash -- it is a plausible number, which is why each one
//  is pinned against the reference's own definition rather than against itself.
//

import XCTest
@testable import DynaMoE

final class NemoChonkElementTests: XCTestCase {

    // MARK: BF16

    func testBF16RoundTripsThroughItsTopHalf() {
        // BF16 is the top half of an F32: the widen is a shift, and the round
        // is the top 16 bits with round-to-nearest-even.
        XCTAssertEqual(NemoChonkElement.bf16ToFloat(0x3F80), 1.0)
        XCTAssertEqual(NemoChonkElement.bf16ToFloat(0xBF80), -1.0)
        XCTAssertEqual(NemoChonkElement.bf16ToFloat(0x0000), 0.0)
        XCTAssertEqual(NemoChonkElement.roundToBF16(1.0), 1.0)
        XCTAssertEqual(NemoChonkElement.roundToBF16(-1.0), -1.0)
        // 1 + 2^-8 is exactly halfway between 1 and 1 + 2^-7; ties to even
        // keeps the even mantissa (1.0).
        XCTAssertEqual(NemoChonkElement.roundToBF16(1.0 + 1.0 / 256), 1.0)
        // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6; ties to even
        // goes up to 1 + 2^-6 (mantissa 2, even).
        XCTAssertEqual(NemoChonkElement.roundToBF16(1.0 + 3.0 / 256), 1.0 + 2.0 / 128)
    }

    func testBF16KeepsNaN() {
        let nan = Float.nan
        let rounded = NemoChonkElement.roundToBF16(nan)
        XCTAssertTrue(rounded.isNaN)
    }

    /// The BF16 widen reads its scalar tail unaligned: a tensor whose bytes start
    /// at an odd address (a real HF row offset) must decode to the right values.
    func testDecodeBF16HandlesAnUnalignedTail() {
        let count = 10 // one SIMD8 group plus a two-value tail
        var storage = [UInt8](repeating: 0, count: 1 + count * 2)
        for i in 0..<count {
            let bits = UInt16(0x3F80) // 1.0
            storage[1 + i * 2] = UInt8(bits & 0xFF)
            storage[1 + i * 2 + 1] = UInt8(bits >> 8)
        }
        let decoded: [Float] = storage.withUnsafeBytes { bytes in
            NemoChonkSnapshotWeights.decodeBF16(
                UnsafeRawPointer(bytes.baseAddress!.advanced(by: 1)), count: count
            )
        }
        XCTAssertEqual(decoded, [Float](repeating: 1.0, count: count))
    }

    // MARK: E4M3

    /// The reference's `e4m3_round` is symmetric: `e4m3_round(-x) ==
    /// -e4m3_round(x)`. The subnormal arm is where a sign bug hides, because
    /// the mantissa is an integer and rounding the SIGNED value then negating
    /// it flips the sign.
    func testE4M3IsSymmetricAboutZero() {
        let probes: [Float] = [
            0, 0.0005, 0.001, 0.001953125, 0.003, 0.0078125, 0.015, 0.015625,
            0.02, 0.1, 0.3, 1.0, 1.5, 7.0, 100, 448, 500,
        ]
        for value in probes {
            let positive = NemoChonkElement.roundToE4M3(value)
            let negative = NemoChonkElement.roundToE4M3(-value)
            XCTAssertEqual(
                negative, -positive,
                "e4m3_round(\(value)) is not symmetric: \(positive) vs \(negative)"
            )
        }
    }

    /// The subnormal range is `m * 2^-9` for `m` in 0...7, and the sign is the
    /// value's own.
    func testE4M3SubnormalsKeepTheirSign() {
        XCTAssertEqual(NemoChonkElement.roundToE4M3(0.001), 0.001953125)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(-0.001), -0.001953125)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(0.0), 0.0)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(-0.0).sign, .minus)
        // The largest subnormal is 7 * 2^-9 = 0.013671875; 0.015625 is the
        // smallest normal (2^-6).
        XCTAssertEqual(NemoChonkElement.roundToE4M3(0.013671875), 0.013671875)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(0.015625), 0.015625)
    }

    /// Saturation at ±448, and the largest finite value is 448 (code 0x7E).
    func testE4M3SaturatesAt448() {
        XCTAssertEqual(NemoChonkElement.roundToE4M3(448), 448)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(500), 448)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(-500), -448)
        XCTAssertEqual(NemoChonkElement.roundToE4M3(1e9), 448)
    }

    /// The encode/decode pair is a round trip on every value the table holds.
    func testE4M3TableAndEncodeAgree() {
        for code in 0..<256 {
            let value = NemoChonkElement.e4m3Table[code]
            if value == 0 { continue }
            XCTAssertEqual(
                NemoChonkElement.encodeE4M3(value), UInt8(code),
                "code \(code) (\(value)) re-encodes to a different code"
            )
        }
    }

    /// A value that is already an E4M3 value is a fixed point of the round.
    func testE4M3RoundIsIdempotent() {
        for code in 0..<256 {
            let value = NemoChonkElement.e4m3Table[code]
            if value == 0 { continue }
            XCTAssertEqual(NemoChonkElement.roundToE4M3(value), value, "code \(code)")
        }
    }

    // MARK: UE8M0

    func testTheE8M0ByteIsAPowerOfTwo() {
        XCTAssertEqual(NemoChonkElement.e8m0ToFloat(0), 0)
        XCTAssertEqual(NemoChonkElement.e8m0ToFloat(127), 1)
        XCTAssertEqual(NemoChonkElement.e8m0ToFloat(128), 2)
        XCTAssertEqual(NemoChonkElement.e8m0ToFloat(126), 0.5)
        XCTAssertEqual(NemoChonkElement.e8m0ToFloat(254), exp2f(127))
        // Byte 255 is 2^128, which overflows Float32 to infinity -- the same
        // answer NumPy's `exp2(255 - 127)` gives, so the table is right and the
        // finite range is 1...254.
        XCTAssertTrue(NemoChonkElement.e8m0ToFloat(255).isInfinite)
        for byte in 1..<255 {
            let value = NemoChonkElement.e8m0ToFloat(UInt8(byte))
            let exponent = log2f(value)
            XCTAssertEqual(exponent, Float(byte - 127), accuracy: 0)
        }
    }

    /// The Triton kernel's rule: the smallest power of two `s` with
    /// `amax / s <= 448`.
    func testTheE8M0ScaleIsTheSmallestPowerOfTwoThatFits() {
        let (byte, scale) = NemoChonkElement.e8m0Scale(amax: 448)
        XCTAssertEqual(byte, 127)
        XCTAssertEqual(scale, 1)
        let (byte2, scale2) = NemoChonkElement.e8m0Scale(amax: 449)
        XCTAssertEqual(byte2, 128)
        XCTAssertEqual(scale2, 2)
        XCTAssertEqual(NemoChonkElement.e8m0Scale(amax: 0).scale, 0)
        XCTAssertEqual(NemoChonkElement.e8m0Scale(amax: 0).e8m0, 0)
        // A positive amax that underflows the exponent still agrees with the
        // table: byte 0 is the table's zero, so its scale is zero too.
        let tiny = NemoChonkElement.e8m0Scale(amax: 1e-38)
        XCTAssertEqual(tiny.e8m0, 0)
        XCTAssertEqual(tiny.scale, 0)
        XCTAssertEqual(tiny.scale, NemoChonkElement.e8m0ToFloat(tiny.e8m0))
        for amax in [Float(1e-38), 0.001, 1, 448, 449, 1e9] {
            let pair = NemoChonkElement.e8m0Scale(amax: amax)
            XCTAssertEqual(
                pair.scale, NemoChonkElement.e8m0ToFloat(pair.e8m0),
                "amax \(amax)"
            )
        }
    }

    // MARK: E2M1

    func testTheE2M1NibbleOrderIsLowThenHigh() {
        // Low nibble = even index, high nibble = odd.
        let (lo, hi) = NemoChonkElement.decodeE2M1Pair(0x21)
        XCTAssertEqual(lo, 0.5, "low nibble 1 is 0.5")
        XCTAssertEqual(hi, 1.0, "high nibble 2 is 1.0")
        let (lo2, hi2) = NemoChonkElement.decodeE2M1Pair(0xF8)
        XCTAssertEqual(lo2, -0.0, "low nibble 8 is -0")
        XCTAssertEqual(lo2.sign, .minus, "low nibble 8 is negative zero, not +0")
        XCTAssertEqual(hi2, -6, "high nibble 15 is -6")
    }

    func testTheE2M1TableIsTheSixteenCodes() {
        let expected: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        XCTAssertEqual(NemoChonkElement.e2m1Table, expected)
        XCTAssertEqual(
            NemoChonkElement.e2m1Table[8].sign, .minus,
            "index 8 is -0.0; Swift's integer `-0` was +0.0"
        )
    }

    /// A packed row dequantizes to the nibble values times the block's e8m0
    /// scale, one scale per 32 logical columns.
    func testAPackedMXFP4RowDequantizesPerBlock() {
        var bytes = [UInt8](repeating: 0, count: 16)
        bytes[0] = 0x21 // 0.5, 1.0
        var scales = [UInt8](repeating: 127, count: 1) // scale 1
        let row = bytes.withUnsafeBufferPointer { b in
            scales.withUnsafeBufferPointer { s in
                NemoChonkElement.dequantizeMXFP4Row(
                    bytes: b.baseAddress!, scales: s.baseAddress!, logicalColumns: 32
                )
            }
        }
        XCTAssertEqual(row[0], 0.5)
        XCTAssertEqual(row[1], 1.0)
        XCTAssertEqual(row[2], 0)
        scales[0] = 128 // scale 2
        let doubled = bytes.withUnsafeBufferPointer { b in
            scales.withUnsafeBufferPointer { s in
                NemoChonkElement.dequantizeMXFP4Row(
                    bytes: b.baseAddress!, scales: s.baseAddress!, logicalColumns: 32
                )
            }
        }
        XCTAssertEqual(doubled[0], 1.0)
        XCTAssertEqual(doubled[1], 2.0)
    }

    /// An odd logical column count takes `(n + 1) / 2` packed bytes (the low
    /// nibble of the last byte is the last value); non-positive counts return
    /// an empty row rather than trapping.
    func testAnOddPackedRowAndANonPositiveCount() {
        let bytes: [UInt8] = [0x21, 0x03] // 0.5, 1.0, 1.5
        let scales: [UInt8] = [127]
        let row = bytes.withUnsafeBufferPointer { b in
            scales.withUnsafeBufferPointer { s in
                NemoChonkElement.dequantizeMXFP4Row(
                    bytes: b.baseAddress!, scales: s.baseAddress!, logicalColumns: 3
                )
            }
        }
        XCTAssertEqual(row, [0.5, 1.0, 1.5])
        XCTAssertEqual(
            bytes.withUnsafeBufferPointer { b in
                scales.withUnsafeBufferPointer { s in
                    NemoChonkElement.dequantizeMXFP4Row(
                        bytes: b.baseAddress!, scales: s.baseAddress!, logicalColumns: 0
                    )
                }
            },
            []
        )
    }

    /// NaN encodes to the format's canonical NaN code, not to zero.
    func testNaNEncodesToTheE4M3NaNAndNotToZero() {
        XCTAssertEqual(NemoChonkElement.encodeE4M3(.nan), 0x7F)
        XCTAssertEqual(NemoChonkElement.encodeE4M3(-.nan), 0x7F)
        XCTAssertEqual(NemoChonkElement.encodeE4M3(0), 0x00)
    }
}

// MARK: - The conformance ledger

/// Phase 8 item 6: the ledger says what it means, and the one unverified rule
/// is named rather than implied.
///
/// The ledger had no test at all: `NemoChonkConformance` is a static table, so
/// nothing could catch a gate flipped to `.verifiedAgainstReference` without
/// the vectors that claim requires, or a `diagnosticLine` that stopped naming
/// the pending rule. `mxfp8Activation` is the ONE gate this port deliberately
/// leaves unverified -- the host forward runs the BF16-dequantized arm, and the
/// activation-quantization difference has not been measured against a reference
/// run -- and the load log has to say so.
final class NemoChonkConformanceTests: XCTestCase {

    func testTheLedgerNamesItsOneUnverifiedRule() {
        XCTAssertEqual(
            NemoChonkConformance.unverified.map(\.name), ["mxfp8Activation"],
            "the ledger's one unverified rule is the MXFP8 activation quantizer"
        )
        XCTAssertEqual(NemoChonkConformance.entries.count, 14)
        XCTAssertEqual(NemoChonkConformance.verified.count, 13)
        XCTAssertFalse(NemoChonkConformance.isVerified("mxfp8Activation"))
        XCTAssertTrue(NemoChonkConformance.isVerified("moeRouting"))
        XCTAssertTrue(NemoChonkConformance.isVerified("promptTemplate"))
        // An UNKNOWN name is not verified: the old form compared an optional
        // (`nil != .unverified` is true), so a typo read as a verified rule.
        XCTAssertFalse(NemoChonkConformance.isVerified("noSuchRule"))
        XCTAssertFalse(NemoChonkConformance.isVerified(""))
    }

    /// The load-log sentence names the pending rule rather than counting it.
    func testTheDiagnosticLineNamesThePendingRule() {
        let line = NemoChonkConformance.diagnosticLine
        XCTAssertTrue(line.contains("mxfp8Activation"), line)
        XCTAssertTrue(line.contains("1 of 14"), line)
        XCTAssertTrue(line.contains("unverified"), line)
    }

    /// Every gate carries a non-empty detail, so the ledger cannot degrade into
    /// a list of names nobody can act on.
    func testEveryGateCarriesADetail() {
        for entry in NemoChonkConformance.entries {
            XCTAssertFalse(entry.name.isEmpty, "a gate with no name cannot be named in the log")
            XCTAssertFalse(entry.detail.isEmpty, "\(entry.name) has no detail")
        }
        XCTAssertEqual(
            Set(NemoChonkConformance.entries.map(\.name)).count,
            NemoChonkConformance.entries.count,
            "two gates share a name, so one of them is invisible to the log"
        )
    }
}
