//
//  NemoChonkElement.swift
//  DynaMoE
//
//  The numeric element formats a Mistral 5 Nano checkpoint stores, and the
//  rounding rules the reference applies to them.
//
//  Four formats appear in the checkpoint:
//
//    * BF16  -- dense weights, norms, embeddings, the unembedding.
//    * F32   -- `qscale_weight` (a power-of-two block scale) and `router_biases`.
//    * E4M3  -- the MXFP8 value format the dense projections are converted to
//               at load, with a UE8M0 block-32 scale.
//    * E2M1  -- the MXFP4 value format the routed experts are stored in, packed
//               two nibbles per byte (low nibble = even index), with an e8m0
//               block-32 scale.
//
//  Every rounding here is round-to-nearest-even, which is what the reference's
//  `.to(torch.float8_e4m3fn)` / `.to(torch.bfloat16)` do. A truncating round
//  would drift by a full ULP per element and show up as a logit difference
//  that looks like a graph bug.
//

import Foundation

nonisolated public enum NemoChonkElement {

    // MARK: BF16

    /// Widens a BF16 bit pattern to Float32. BF16 is the top half of an F32, so
    /// the widen is a shift and not a conversion.
    @inline(__always)
    public static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    /// Rounds a Float32 to BF16 (round-to-nearest-even) and returns the bit
    /// pattern.
    @inline(__always)
    public static func floatToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            // NaN: keep it a NaN, quieted.
            return UInt16((bits >> 16) | 0x0040)
        }
        let rounding = 0x7FFF + ((bits >> 16) & 1)
        return UInt16((bits &+ rounding) >> 16)
    }

    /// Rounds a Float32 to BF16 and back to Float32.
    @inline(__always)
    public static func roundToBF16(_ value: Float) -> Float {
        bf16ToFloat(floatToBF16(value))
    }

    // MARK: E4M3 (MXFP8 value format)

    /// The largest finite E4M3 value.
    public static let e4m3Max: Float = 448.0

    /// Rounds a Float32 to the nearest E4M3 value (round-to-nearest-even),
    /// saturating at ±448.
    ///
    /// E4M3 is 1 sign, 4 exponent (bias 7), 3 mantissa. Normal values are
    /// `(1 + m/8) * 2^(e-7)` for e in 1...14, plus the e=15 range up to 448
    /// (m=6); subnormals are `m * 2^-9` for e=0.
    ///
    /// Bit manipulation, not `log2`/`exp2f`: the MXFP8 load-time conversion
    /// calls this once per weight element (1.2 G of them), and a transcendental
    /// pair per element is the whole cost of opening the checkpoint.
    public static func roundToE4M3(_ value: Float) -> Float {
        let bits = value.bitPattern
        let sign = bits & 0x8000_0000
        let magnitude = bits & 0x7FFF_FFFF
        if magnitude > 0x7F80_0000 { return value } // NaN stays NaN
        if magnitude >= 0x43E0_0000 { return Float(bitPattern: sign | 0x43E0_0000) } // >= 448
        if magnitude < 0x3C80_0000 {
            // Subnormal range: below 2^-6. `|value| * 512` is exact, so the
            // nearest-even integer is the E4M3 subnormal code. The MAGNITUDE is
            // what rounds: rounding the signed value gave a negative mantissa
            // and then negated it again, so every negative subnormal came back
            // POSITIVE (measured: 1.5-2.8% of the down-projection weights).
            let m = (abs(value) * 512).rounded(.toNearestOrEven)
            if m == 0 { return Float(bitPattern: sign) }
            if m >= 8 { return Float(bitPattern: sign | 0x3C80_0000) } // 2^-6
            let magnitude = m * 0.001953125 // m * 2^-9
            return sign != 0 ? -magnitude : magnitude
        }
        // Normal range: round the mantissa to 3 bits (round-to-nearest-even).
        var e = Int((magnitude >> 23) & 0xFF) - 127
        let mantissa = magnitude & 0x7F_FFFF
        let top3 = mantissa >> 20
        let rest = mantissa & 0xF_FFFF
        var m = top3
        if rest > 0x8_0000 || (rest == 0x8_0000 && (top3 & 1) == 1) { m += 1 }
        if m == 8 { m = 0; e += 1 }
        if e > 8 || (e == 8 && m > 6) { return Float(bitPattern: sign | 0x43E0_0000) }
        // (1 + m/8) * 2^e is exactly the float32 with exponent e and mantissa
        // m in its top three bits.
        return Float(bitPattern: sign | UInt32(e + 127) << 23 | UInt32(m) << 20)
    }

    /// The 256 E4M3 values, indexed by their 8-bit code. Code 0x7F / 0xFF are
    /// NaN and decode to 0 here: this engine never produces them (it saturates
    /// at 448), and a table entry that is a NaN would poison a dot product
    /// silently.
    public static let e4m3Table: [Float] = {
        var table = [Float](repeating: 0, count: 256)
        for code in 0..<256 {
            let sign: Float = (code & 0x80) != 0 ? -1 : 1
            let e = (code >> 3) & 0x0F
            let m = code & 0x07
            if e == 0 {
                table[code] = sign * Float(m) * 0.001953125 // m * 2^-9
            } else if e == 15 && m == 7 {
                table[code] = 0 // NaN encoding; never produced
            } else {
                table[code] = sign * (1 + Float(m) / 8) * exp2f(Float(e - 7))
            }
        }
        return table
    }()

    /// Encodes a Float32 to its E4M3 code (round-to-nearest-even, saturating at
    /// ±448). The inverse of `e4m3Table`, with NaN encoded as the format's
    /// canonical NaN code (0x7F), not as zero.
    public static func encodeE4M3(_ value: Float) -> UInt8 {
        if value.isNaN { return 0x7F }
        let sign: UInt8 = value.sign == .minus ? 0x80 : 0
        let a = abs(value)
        if a == 0 { return sign }
        if a >= e4m3Max { return sign | 0x7E }
        if a < 0.015625 {
            let m = Int((a / 0.001953125).rounded(.toNearestOrEven))
            if m == 0 { return sign }
            if m >= 8 { return sign | 0x08 } // smallest normal
            return sign | UInt8(m)
        }
        var e = Int(floor(log2(a)))
        var m = Int((((a / exp2f(Float(e))) - 1) * 8).rounded(.toNearestOrEven))
        if m >= 8 { m = 0; e += 1 }
        if e > 8 || (e == 8 && m > 6) { return sign | 0x7E }
        return sign | UInt8((e + 7) << 3) | UInt8(m)
    }

    // MARK: UE8M0 block scale

    /// The UE8M0 scale for a block whose absolute maximum is `amax`: the
    /// smallest power of two `s` with `amax / s <= 448`.
    ///
    /// Returns the e8m0 byte (exponent + 127) and the scale as a Float. This is
    /// the Triton kernel's rule: `e8m0 = ceil(log2(amax / 448)) + 127`,
    /// clamped to 254.
    public static func e8m0Scale(amax: Float) -> (e8m0: UInt8, scale: Float) {
        // `amax.isInfinite` is refused with the non-positive case: `log2(.infinity)`
        // is infinity, and `Int(ceil(infinity))` TRAPS (a Float-to-Int conversion
        // of a value outside Int's range is a runtime trap in Swift, not a
        // clamp).
        if amax <= 0 || amax.isNaN || amax.isInfinite { return (0, 0) }
        let ratio = amax / e4m3Max
        let log = log2(ratio)
        guard log.isFinite else { return (0, 0) }
        var e = Int(ceil(log))
        e = max(-127, min(127, e))
        let e8m0 = UInt8(e + 127)
        // Byte 0 is the table's own zero (an underflow with no exponent),
        // so its scale is zero too: returning 2^-127 here disagreed with
        // `e8m0ToFloat(0) == 0` and made a caller that compared the pair
        // read one value for the byte and another for the scale.
        return (e8m0, e8m0 == 0 ? 0 : exp2f(Float(e)))
    }

    /// The 256 e8m0 values, indexed by their byte: `2^(byte - 127)`, with
    /// byte 0 answering 0.
    ///
    /// A table rather than `exp2f` per block: a routed expert has 24 or 128
    /// blocks per row and a position dequantizes 280 experts, so the
    /// transcendental was called tens of millions of times per position. The
    /// table is exact -- every entry is a power of two, which is what e8m0
    /// encodes.
    public static let e8m0Table: [Float] = {
        var table = [Float](repeating: 0, count: 256)
        for byte in 1..<256 {
            table[byte] = exp2f(Float(byte - 127))
        }
        return table
    }()

    /// The Float value of an e8m0 byte.
    @inline(__always)
    public static func e8m0ToFloat(_ byte: UInt8) -> Float {
        e8m0Table[Int(byte)]
    }

    /// Quantizes one block of up to 32 values to MXFP8 (E4M3 + UE8M0) and
    /// returns the dequantized values, which is what a reference GEMM computes.
    public static func quantizeDequantizeMXFP8(_ block: ArraySlice<Float>) -> [Float] {
        var amax: Float = 0
        for v in block { amax = max(amax, abs(v)) }
        let (_, scale) = e8m0Scale(amax: amax)
        guard scale > 0 else { return Array(repeating: 0, count: block.count) }
        let inv = 1 / scale
        return block.map { roundToE4M3($0 * inv) * scale }
    }

    // MARK: E2M1 (MXFP4 value format)

    /// The 16 E2M1 values, indexed by nibble. The negative zero at index 8
    /// is written as a Float literal: `-0` is an integer expression in
    /// Swift, so the table used to hold +0.0 there.
    public static let e2m1Table: [Float] = [
        0, 0.5, 1, 1.5, 2, 3, 4, 6,
        -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
    ]

    /// Decodes one packed byte into its two E2M1 values: the LOW nibble is the
    /// even index, the high nibble the odd one.
    @inline(__always)
    public static func decodeE2M1Pair(_ byte: UInt8) -> (Float, Float) {
        (e2m1Table[Int(byte & 0x0F)], e2m1Table[Int(byte >> 4)])
    }

    /// Dequantizes one packed MXFP4 row: `bytes` holds
    /// `(logicalColumns + 1) / 2` bytes, `scales` holds one e8m0 byte per 32
    /// logical elements. For an odd `logicalColumns` the low nibble of the
    /// last byte is the last value; the high nibble is padding.
    public static func dequantizeMXFP4Row(
        bytes: UnsafePointer<UInt8>, scales: UnsafePointer<UInt8>, logicalColumns: Int
    ) -> [Float] {
        guard logicalColumns > 0 else { return [] }
        var out = [Float](repeating: 0, count: logicalColumns)
        // Written so the addition cannot overflow for a huge `logicalColumns`.
        let blocks = logicalColumns / 32 + (logicalColumns % 32 == 0 ? 0 : 1)
        for b in 0..<blocks {
            let scale = e8m0ToFloat(scales[b])
            let start = b * 32
            let end = min(start + 32, logicalColumns)
            var i = start
            while i < end {
                let byte = bytes[i / 2]
                let (lo, hi) = decodeE2M1Pair(byte)
                out[i] = lo * scale
                if i + 1 < end { out[i + 1] = hi * scale }
                i += 2
            }
        }
        return out
    }
}
