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
    public static func roundToE4M3(_ value: Float) -> Float {
        let sign: Float = value.sign == .minus ? -1 : 1
        let a = abs(value)
        if a == 0 || a.isNaN { return a.isNaN ? value : 0 }
        if a >= e4m3Max { return sign * e4m3Max }
        // Subnormal range: below 2^-6.
        if a < 0.015625 {
            let m = (a / 0.001953125).rounded(.toNearestOrEven) // 2^-9
            if m == 0 { return sign * 0 }
            if m >= 8 { return sign * 0.015625 } // rounded up to the smallest normal
            return sign * m * 0.001953125
        }
        // Normal range: find e with 2^e <= a < 2^(e+1).
        var e = Int(floor(log2(a)))
        var m = ((a / exp2f(Float(e))) - 1) * 8
        m = m.rounded(.toNearestOrEven)
        if m >= 8 { m = 0; e += 1 }
        // The largest finite value is 1.75 * 2^8 = 448; anything above
        // saturates rather than becoming the NaN encoding.
        if e > 8 || (e == 8 && m > 6) { return sign * e4m3Max }
        return sign * (1 + m / 8) * exp2f(Float(e))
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
    /// ±448). The inverse of `e4m3Table`.
    public static func encodeE4M3(_ value: Float) -> UInt8 {
        let sign: UInt8 = value.sign == .minus ? 0x80 : 0
        let a = abs(value)
        if a == 0 || a.isNaN { return sign }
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
        if amax <= 0 || amax.isNaN { return (0, 0) }
        let ratio = amax / e4m3Max
        var e = Int(ceil(log2(ratio)))
        e = max(-127, min(127, e))
        let e8m0 = UInt8(e + 127)
        return (e8m0, exp2f(Float(e)))
    }

    /// The Float value of an e8m0 byte.
    @inline(__always)
    public static func e8m0ToFloat(_ byte: UInt8) -> Float {
        if byte == 0 { return 0 }
        return exp2f(Float(Int(byte) - 127))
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

    /// The 16 E2M1 values, indexed by nibble.
    public static let e2m1Table: [Float] = [
        0, 0.5, 1, 1.5, 2, 3, 4, 6,
        -0, -0.5, -1, -1.5, -2, -3, -4, -6,
    ]

    /// Decodes one packed byte into its two E2M1 values: the LOW nibble is the
    /// even index, the high nibble the odd one.
    @inline(__always)
    public static func decodeE2M1Pair(_ byte: UInt8) -> (Float, Float) {
        (e2m1Table[Int(byte & 0x0F)], e2m1Table[Int(byte >> 4)])
    }

    /// Dequantizes one packed MXFP4 row: `bytes` holds `logicalColumns / 2`
    /// bytes, `scales` holds one e8m0 byte per 32 logical elements.
    public static func dequantizeMXFP4Row(
        bytes: UnsafePointer<UInt8>, scales: UnsafePointer<UInt8>, logicalColumns: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: logicalColumns)
        let blocks = (logicalColumns + 31) / 32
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
